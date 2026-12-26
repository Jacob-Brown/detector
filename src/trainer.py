"""Training pipeline: dataset assembly, model fitting, calibration and export.

Pipeline outline (``python train.py``):

1. discover + validate + deduplicate samples      (:class:`DatasetBuilder`)
2. extract/cached structural features             (:mod:`src.feature_extractor`)
3. cluster near-duplicates and split by group     (no leakage across splits)
4. fit three block models per stage               (char, token, structural)
5. weight the blocks into an ensemble             (tuned on validation data)
6. calibrate confidence and rejection thresholds  (validation data only)
7. evaluate on the held-out test split
8. export ONNX models + metadata + reports
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import DetectorConfig, PROJECT_ROOT
from .dataset_loader import DatasetLoader, SampleRef, ValidationResult
from .evaluation import compute_metrics, format_training_report
from .feature_cache import CachedFeatures, FeatureCache
from .feature_extractor import FeatureExtractor, STRUCTURAL_FEATURE_NAMES
from .label_manager import CanonicalLabel, LabelManager
from .model_manager import METADATA_FILENAME, REQUIRED_MODELS, build_metadata
from .onnx_ensemble import (
    OnnxExportError,
    export_lightgbm_model,
    export_sklearn_model,
    merge_probability_models,
    model_checksum,
    validate_model,
)
from .parser import LEXER_VERSION
from .preprocessing import jaccard, read_source, sha256_bytes

__all__ = ["Trainer", "TrainingResult", "DatasetBuilder", "TrainingSample", "DatasetStatistics"]

WEIGHTS_BLOCK = ("char", "token", "structural")


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class TrainingSample:
    sha: str
    path: Path
    rel_path: str
    raw_label: str
    label: CanonicalLabel
    source_uri: str
    source_kind: str
    source_license: Optional[str]
    verified: bool
    features: CachedFeatures
    group: int = -1
    split: str = ""

    @property
    def family_key(self) -> str:
        return self.label.family_key

    @property
    def version_key(self) -> str:
        return self.label.class_key


@dataclass
class DatasetStatistics:
    discovered: int = 0
    accepted: int = 0
    rejected: int = 0
    rejected_label_conflict: int = 0
    rejected_invalid: int = 0
    rejected_label: int = 0
    duplicates_exact: int = 0
    duplicate_label_conflicts: int = 0
    near_duplicate_groups: int = 0
    near_duplicates_removed: int = 0
    verified_labels: int = 0
    unverified_labels: int = 0
    cached_features: int = 0
    extracted_features: int = 0
    splits: Dict[str, int] = field(default_factory=dict)
    per_class: Dict[str, int] = field(default_factory=dict)
    per_version: Dict[str, int] = field(default_factory=dict)
    per_source: Dict[str, int] = field(default_factory=dict)
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    feature_seconds: float = 0.0
    provenance: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        payload = {
            key: value
            for key, value in self.__dict__.items()
            if key not in {"provenance"}
        }
        payload["provenance"] = self.provenance[:5000]
        return payload


@dataclass
class TrainingResult:
    model_dir: Path
    metadata: Dict[str, object]
    report_text: str
    stats: DatasetStatistics
    evaluation: Dict[str, object]

    def summary(self) -> str:
        return self.report_text


# --------------------------------------------------------------------------- #
# Feature extraction worker
# --------------------------------------------------------------------------- #
_WORKER_EXTRACTOR: Optional[FeatureExtractor] = None


def _init_worker(feature_config_dict: Dict[str, object]) -> None:
    global _WORKER_EXTRACTOR
    from .config import FeatureConfig

    config = FeatureConfig()
    for key, value in feature_config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    _WORKER_EXTRACTOR = FeatureExtractor(config)


def _extract_worker(task: Tuple[str, str]) -> Tuple[str, Optional[CachedFeatures], Optional[str]]:
    sha, path = task
    assert _WORKER_EXTRACTOR is not None
    try:
        vector = _WORKER_EXTRACTOR.extract_file(path)
    except Exception as exc:  # unreadable / corrupt samples are skipped
        return sha, None, f"{type(exc).__name__}: {exc}"
    return sha, CachedFeatures.from_vector(vector, vector.minhash), None


# --------------------------------------------------------------------------- #
# Dataset builder
# --------------------------------------------------------------------------- #
class DatasetBuilder:
    """Turns dataset roots into deduplicated, split, feature-bearing samples."""

    def __init__(
        self,
        label_manager: LabelManager,
        config: DetectorConfig,
        *,
        cache: Optional[FeatureCache] = None,
        loader: Optional[DatasetLoader] = None,
    ):
        self.labels = label_manager
        self.config = config
        self.loader = loader or DatasetLoader(label_manager)
        self.cache = cache or FeatureCache(config.paths.cache / "features.sqlite", config.features)

    # ------------------------------------------------------------------ public
    def build(
        self,
        roots: Sequence[Path | str],
        *,
        workers: int = 1,
        max_samples_per_class: Optional[int] = None,
        log=print,
    ) -> Tuple[List[TrainingSample], DatasetStatistics]:
        stats = DatasetStatistics()
        started = time.time()

        log("[1/6] Discovering dataset files ...")
        refs: List[SampleRef] = []
        for ref in self.loader.scan(roots):
            refs.append(ref)
        stats.discovered = len(refs)
        log(f"      discovered {len(refs):,} candidate files")

        log("[2/6] Validating labels and removing exact duplicates ...")
        unique: Dict[str, SampleRef] = {}
        label_by_sha: Dict[str, str] = {}
        validation: Dict[str, ValidationResult] = {}
        for ref in refs:
            try:
                data = ref.path.read_bytes()
            except OSError as exc:
                stats.rejected += 1
                stats.rejected_invalid += 1
                stats.rejection_reasons[f"unreadable:{type(exc).__name__}"] = (
                    stats.rejection_reasons.get(f"unreadable:{type(exc).__name__}", 0) + 1
                )
                continue
            sha = sha256_bytes(data)
            if sha in unique:
                stats.duplicates_exact += 1
                if label_by_sha.get(sha) != ref.label.class_key:
                    stats.duplicate_label_conflicts += 1
                continue
            result = self.loader.validate(ref)
            if not result.accepted:
                stats.rejected += 1
                reason = result.reason.split(":")[0] or "invalid"
                if "conflict" in result.reason:
                    stats.rejected_label_conflict += 1
                elif "unreadable" in result.reason or "binary" in result.reason:
                    stats.rejected_invalid += 1
                else:
                    stats.rejected_label += 1
                stats.rejection_reasons[reason] = stats.rejection_reasons.get(reason, 0) + 1
                continue
            unique[sha] = ref
            label_by_sha[sha] = ref.label.class_key
            validation[sha] = result
            if result.verified:
                stats.verified_labels += 1
            else:
                stats.unverified_labels += 1
            stats.per_source[ref.source.kind] = stats.per_source.get(ref.source.kind, 0) + 1

        log(f"      {len(unique):,} unique, validated samples "
            f"({stats.rejected:,} rejected, {stats.duplicates_exact:,} duplicates)")

        log("[3/6] Extracting structural features (cached) ...")
        features, extraction_errors = self._extract_all(unique, workers=workers, stats=stats, log=log)
        stats.feature_seconds = time.time() - started
        if extraction_errors:
            for sha, reason in extraction_errors.items():
                unique.pop(sha, None)
                stats.rejected += 1
                stats.rejected_invalid += 1
                stats.rejection_reasons[f"extract:{reason.split(':')[0]}"] = (
                    stats.rejection_reasons.get(f"extract:{reason.split(':')[0]}", 0) + 1
                )
        log(f"      {stats.cached_features:,} from cache, {stats.extracted_features:,} newly extracted")

        log("[4/6] Clustering near-duplicates ...")
        samples = [
            TrainingSample(
                sha=sha,
                path=ref.path,
                rel_path=ref.rel_path,
                raw_label=ref.raw_label,
                label=ref.label,
                source_uri=ref.source.uri,
                source_kind=ref.source.kind,
                source_license=ref.source.license,
                verified=validation[sha].verified,
                features=features[sha],
            )
            for sha, ref in unique.items()
            if sha in features
        ]
        groups = self._group_near_duplicates(samples)
        stats.near_duplicate_groups = len(set(groups.values()))
        for sample in samples:
            sample.group = groups.get(sample.sha, -1)

        log("[5/6] Sampling classes and splitting by group ...")
        cap = max_samples_per_class or self.config.training.max_samples_per_class
        selected = self._cap_per_class(samples, cap, stats)
        self._assign_splits(selected, stats)

        stats.accepted = len(selected)
        for sample in selected:
            stats.per_class[sample.family_key] = stats.per_class.get(sample.family_key, 0) + 1
            stats.per_version[sample.version_key] = stats.per_version.get(sample.version_key, 0) + 1
            stats.splits[sample.split] = stats.splits.get(sample.split, 0) + 1
            if len(stats.provenance) < 5000:
                stats.provenance.append(
                    {
                        "sha256": sample.sha,
                        "rel_path": sample.rel_path,
                        "raw_label": sample.raw_label,
                        "source_uri": sample.source_uri,
                        "source_kind": sample.source_kind,
                        "source_license": sample.source_license,
                        "split": sample.split,
                        "group": sample.group,
                        "verified": sample.verified,
                    }
                )
        log(f"      kept {len(selected):,} samples across {len(stats.per_version)} classes")
        return selected, stats

    # ---------------------------------------------------------------- internals
    def _extract_all(
        self,
        unique: Dict[str, SampleRef],
        *,
        workers: int,
        stats: DatasetStatistics,
        log,
    ) -> Tuple[Dict[str, CachedFeatures], Dict[str, str]]:
        features: Dict[str, CachedFeatures] = {}
        extracted = 0
        pending: List[Tuple[str, str]] = []
        for sha, ref in unique.items():
            cached = self.cache.get(sha)
            if cached is not None:
                features[sha] = cached
                stats.cached_features += 1
            else:
                pending.append((sha, str(ref.path)))
        errors: Dict[str, str] = {}
        stats.extracted_features = 0
        if not pending:
            return features, errors
        workers = max(1, min(workers, os.cpu_count() or 1))
        if workers == 1:
            _init_worker(self.config.features.as_dict())
            iterator = map(_extract_worker, pending)
            for done, (sha, cached, error) in enumerate(iterator, start=1):
                extracted += self._store(features, errors, sha, cached, error)
                if done % 250 == 0:
                    log(f"      extracted {done:,}/{len(pending):,}")
        else:
            methods = mp.get_all_start_methods()
            context = mp.get_context("fork" if "fork" in methods else "spawn")
            with context.Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(self.config.features.as_dict(),),
            ) as pool:
                for done, (sha, cached, error) in enumerate(
                    pool.imap_unordered(_extract_worker, pending, chunksize=8), start=1
                ):
                    extracted += self._store(features, errors, sha, cached, error)
                    if done % 250 == 0:
                        log(f"      extracted {done:,}/{len(pending):,}")
        stats.extracted_features = extracted
        return features, errors

    def _store(
        self,
        features: Dict[str, CachedFeatures],
        errors: Dict[str, str],
        sha: str,
        cached: Optional[CachedFeatures],
        error: Optional[str],
    ) -> int:
        if cached is None:
            errors[sha] = error or "unknown"
            return 0
        self.cache.put(sha, cached)
        features[sha] = cached
        return 1

    def _group_near_duplicates(self, samples: Sequence[TrainingSample], *, bands: int = 8) -> Dict[str, int]:
        """LSH-banded MinHash clustering; samples sharing a cluster stay in one split."""
        threshold = self.config.training.near_duplicate_threshold
        parent: Dict[str, str] = {sample.sha: sample.sha for sample in samples}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_b] = root_a

        buckets: Dict[Tuple[int, bytes], List[str]] = {}
        signature_by_sha: Dict[str, np.ndarray] = {}
        for sample in samples:
            signature = sample.features.minhash
            if signature is None or signature.size == 0:
                continue
            signature_by_sha[sample.sha] = signature
            rows = max(1, signature.size // bands)
            for band in range(bands):
                key = (band, signature[band * rows : (band + 1) * rows].tobytes())
                buckets.setdefault(key, []).append(sample.sha)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for index in range(1, len(members)):
                first, second = members[0], members[index]
                if jaccard(signature_by_sha[first], signature_by_sha[second]) >= threshold:
                    union(first, second)
        return {sample.sha: hash(find(sample.sha)) & 0x7FFFFFFF for sample in samples}

    def _cap_per_class(
        self,
        samples: Sequence[TrainingSample],
        cap: int,
        stats: DatasetStatistics,
    ) -> List[TrainingSample]:
        by_class: Dict[str, List[TrainingSample]] = {}
        for sample in samples:
            by_class.setdefault(sample.version_key, []).append(sample)
        selected: List[TrainingSample] = []
        for class_key in sorted(by_class):
            members = sorted(by_class[class_key], key=lambda item: (item.group, item.sha))
            # Keep whole groups so near-duplicates never straddle a split; stride
            # through the sorted list to avoid biasing towards one source.
            groups: Dict[int, List[TrainingSample]] = {}
            for sample in members:
                groups.setdefault(sample.group, []).append(sample)
            kept: List[TrainingSample] = []
            for group_id in sorted(groups):
                members = groups[group_id]
                remaining = cap - len(kept)
                if remaining <= 0:
                    stats.near_duplicates_removed += len(members)
                    continue
                if len(members) > remaining:
                    # Keep a deterministic slice of an oversized near-duplicate
                    # cluster. All retained members share a group id, so they can
                    # never straddle a train/test boundary.
                    ordered = sorted(members, key=lambda item: item.sha)
                    kept.extend(ordered[:remaining])
                    stats.near_duplicates_removed += len(ordered) - remaining
                    continue
                kept.extend(members)
            selected.extend(kept)
        return selected

    def _assign_splits(self, samples: List[TrainingSample], stats: DatasetStatistics) -> None:
        """Assign whole near-duplicate groups to splits, greedily filling deficits.

        Groups (not individual files) are the unit of assignment, so near
        duplicates can never appear in both train and test.  Deficit-driven
        greedy assignment keeps every class represented in training instead of
        dumping a single large group into the smallest split.
        """
        test_fraction = self.config.training.test_size
        val_fraction = self.config.training.val_size
        train_fraction = max(0.1, 1.0 - val_fraction - test_fraction)
        rng = np.random.default_rng(self.config.training.seed)

        by_class: Dict[str, Dict[int, List[TrainingSample]]] = {}
        for sample in samples:
            by_class.setdefault(sample.version_key, {}).setdefault(sample.group, []).append(sample)

        for class_key in sorted(by_class):
            groups = by_class[class_key]
            decorated = [(len(members), group_id) for group_id, members in groups.items()]
            # Largest groups first (they constrain the budget), random tie-break
            # for reproducibility.
            decorated.sort(key=lambda item: (-item[0], rng.random()))
            total = sum(size for size, _ in decorated)
            targets = {
                "train": train_fraction * total,
                "validation": val_fraction * total,
                "test": test_fraction * total,
            }
            counts = {"train": 0, "validation": 0, "test": 0}
            for size, group_id in decorated:
                split = max(targets, key=lambda name: targets[name] - counts[name])
                if counts[split] >= targets[split]:
                    # Everything is at/over target: keep adding to train.
                    split = "train"
                for sample in groups[group_id]:
                    sample.split = split
                counts[split] += size
            if counts["train"] == 0 and decorated:
                biggest_size, biggest_group = decorated[0]
                prize = groups[biggest_group]
                previous = prize[0].split
                for sample in prize:
                    sample.split = "train"
                counts["train"] += biggest_size
                counts[previous] = max(0, counts[previous] - biggest_size)


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(
        self,
        label_manager: LabelManager,
        config: Optional[DetectorConfig] = None,
        *,
        model_dir: Optional[Path] = None,
        structural_model: str = "auto",
    ):
        self.labels = label_manager
        self.config = config or DetectorConfig()
        self.model_dir = Path(model_dir or self.config.paths.models)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.structural_model = structural_model
        self.rng = np.random.default_rng(self.config.training.seed)

    # ------------------------------------------------------------------ helpers
    def _block_matrix(self, samples: Sequence[TrainingSample], block: str) -> np.ndarray:
        if block == "char":
            return np.stack([sample.features.char for sample in samples]).astype(np.float32)
        if block == "token":
            return np.stack([sample.features.token for sample in samples]).astype(np.float32)
        return np.stack([sample.features.structural for sample in samples]).astype(np.float32)

    def _labels(
        self,
        samples: Sequence[TrainingSample],
        stage: str,
        classes: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Encode labels against *classes* (fitted vocabulary), not the sample set."""
        if stage == "gate":
            values = [0 if sample.label.is_negative else 1 for sample in samples]
            return np.asarray(values, dtype=np.int32), ["clean", "obfuscated"]
        if classes is None:
            if stage == "family":
                classes = sorted({sample.family_key for sample in samples})
            else:
                classes = sorted({sample.version_key for sample in samples})
        class_list = list(classes)
        index = {name: position for position, name in enumerate(class_list)}
        key = (lambda sample: sample.family_key) if stage == "family" else (lambda sample: sample.version_key)
        return np.asarray([index.get(key(sample), -1) for sample in samples], dtype=np.int32), class_list

    # ------------------------------------------------------------- model fit
    def _make_text_model(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            C=4.0,
            max_iter=1500,
            class_weight="balanced",
            solver="lbfgs",
        )

    def _make_structural_model(self, n_classes: int, *, prefer_lightgbm: bool):
        kind = self.structural_model
        use_lightgbm = kind == "lightgbm" or (kind == "auto" and n_classes >= 2)
        if use_lightgbm:
            try:
                import lightgbm  # noqa: F401
                from lightgbm import LGBMClassifier

                return (
                    "lightgbm",
                    LGBMClassifier(
                        n_estimators=int(self.config.training.boost_rounds),
                        learning_rate=0.06,
                        num_leaves=31,
                        min_child_samples=5,
                        subsample=0.9,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=int(self.config.training.seed),
                        verbosity=-1,
                    ),
                )
            except Exception:
                if kind == "lightgbm":
                    raise
        from sklearn.ensemble import ExtraTreesClassifier

        return (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=max(60, min(500, int(self.config.training.boost_rounds))),
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=int(self.config.training.seed),
            ),
        )

    def _fit_stage(
        self,
        train: Sequence[TrainingSample],
        stage: str,
        *,
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Fit the three block models of one stage; return fitted estimators."""
        y_train, classes = self._labels(train, stage)
        fitted: Dict[str, object] = {"classes": classes, "n_classes": len(classes), "stage": stage}
        if len(classes) < 2:
            raise ValueError(f"stage {stage!r} needs at least two classes, found {len(classes)}")

        for block in ("char", "token"):
            X = self._block_matrix(train, block)
            model = self._make_text_model()
            model.fit(X, y_train)
            fitted[block] = model
            if verbose:
                print(f"      {stage}/{block}: {type(model).__name__} trained on {X.shape[0]:,}x{X.shape[1]}")

        X_struct = self._block_matrix(train, "structural")
        kind, estimator = self._make_structural_model(len(classes), prefer_lightgbm=True)
        estimator.fit(X_struct, y_train)
        fitted["structural"] = estimator
        fitted["structural_kind"] = kind
        if verbose:
            print(f"      {stage}/structural: {kind} trained on {X_struct.shape[0]:,}x{X_struct.shape[1]}")
        return fitted

    def _predict_blocks(self, fitted: Dict[str, object], samples: Sequence[TrainingSample]) -> Dict[str, np.ndarray]:
        probabilities = {}
        for block in WEIGHTS_BLOCK:
            X = self._block_matrix(samples, block)
            model = fitted[block]
            probabilities[block] = np.asarray(model.predict_proba(X), dtype=np.float64)
        return probabilities

    @staticmethod
    def _combine(probabilities: Dict[str, np.ndarray], weights: Sequence[float]) -> np.ndarray:
        combined = np.zeros_like(probabilities["char"], dtype=np.float64)
        for block, weight in zip(WEIGHTS_BLOCK, weights):
            combined += float(weight) * probabilities[block]
        return combined

    def _tune_weights(
        self,
        fitted: Dict[str, object],
        validation: Sequence[TrainingSample],
        stage: str,
        *,
        prior: Sequence[float] = (0.2, 0.2, 0.6),
    ) -> List[float]:
        """Pick ensemble weights by validation log-loss (smooth, less prone to noise)."""
        y_val, _ = self._labels(validation, stage, fitted["classes"])
        keep = [index for index, value in enumerate(y_val) if value >= 0]
        if not keep:
            return [0.2, 0.2, 0.6]
        validation = [validation[index] for index in keep]
        y_val = y_val[keep]
        probabilities = self._predict_blocks(fitted, validation)
        best_weights = list(prior)
        best_score = math.inf
        grid = np.arange(0.0, 1.001, 0.1)
        for w_char in grid:
            for w_token in grid:
                w_struct = 1.0 - w_char - w_token
                if w_struct < -1e-9:
                    continue
                weights = [float(w_char), float(w_token), float(max(0.0, w_struct))]
                total = sum(weights) or 1.0
                normalized = [weight / total for weight in weights]
                combined = np.clip(self._combine(probabilities, normalized), 1e-9, 1.0)
                chosen = combined[np.arange(len(y_val)), y_val]
                log_loss = float(-np.mean(np.log(chosen)))
                # Small penalty for moving far from the prior keeps the ensemble
                # hybrid instead of collapsing onto a single block on thin data.
                drift = float(np.abs(np.asarray(normalized) - np.asarray(prior)).sum())
                score = log_loss + 0.01 * drift
                if score < best_score - 1e-6:
                    best_score = score
                    best_weights = normalized
        return [round(weight, 3) for weight in best_weights]

    # ----------------------------------------------------------- calibration
    @staticmethod
    def _temperature(probabilities: np.ndarray, y_true: np.ndarray) -> float:
        from scipy.optimize import minimize_scalar

        logits = np.log(np.clip(probabilities, 1e-12, 1.0))

        def nll(temperature: float) -> float:
            scaled = logits / max(temperature, 1e-3)
            scaled -= scaled.max(axis=1, keepdims=True)
            exp = np.exp(scaled)
            normalised = exp / exp.sum(axis=1, keepdims=True)
            chosen = normalised[np.arange(len(y_true)), y_true]
            return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))

        result = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
        return float(result.x) if result.success else 1.0

    @staticmethod
    def _apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
        logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / max(temperature, 1e-3)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    @staticmethod
    def _fit_isotonic(raw_confidence: np.ndarray, correct: np.ndarray) -> Dict[str, List[float]]:
        from sklearn.isotonic import IsotonicRegression

        if len(np.unique(correct)) < 2:
            return {"x": [0.0, 1.0], "y": [float(np.mean(correct))] * 2}
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(raw_confidence, correct.astype(float))
        xs = np.asarray(model.X_thresholds_, dtype=float)
        ys = np.asarray(model.y_thresholds_, dtype=float)
        return {"x": xs.tolist(), "y": ys.tolist()}

    @staticmethod
    def _isotonic_apply(mapping: Dict[str, List[float]], values: np.ndarray) -> np.ndarray:
        xs = np.asarray(mapping.get("x") or [0.0, 1.0], dtype=float)
        ys = np.asarray(mapping.get("y") or [0.0, 1.0], dtype=float)
        return np.interp(values, xs, ys)

    def _choose_threshold(
        self,
        confidence: np.ndarray,
        correct: np.ndarray,
        *,
        target_precision: float = 0.95,
        default: float = 0.45,
    ) -> Tuple[float, float]:
        """Pick a confidence threshold that keeps precision high on validation data."""
        best_threshold = default
        best_score = -1.0
        best_precision = 0.0
        for threshold in np.arange(0.20, 0.96, 0.01):
            selected = confidence >= threshold
            coverage = float(selected.mean())
            if coverage < 0.10:
                continue
            precision = float(correct[selected].mean()) if selected.any() else 0.0
            # Accepting everything is useless; reward precision, then coverage.
            score = (precision ** 2) * coverage if precision >= target_precision else (precision ** 3) * coverage
            if score > best_score:
                best_score, best_threshold, best_precision = score, float(threshold), precision
        return round(max(best_threshold, 0.2), 3), round(best_precision, 4)

    def _ood_parameters(self, train: Sequence[TrainingSample], validation: Sequence[TrainingSample]) -> Dict[str, object]:
        """Distance-to-centroid OOD score in the standardised structural space."""
        train_matrix = self._block_matrix(train, "structural")
        mean = train_matrix.mean(axis=0)
        scale = train_matrix.std(axis=0)
        scale[scale < 1e-6] = 1.0
        train_scaled = (train_matrix - mean) / scale
        families = sorted({sample.family_key for sample in train})
        centroids = {}
        for family in families:
            rows = [index for index, sample in enumerate(train) if sample.family_key == family]
            centroids[family] = train_scaled[rows].mean(axis=0).tolist()
        centroid_matrix = np.asarray([centroids[family] for family in families])
        # Calibrate on in-distribution samples (train + validation).  Using the
        # validation split alone makes the bound collapse when those samples
        # happen to sit near a centroid.
        in_distribution = list(train) + list(validation)
        in_scaled = (self._block_matrix(in_distribution, "structural") - mean) / scale
        distances = self._centroid_distances(in_scaled, centroid_matrix)
        if distances.size:
            threshold = float(np.percentile(distances, self.config.training.ood_percentile))
            threshold *= float(self.config.training.ood_margin)
        else:
            threshold = float("inf")
        return {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "margin": float(self.config.training.ood_margin),
            "veto_confidence": float(self.config.training.ood_veto_confidence),
            "families": families,
            "centroids": {family: centroids[family] for family in families},
            "threshold": round(threshold, 4),
            "percentile": self.config.training.ood_percentile,
        }

    @staticmethod
    def _centroid_distances(scaled: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        if scaled.size == 0 or centroids.size == 0:
            return np.zeros(len(scaled))
        differences = scaled[:, None, :] - centroids[None, :, :]
        return np.sqrt((differences ** 2).sum(axis=2)).min(axis=1)

    # ------------------------------------------------------------- evaluation
    def _evaluate_stage(
        self,
        fitted: Dict[str, object],
        samples: Sequence[TrainingSample],
        stage: str,
        weights: Sequence[float],
    ) -> Tuple[Dict[str, object], np.ndarray]:
        classes = list(fitted["classes"])
        y_true, _ = self._labels(samples, stage, classes)
        keep = [position for position, value in enumerate(y_true) if value >= 0]
        if not keep:
            return compute_metrics([], [], labels=classes).to_dict(), np.zeros((0, len(classes)))
        filtered = [samples[position] for position in keep]
        probabilities = self._predict_blocks(fitted, filtered)
        combined = self._combine(probabilities, weights)
        predictions = combined.argmax(axis=1)
        true_indices = y_true[keep]
        true_labels = [classes[index] for index in true_indices]
        predicted_labels = [classes[index] for index in predictions]
        metrics = compute_metrics(true_labels, predicted_labels, labels=classes)
        metrics_dict = metrics.to_dict()
        metrics_dict["block_accuracy"] = {
            block: float(np.mean(probabilities[block].argmax(axis=1) == true_indices)) for block in WEIGHTS_BLOCK
        }
        return metrics_dict, combined

    def _evaluate_rejection(
        self,
        stages: Dict[str, Dict[str, object]],
        weights: Dict[str, List[float]],
        samples: Sequence[TrainingSample],
        calibration: Dict[str, object],
    ) -> Dict[str, float]:
        if not samples:
            return {}
        gate_probs = self._combine(self._predict_blocks(stages["gate"], samples), weights["gate"])
        family_probs = self._combine(self._predict_blocks(stages["family"], samples), weights["family"])
        version_probs = self._combine(self._predict_blocks(stages["version"], samples), weights["version"])
        gate_classes = stages["gate"]["classes"]
        family_classes = stages["family"]["classes"]
        version_classes = stages["version"]["classes"]

        gate_threshold = calibration["gate"]["threshold"]
        family_threshold = calibration["family"]["threshold"]
        version_threshold = calibration["version"]["threshold"]
        family_temperature = calibration["family"]["temperature"]
        version_temperature = calibration["version"]["temperature"]

        clean_total = clean_false_positive = 0
        obf_total = obf_accepted = version_ok = version_available = unknown = 0
        for index, sample in enumerate(samples):
            obfuscated = gate_probs[index, gate_classes.index("obfuscated")] >= gate_threshold
            if sample.label.is_negative:
                clean_total += 1
                clean_false_positive += int(obfuscated)
                continue
            obf_total += 1
            if not obfuscated:
                continue
            obf_accepted += 1
            family_prob = self._apply_temperature(family_probs[index:index + 1], family_temperature)[0]
            family_index = int(family_prob.argmax())
            family_confidence = float(family_prob[family_index])
            if family_confidence < family_threshold:
                unknown += 1
                continue
            family_key = family_classes[family_index]
            mask = np.asarray([class_key.split("::")[0] == family_key for class_key in version_classes])
            if not mask.any():
                unknown += 1
                continue
            masked = version_probs[index] * mask
            total = masked.sum()
            if total <= 0:
                unknown += 1
                continue
            masked = masked / total
            masked = self._apply_temperature(masked[None, :], version_temperature)[0]
            version_index = int(masked.argmax())
            version_confidence = float(masked[version_index])
            target_version = sample.version_key
            if target_version not in version_classes:
                continue
            version_available += 1
            if version_confidence < version_threshold:
                unknown += 1
                continue
            if version_classes[version_index] == target_version:
                version_ok += 1
        return {
            "clean_false_positive_rate": clean_false_positive / clean_total if clean_total else 0.0,
            "obfuscated_coverage": obf_accepted / obf_total if obf_total else 0.0,
            "version_resolution": version_ok / version_available if version_available else 0.0,
            "unknown_rate": unknown / obf_total if obf_total else 0.0,
        }

    # -------------------------------------------------------------------- main
    def run(
        self,
        roots: Sequence[Path | str],
        *,
        workers: int = 1,
        max_samples_per_class: Optional[int] = None,
        log=print,
    ) -> TrainingResult:
        started = time.time()
        builder = DatasetBuilder(self.labels, self.config)
        samples, stats = builder.build(
            roots, workers=workers, max_samples_per_class=max_samples_per_class, log=log
        )
        if not samples:
            raise RuntimeError(
                "no usable training samples were found. Point --dataset at directories that "
                "contain labelled obfuscated Lua/Luau samples (see README: Dataset organisation)."
            )
        train = [sample for sample in samples if sample.split == "train"]
        validation = [sample for sample in samples if sample.split == "validation"]
        test = [sample for sample in samples if sample.split == "test"]
        if not validation:
            validation = list(train[: max(1, len(train) // 5)])
        if not test:
            test = list(validation)
        log(f"[6/6] Training models (train={len(train)}, validation={len(validation)}, test={len(test)})")

        stages: Dict[str, Dict[str, object]] = {}
        weights: Dict[str, List[float]] = {}
        for stage in ("gate", "family", "version"):
            log(f"      fitting {stage} ensemble ...")
            fitted = self._fit_stage(train, stage)
            weights[stage] = self._tune_weights(
                fitted,
                validation,
                stage,
                prior=(self.config.training.ensemble_weights if stage != "version" else (0.2, 0.2, 0.6)),
            )
            log(f"      {stage} ensemble weights (char/token/structural): {weights[stage]}")
            stages[stage] = fitted

        # ------------------------------------------------ calibration & thresholds
        calibration: Dict[str, object] = {}
        for stage in ("family", "version"):
            probabilities = self._combine(
                self._predict_blocks(stages[stage], validation), weights[stage]
            )
            y_val, _ = self._labels(validation, stage, stages[stage]["classes"])
            keep = [index for index, value in enumerate(y_val) if value >= 0]
            if len(keep) < len(y_val):
                probabilities = probabilities[keep]
                y_val = y_val[keep]
            if len(y_val) < 5:
                calibration[stage] = {
                    "temperature": 1.0,
                    "isotonic": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
                    "threshold": self.config.training.default_family_threshold,
                    "validation_precision_at_threshold": 0.0,
                    "note": "validation split too small to calibrate; defaults used",
                }
                continue
            temperature = self._temperature(probabilities, y_val)
            calibrated = self._apply_temperature(probabilities, temperature)
            confidence = calibrated.max(axis=1)
            correct = (calibrated.argmax(axis=1) == y_val).astype(int)
            mapping = self._fit_isotonic(confidence, correct)
            calibrated_confidence = self._isotonic_apply(mapping, confidence)
            threshold, precision = self._choose_threshold(calibrated_confidence, correct, default=self.config.training.default_family_threshold if stage == "family" else self.config.training.default_version_threshold)
            calibration[stage] = {
                "temperature": round(temperature, 4),
                "isotonic": mapping,
                "threshold": threshold,
                "validation_precision_at_threshold": precision,
            }
            log(f"      {stage} temperature={temperature:.3f} threshold={threshold:.2f}")

        gate_probs = self._combine(self._predict_blocks(stages["gate"], validation), weights["gate"])
        y_gate, gate_classes = self._labels(validation, "gate")
        gate_conf_all = gate_probs[:, gate_classes.index("obfuscated")]
        obf_index = gate_classes.index("obfuscated")
        gate_conf = gate_probs[:, obf_index]
        gate_correct = ((gate_conf >= 0.5).astype(int) == y_gate).astype(int)
        gate_temperature = self._temperature(gate_probs, y_gate)
        calibration["gate"] = {
            "temperature": round(gate_temperature, 4),
            "threshold": 0.5,
            "obfuscated_index": obf_index,
            "isotonic": self._fit_isotonic(gate_conf, gate_correct),
        }
        # Choose the gate threshold that maximises balanced accuracy on validation.
        best_threshold, best_score = 0.5, -1.0
        for threshold in np.arange(0.1, 0.95, 0.01):
            predictions = (gate_conf >= threshold).astype(int)
            tp = float(((predictions == 1) & (y_gate == 1)).sum())
            tn = float(((predictions == 0) & (y_gate == 0)).sum())
            positives = float((y_gate == 1).sum()) or 1.0
            negatives = float((y_gate == 0).sum()) or 1.0
            score = 0.5 * (tp / positives + tn / negatives)
            if score > best_score:
                best_score, best_threshold = score, float(threshold)
        calibration["gate"]["threshold"] = round(best_threshold, 3)
        calibration["gate"]["validation_balanced_accuracy"] = round(best_score, 4)

        calibration["ood"] = self._ood_parameters(train, validation)

        # ------------------------------------------------------------ evaluation
        evaluation: Dict[str, object] = {"validation": {}, "test": {}}
        for split_name, split_samples in (("validation", validation), ("test", test)):
            for stage in ("family", "version"):
                metrics, _ = self._evaluate_stage(stages[stage], split_samples, stage, weights[stage])
                evaluation[split_name][stage] = metrics
            gate_metrics, _ = self._evaluate_stage(stages["gate"], split_samples, "gate", weights["gate"])
            evaluation[split_name]["gate"] = gate_metrics
            evaluation[split_name]["rejection"] = self._evaluate_rejection(
                stages, weights, split_samples, calibration
            )

        # --------------------------------------------- version reliability marks
        version_classes = stages["version"]["classes"]
        test_per_class = (evaluation["test"].get("version") or {}).get("per_class") or {}
        val_per_class = (evaluation["validation"].get("version") or {}).get("per_class") or {}
        training_counts = {class_key: 0 for class_key in version_classes}
        for sample in train:
            if sample.version_key in training_counts:
                training_counts[sample.version_key] += 1
        all_counts = {class_key: 0 for class_key in version_classes}
        for sample in samples:
            if sample.version_key in all_counts:
                all_counts[sample.version_key] += 1
        min_samples = self.config.training.min_samples_per_version_class
        underrepresented = sorted(
            class_key for class_key, count in all_counts.items() if count < min_samples
        )
        unreliable: List[str] = []
        for class_key in version_classes:
            if training_counts.get(class_key, 0) < 10:
                unreliable.append(class_key)
                continue
            stats_for_class = test_per_class.get(class_key) or val_per_class.get(class_key) or {}
            f1 = float(stats_for_class.get("f1", 0.0))
            if stats_for_class and f1 < 0.50:
                unreliable.append(class_key)
        log(f"      underrepresented versions: {len(underrepresented)}, unreliable: {len(unreliable)}")

        # ----------------------------------------------------------- ONNX export
        log("      exporting ONNX models ...")
        model_hashes = self._export_models(stages, weights)

        elapsed = time.time() - started
        metadata = build_metadata(
            label_manager=self.labels,
            feature_config={
                **self.config.features.as_dict(),
                "lexer_version": LEXER_VERSION,
            },
            structural_feature_names=list(STRUCTURAL_FEATURE_NAMES),
            block_dims={
                "char": self.config.features.char_ngram_dim,
                "token": self.config.features.token_ngram_dim,
                "structural": len(STRUCTURAL_FEATURE_NAMES),
            },
            family_classes=stages["family"]["classes"],
            version_classes=version_classes,
            gate_classes=stages["gate"]["classes"],
            version_classes_by_family=self._versions_by_family(stages["version"]["classes"]),
            class_counts=stats.per_class,
            version_class_counts=all_counts,
            ensemble_weights=weights["family"],
            calibration=calibration,
            dataset_stats=stats.to_dict(),
            evaluation=evaluation,
            model_hashes=model_hashes,
            training_duration_seconds=elapsed,
            underrepresented=underrepresented,
            notes=[
                "Feature extraction is content blind: identifiers, strings and numbers are "
                "collapsed to structural classes, so no obfuscator banner, identifier or string "
                "literal can be used as a prediction shortcut.",
                "Confidence values are calibrated on the validation split (temperature scaling + "
                "isotonic regression) and are not raw model softmax scores.",
                "Versions listed in training.unreliable_versions are reported as family-only results "
                "because the held-out evidence for them was insufficient.",
            ],
        )
        metadata["training"]["unreliable_versions"] = unreliable
        metadata["training"]["ensemble_weights"] = weights
        metadata["training"]["stage_models"] = {
            stage: {
                "classes": stages[stage]["classes"],
                "structural_model": stages[stage].get("structural_kind", "unknown"),
            }
            for stage in stages
        }
        (self.model_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2, sort_keys=False), encoding="utf-8"
        )
        (self.model_dir / "feature_config.json").write_text(
            json.dumps(
                {
                    "pipeline_version": metadata["pipeline_version"],
                    "feature_schema_version": metadata["feature_schema_version"],
                    "feature_config": metadata["feature_config"],
                    "structural_feature_names": metadata["structural_feature_names"],
                    "block_dims": metadata["block_dims"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        report_text = format_training_report(
            label_manager=self.labels,
            dataset_stats=stats.to_dict(),
            evaluation=evaluation,
            class_counts=stats.per_version,
            version_counts=all_counts,
            underrepresented=underrepresented,
            duration_seconds=elapsed,
            model_files=[
                (name, (self.model_dir / name).stat().st_size)
                for name in REQUIRED_MODELS
                if (self.model_dir / name).exists()
            ],
            extra_notes=[
                "Unreliable version classes (reported as family-only at inference): "
                + (", ".join(self.labels.label_from_class_key(key).display_name for key in unreliable) or "none"),
            ],
        )
        reports_dir = self.config.paths.reports
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "training_report.md").write_text(report_text, encoding="utf-8")
        (reports_dir / "training_report.json").write_text(
            json.dumps(
                {
                    "dataset": stats.to_dict(),
                    "evaluation": evaluation,
                    "underrepresented": underrepresented,
                    "unreliable": unreliable,
                    "calibration": calibration,
                    "metadata": metadata,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return TrainingResult(
            model_dir=self.model_dir,
            metadata=metadata,
            report_text=report_text,
            stats=stats,
            evaluation=evaluation,
        )

    # ---------------------------------------------------------------- exporting
    def _versions_by_family(self, version_classes: Sequence[str]) -> Dict[str, List[str]]:
        mapping: Dict[str, List[str]] = {}
        for class_key in version_classes:
            family_key = class_key.split("::")[0]
            mapping.setdefault(family_key, []).append(class_key)
        return mapping

    def _export_models(
        self,
        stages: Dict[str, Dict[str, object]],
        weights: Dict[str, List[float]],
    ) -> Dict[str, Dict[str, object]]:
        """Export each block model, merge into one ONNX graph per stage, verify it runs."""
        import onnx

        blocks_dir = self.model_dir / "blocks"
        blocks_dir.mkdir(parents=True, exist_ok=True)
        file_names = {
            "gate": "detector.onnx",
            "family": "family_classifier.onnx",
            "version": "version_classifier.onnx",
        }
        dims = {
            "char": self.config.features.char_ngram_dim,
            "token": self.config.features.token_ngram_dim,
            "structural": len(STRUCTURAL_FEATURE_NAMES),
        }
        hashes: Dict[str, Dict[str, object]] = {}
        for stage, fitted in stages.items():
            parts = []
            normaliser = sum(weights[stage]) or 1.0
            for block in WEIGHTS_BLOCK:
                model = fitted[block]
                n_features = dims[block]
                if block == "structural" and fitted.get("structural_kind") == "lightgbm":
                    try:
                        onnx_model = export_lightgbm_model(model, n_features, len(fitted["classes"]))
                    except Exception as exc:
                        raise OnnxExportError(
                            "LightGBM ONNX export failed. Re-run with --structural-model extra_trees. "
                            f"Original error: {exc}"
                        ) from exc
                else:
                    onnx_model = export_sklearn_model(model, n_features)
                block_path = blocks_dir / f"{stage}_{block}.onnx"
                onnx.save(onnx_model, block_path)
                if not validate_model(block_path):
                    raise OnnxExportError(f"exported block model {block_path.name} failed ONNX validation")
                parts.append((onnx_model, block, weights[stage][WEIGHTS_BLOCK.index(block)] / normaliser))
            merged = merge_probability_models(
                parts,
                output_name="probabilities",
                graph_name=f"{stage}_ensemble",
                expected_classes=[len(fitted["classes"])] * len(parts),
            )
            target = self.model_dir / file_names[stage]
            onnx.save(merged, target)
            if not validate_model(target):
                raise OnnxExportError(f"merged model {target.name} failed ONNX validation")
            hashes[file_names[stage]] = {
                "sha256": model_checksum(target),
                "size_bytes": target.stat().st_size,
                "classes": list(fitted["classes"]),
                "blocks": {block: f"blocks/{stage}_{block}.onnx" for block in WEIGHTS_BLOCK},
            }
        return hashes

    def _make_structural_fallback(self):
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(
            n_estimators=max(60, min(500, int(self.config.training.boost_rounds))),
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=int(self.config.training.seed),
        )
