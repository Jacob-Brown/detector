"""Central configuration for the Luau obfuscator detector.

Values here define the *contract* between training and inference.  Bumping
``PIPELINE_VERSION`` invalidates every cached feature vector, which is how the
cache stays correct when the featurisation changes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Bump whenever feature extraction or preprocessing changes in any way that
#: could alter a feature vector.  Cached features keyed on this value are
#: discarded automatically when it changes.
PIPELINE_VERSION = "luau-obf-2026.12.2"

#: Version of the feature *schema* (names, order and widths of feature blocks).
FEATURE_SCHEMA_VERSION = 3

#: Version of the model-metadata document written by the trainer.
MODEL_METADATA_VERSION = 1


@dataclass
class PathConfig:
    root: Path = PROJECT_ROOT
    datasets_raw: Path = PROJECT_ROOT / "datasets" / "raw"
    datasets_processed: Path = PROJECT_ROOT / "datasets" / "processed"
    models: Path = PROJECT_ROOT / "models"
    cache: Path = PROJECT_ROOT / ".cache"
    reports: Path = PROJECT_ROOT / "reports"
    labels_config: Path = PROJECT_ROOT / "src" / "config" / "labels.json"

    def ensure(self) -> None:
        for path in (
            self.datasets_raw,
            self.datasets_processed,
            self.models,
            self.cache,
            self.reports,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class FeatureConfig:
    """Feature extraction contract."""

    #: Character n-gram block: hashed windows over the content-blind class stream.
    char_ngram_min: int = 3
    char_ngram_max: int = 5
    char_ngram_dim: int = 2048
    #: Token n-gram block: hashed windows over normalised token classes.
    token_ngram_min: int = 1
    token_ngram_max: int = 3
    token_ngram_dim: int = 2048
    #: Hard cap on how much of a file is tokenised for n-gram features.
    max_lex_bytes: int = 512 * 1024
    #: Hard cap on how much of a file is parsed for AST features.
    max_parse_bytes: int = 128 * 1024
    #: Parser safety valve.
    max_parse_nodes: int = 120000
    max_parse_errors: int = 200
    #: Maximum number of token classes fed to the hashed n-gram blocks.
    max_sequence: int = 30000
    #: Sub-linear scaling applied to hashed counts.
    count_scale: str = "log1p"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    seed: int = 20261226
    #: Boosting rounds for the structural (gradient-boosted) block model.
    boost_rounds: int = 350
    #: Maximum samples kept per (family, version) class when building a dataset
    #: split.  Keeps large classes from drowning small ones; the trainer never
    #: fabricates samples to reach a target.
    max_samples_per_class: int = 400
    #: Classes with fewer samples than this are reported as underrepresented and
    #: are never presented as reliably classifiable.
    min_samples_per_version_class: int = 30
    test_size: float = 0.15
    val_size: float = 0.15
    #: Near-duplicate clustering threshold on MinHash-estimated Jaccard.
    near_duplicate_threshold: float = 0.85
    #: Which estimator families to evaluate for the structural block.
    structural_estimators: List[str] = field(
        default_factory=lambda: ["lightgbm", "extra_trees", "logreg"]
    )
    #: Rejection thresholds are calibrated from the validation split; these are
    #: the fallbacks used when calibration data is too small.
    default_gate_threshold: float = 0.5
    default_family_threshold: float = 0.35
    default_version_threshold: float = 0.40
    #: Percentile of the validation OOD score used as rejection threshold.
    ood_percentile: float = 97.0
    ood_margin: float = 1.3
    ood_veto_confidence: float = 0.80
    #: Weight of each block model inside the ensemble (char, token, structural).
    ensemble_weights: List[float] = field(default_factory=lambda: [0.25, 0.25, 0.50])


@dataclass
class DetectorConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # ------------------------------------------------------------------ helpers
    def to_json(self) -> str:
        payload = {
            "pipeline_version": PIPELINE_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "features": self.features.as_dict(),
            "training": asdict(self.training),
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_file(cls, path: Path | str) -> "DetectorConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls()
        for key, value in (payload.get("features") or {}).items():
            if hasattr(cfg.features, key):
                setattr(cfg.features, key, value)
        for key, value in (payload.get("training") or {}).items():
            if hasattr(cfg.training, key):
                setattr(cfg.training, key, value)
        return cfg


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


__all__ = [
    "PROJECT_ROOT",
    "PIPELINE_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "MODEL_METADATA_VERSION",
    "DetectorConfig",
    "FeatureConfig",
    "PathConfig",
    "TrainingConfig",
    "env_flag",
]
