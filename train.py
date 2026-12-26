#!/usr/bin/env python
"""Train the Roblox Luau obfuscator detector.

Examples
--------
    python train.py
    python train.py --dataset datasets/raw
    python train.py --dataset datasets/raw/luraph --dataset datasets/raw/moonsec
    python train.py --epochs 600 --workers 8
    python train.py --retrain --workers 4
    python train.py --evaluate

Training discovers datasets, validates labels, removes duplicates, extracts
structural features (cached), trains the gate/family/version ensembles,
calibrates confidence and rejection thresholds, evaluates on a held-out test
split and exports ONNX models plus a report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Make ``python train.py`` work from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DetectorConfig, PROJECT_ROOT  # noqa: E402
from src.dataset_loader import DatasetLoader, ImportError_  # noqa: E402
from src.evaluation import compute_metrics  # noqa: E402
from src.feature_cache import FeatureCache  # noqa: E402
from src.label_manager import LabelManager  # noqa: E402
from src.model_manager import ModelBundle, ModelNotTrainedError  # noqa: E402
from src.trainer import Trainer  # noqa: E402


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Train the Luau obfuscator detector on labelled obfuscated samples.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        action="append",
        metavar="PATH",
        help="dataset root (repeatable). Default: datasets/raw",
    )
    parser.add_argument(
        "--git",
        action="append",
        default=[],
        metavar="URL",
        help="clone a Git repository of labelled samples into datasets/raw and use it",
    )
    parser.add_argument(
        "--git-sparse",
        action="append",
        default=[],
        metavar="DIR",
        help="sparse-checkout path applied to every --git repository (repeatable)",
    )
    parser.add_argument(
        "--hf",
        action="append",
        default=[],
        metavar="NAME",
        help="import a Hugging Face dataset (requires the optional 'datasets' package)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="boosting rounds for the structural model (default 350)")
    parser.add_argument("--retrain", action="store_true", help="discard cached features and retrain from scratch")
    parser.add_argument("--evaluate", action="store_true", help="evaluate the existing model instead of training")
    parser.add_argument("--workers", type=int, default=None, help="parallel feature-extraction workers")
    parser.add_argument("--resume", action="store_true", help="reuse cached features and continue an interrupted run")
    parser.add_argument("--max-per-class", type=int, default=None, help="cap samples per family/version class")
    parser.add_argument(
        "--structural-model",
        choices=["auto", "lightgbm", "extra_trees"],
        default="auto",
        help="estimator used for the structural feature block",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--model-dir", type=Path, default=None, help="output directory for trained models")
    parser.add_argument("--cache", type=Path, default=None, help="feature cache location")
    parser.add_argument("--quiet", action="store_true", help="only print the final report")
    parser.add_argument("--no-report", action="store_true", help="skip writing report files")
    return parser


def main(argv=None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    config = DetectorConfig()
    if args.seed is not None:
        config.training.seed = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            print("error: --epochs must be a positive integer", file=sys.stderr)
            return 2
        config.training.boost_rounds = args.epochs
    if args.model_dir is not None:
        config.paths.models = args.model_dir
    if args.cache is not None:
        config.paths.cache = args.cache
    config.paths.ensure()
    labels = LabelManager.load(config.paths.labels_config)

    log = (lambda *message: None) if args.quiet else print

    roots = [Path(item) for item in (args.dataset or [str(PROJECT_ROOT / "datasets" / "raw")])]
    loader = DatasetLoader(labels)

    # ---------------------------------------------------------- remote sources
    for url in args.git:
        log(f"Cloning {url} ...")
        destination = config.paths.datasets_raw / _slug(url)
        try:
            loader.import_git(url, destination, sparse=args.git_sparse or None)
        except ImportError_ as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        roots.append(destination)
    for dataset_name in args.hf:
        destination = config.paths.datasets_raw / _slug(dataset_name)
        log(f"Importing Hugging Face dataset {dataset_name} ...")
        try:
            loader.import_huggingface(dataset_name, destination)
        except ImportError_ as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        roots.append(destination)

    existing = [root for root in roots if Path(root).exists()]
    if not existing:
        print(
            "error: no dataset directories found.\n"
            f"Checked: {', '.join(str(root) for root in roots)}\n"
            "Place labelled obfuscated samples under datasets/raw/<obfuscator>/<version>/*.lua\n"
            "or pass --dataset PATH. See README.md (Dataset organisation).",
            file=sys.stderr,
        )
        return 2

    if args.retrain:
        cache = FeatureCache(config.paths.cache / "features.sqlite", config.features)
        purged = cache.purge_stale()
        log(f"Purged {purged:,} stale cached feature rows")

    if args.evaluate:
        return _evaluate_only(config, labels, existing, args)

    workers = args.workers if args.workers is not None else max(1, (os.cpu_count() or 2))
    started = time.time()
    trainer = Trainer(
        labels,
        config,
        model_dir=config.paths.models,
        structural_model=args.structural_model,
    )
    try:
        result = trainer.run(
            existing,
            workers=workers,
            max_samples_per_class=args.max_per_class,
            log=log,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    print()
    print(result.report_text if not args.no_report else "")
    print(f"Models written to: {config.paths.models}")
    print(f"Report written to: {config.paths.reports / 'training_report.md'}")
    print(f"Total wall clock: {(time.time() - started) / 60.0:.1f} min")
    print()
    print("Next step: python detect.py <file.lua>")
    return 0


def _evaluate_only(config: DetectorConfig, labels: LabelManager, roots, args) -> int:
    try:
        bundle = ModelBundle.load(config.paths.models)
    except ModelNotTrainedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from src.classifier import ObfuscatorDetector

    detector = ObfuscatorDetector(bundle=bundle, labels=labels)
    from src.dataset_loader import DatasetLoader as _Loader

    loader = _Loader(labels)
    limit = args.max_per_class or config.training.max_samples_per_class
    per_class: dict = {}
    truth_family, pred_family, truth_version, pred_version = [], [], [], []
    analysed = 0
    for ref in loader.scan(roots):
        key = ref.label.class_key
        if per_class.get(key, 0) >= limit:
            continue
        per_class[key] = per_class.get(key, 0) + 1
        try:
            prediction = detector.detect_file(ref.path)
        except Exception:
            continue
        analysed += 1
        truth_family.append(ref.label.family_key)
        pred_family.append(prediction.family_key or "unknown")
        if ref.label.version:
            truth_version.append(ref.label.class_key)
            pred_version.append(
                f"{prediction.family_key}::{prediction.version}" if prediction.family_key and prediction.version else "unknown"
            )
    if not analysed:
        print("error: no samples could be evaluated", file=sys.stderr)
        return 3
    family_metrics = compute_metrics(truth_family, pred_family)
    version_metrics = compute_metrics(truth_version, pred_version)
    print("=" * 48)
    print("            MODEL EVALUATION")
    print("=" * 48)
    print("")
    print(f"Samples analysed:  {analysed:,}")
    print(f"Family accuracy:   {family_metrics.accuracy * 100:5.1f}%")
    print(f"Family macro F1:   {family_metrics.macro_f1 * 100:5.1f}%")
    if truth_version:
        print(f"Version accuracy:  {version_metrics.accuracy * 100:5.1f}%")
        print(f"Version macro F1:  {version_metrics.macro_f1 * 100:5.1f}%")
    print("")
    print("Per-family results:")
    for class_key, metrics in sorted(family_metrics.per_class.items()):
        print(
            "  {name:22s} P {p:5.1f}%  R {r:5.1f}%  n={n}".format(
                name=labels.display_name(class_key, None),
                p=metrics["precision"] * 100,
                r=metrics["recall"] * 100,
                n=metrics["support"],
            )
        )
    print("=" * 48)
    payload = {
        "samples": analysed,
        "family": family_metrics.to_dict(),
        "version": version_metrics.to_dict(),
    }
    (config.paths.reports / "evaluation_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return 0


def _slug(value: str) -> str:
    cleaned = value.rstrip("/").split("/")[-1]
    cleaned = cleaned.split(":")[0]
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in cleaned)


if __name__ == "__main__":
    raise SystemExit(main())
