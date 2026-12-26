"""Saving, loading and validating a trained detector package.

A trained package is a directory containing three ONNX models, their block
members, and a single ``model_metadata.json`` that ties everything together:

``detector.onnx``
    Obfuscation gate (clean source vs. obfuscated).
``family_classifier.onnx``
    Obfuscator family ensemble.
``version_classifier.onnx``
    Family+version ensemble (``family::version`` composite classes).

Nothing is hard-coded here: label vocabulary, feature schema, calibration
parameters and dataset statistics all travel inside the metadata document, so
the CLI can load a package produced by any compatible training run.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import MODEL_METADATA_VERSION, PROJECT_ROOT, PIPELINE_VERSION, FEATURE_SCHEMA_VERSION

__all__ = [
    "ModelNotTrainedError",
    "ModelBundle",
    "METADATA_FILENAME",
    "REQUIRED_MODELS",
]

METADATA_FILENAME = "model_metadata.json"
REQUIRED_MODELS = ("detector.onnx", "family_classifier.onnx", "version_classifier.onnx")


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is attempted without a usable trained model."""


@dataclass
class ModelBundle:
    directory: Path
    metadata: Dict[str, Any] = field(default_factory=dict)
    sessions: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, directory: Path | str = PROJECT_ROOT / "models", *, load_sessions: bool = True) -> "ModelBundle":
        directory = Path(directory)
        metadata_path = directory / METADATA_FILENAME
        if not metadata_path.exists():
            raise ModelNotTrainedError(
                "no trained model found at "
                f"{metadata_path}.\n"
                "Train the detector first:\n"
                "    python train.py --dataset datasets/raw\n"
                "The detector never trains itself during detection."
            )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelNotTrainedError(f"{metadata_path} is not valid JSON: {exc}") from exc

        missing = [name for name in REQUIRED_MODELS if not (directory / name).exists()]
        if missing:
            raise ModelNotTrainedError(
                "trained model package is incomplete, missing: " + ", ".join(missing) +
                "\nRe-run training to export the ONNX models."
            )
        if metadata.get("pipeline_version") != PIPELINE_VERSION:
            raise ModelNotTrainedError(
                "model was trained with pipeline "
                f"{metadata.get('pipeline_version')!r} but this code expects {PIPELINE_VERSION!r}."
                "\nRe-train the model (python train.py --retrain)."
            )
        bundle = cls(directory=directory, metadata=metadata)
        if load_sessions:
            bundle.load_sessions()
        return bundle

    def load_sessions(self) -> None:
        try:
            import onnxruntime as rt
        except Exception as exc:  # pragma: no cover - dependency guard
            raise ModelNotTrainedError(
                "onnxruntime is required for inference: pip install onnxruntime"
            ) from exc
        providers = ["CPUExecutionProvider"]
        for name in REQUIRED_MODELS:
            path = self.directory / name
            options = rt.SessionOptions()
            options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = 1
            self.sessions[name] = rt.InferenceSession(str(path), sess_options=options, providers=providers)

    # -------------------------------------------------------------------- access
    @property
    def feature_config(self) -> Dict[str, Any]:
        return self.metadata.get("feature_config", {})

    @property
    def labels(self) -> Dict[str, Any]:
        return self.metadata.get("labels", {})

    @property
    def calibration(self) -> Dict[str, Any]:
        return self.metadata.get("calibration", {})

    @property
    def ensemble(self) -> Dict[str, Any]:
        return self.metadata.get("ensemble", {})

    @property
    def training(self) -> Dict[str, Any]:
        return self.metadata.get("training", {})

    def input_names(self, model: str) -> List[str]:
        session = self.sessions[model]
        return [item.name for item in session.get_inputs()]

    def model_info(self) -> Dict[str, Any]:
        info = {}
        for name in REQUIRED_MODELS:
            path = self.directory / name
            session = self.sessions.get(name)
            info[name] = {
                "path": str(path),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "inputs": [{"name": item.name, "shape": item.shape} for item in session.get_inputs()] if session else [],
                "outputs": [{"name": item.name, "shape": item.shape} for item in session.get_outputs()] if session else [],
            }
        return info

    def describe(self) -> str:
        trained_at = self.metadata.get("created_at", "unknown")
        families = self.labels.get("family_classes", [])
        versions = self.labels.get("version_classes", [])
        return (
            f"model: {len(families)} families, {len(versions)} family/version classes, trained {trained_at}"
        )


def build_metadata(
    *,
    label_manager,
    feature_config: Dict[str, Any],
    structural_feature_names: List[str],
    block_dims: Dict[str, int],
    family_classes: List[str],
    version_classes: List[str],
    gate_classes: List[str],
    version_classes_by_family: Dict[str, List[str]],
    class_counts: Dict[str, int],
    version_class_counts: Dict[str, int],
    ensemble_weights: List[float],
    calibration: Dict[str, Any],
    dataset_stats: Dict[str, Any],
    evaluation: Dict[str, Any],
    model_hashes: Dict[str, Dict[str, Any]],
    training_duration_seconds: float,
    underrepresented: List[str],
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Assemble the metadata document that ships with the models."""
    import sklearn
    import numpy

    try:
        import onnxruntime
        ort_version = onnxruntime.__version__
    except Exception:  # pragma: no cover
        ort_version = "unknown"

    return {
        "metadata_version": MODEL_METADATA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_config": feature_config,
        "structural_feature_names": structural_feature_names,
        "block_dims": block_dims,
        "ensemble": {
            "members": ["char", "token", "structural"],
            "weights": ensemble_weights,
            "combination": "weighted_average_of_probabilities",
        },
        "labels": {
            "gate_classes": gate_classes,
            "family_classes": family_classes,
            "version_classes": version_classes,
            "version_classes_by_family": version_classes_by_family,
            "class_counts": class_counts,
            "version_class_counts": version_class_counts,
            "registry": label_manager.export_mapping(),
        },
        "calibration": calibration,
        "training": {
            "dataset_stats": dataset_stats,
            "evaluation": evaluation,
            "underrepresented_versions": underrepresented,
            "duration_seconds": round(training_duration_seconds, 2),
            "notes": notes or [],
        },
        "models": model_hashes,
        "library_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__,
            "onnxruntime": ort_version,
        },
        "trained": True,
    }
