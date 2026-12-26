"""Inference: load a trained package and classify Lua/Luau scripts.

The detector never trains, never downloads anything and never consults dataset
labels.  It extracts the same features used in training, runs the three ONNX
ensembles through ONNX Runtime on the CPU, applies the calibration parameters
stored in the model metadata, and reports canonical names only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import PROJECT_ROOT
from .evaluation import format_detection_report
from .feature_extractor import FeatureExtractor, STRUCTURAL_FEATURE_NAMES
from .label_manager import LabelManager
from .model_manager import METADATA_FILENAME, ModelBundle, ModelNotTrainedError
from .preprocessing import SourceReadError, read_source

__all__ = ["Prediction", "ObfuscatorDetector", "DetectionError"]

STATUS_VERSION = "version"
STATUS_FAMILY = "family"
STATUS_UNKNOWN = "unknown"
STATUS_CLEAN = "clean"


class DetectionError(RuntimeError):
    """Raised when a file cannot be analysed at all."""


@dataclass
class Prediction:
    file: Optional[str]
    file_size: int
    obfuscated: bool
    status: str
    family_key: Optional[str]
    version: Optional[str]
    display_name: str
    headline: str
    confidence: float
    confidence_display: str
    raw_confidence: float
    obfuscation_probability: float
    family_probabilities: List[Tuple[str, float]] = field(default_factory=list)
    version_probabilities: List[Tuple[str, float]] = field(default_factory=list)
    structural: Dict[str, object] = field(default_factory=dict)
    features: Dict[str, object] = field(default_factory=dict)
    diagnostics: Dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------- output
    def to_json(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "file": self.file,
            "detected": self.obfuscated,
            "status": self.status,
            "obfuscator": self.family_key and self._family_name or None,
            "version": self.version,
            "display_name": self.display_name,
            "confidence": round(self.confidence, 4),
            "confidence_label": self.confidence_display,
            "obfuscation_probability": round(self.obfuscation_probability, 4),
            "family_probabilities": {name: round(value, 4) for name, value in self.family_probabilities},
            "structural_analysis": self.structural,
        }
        if self.version_probabilities:
            payload["version_probabilities"] = {
                name: round(value, 4) for name, value in self.version_probabilities
            }
        if self.diagnostics:
            payload["diagnostics"] = self.diagnostics
        return payload

    _family_name: Optional[str] = None


class ObfuscatorDetector:
    """Loads a trained model package and detects obfuscators on the CPU."""

    def __init__(
        self,
        model_dir: Optional[Path | str] = None,
        *,
        bundle: Optional[ModelBundle] = None,
        labels: Optional[LabelManager] = None,
    ):
        self.model_dir = Path(model_dir or PROJECT_ROOT / "models")
        self.labels = labels or LabelManager.load()
        self.bundle = bundle or ModelBundle.load(self.model_dir)
        self._build_extractor()

    # ------------------------------------------------------------------- set-up
    def _build_extractor(self) -> None:
        from .config import FeatureConfig

        config = FeatureConfig()
        for key, value in (self.bundle.feature_config or {}).items():
            if hasattr(config, key):
                setattr(config, key, value)
        self.extractor = FeatureExtractor(config)
        metadata_names = tuple(self.bundle.metadata.get("structural_feature_names") or ())
        self._feature_names = metadata_names or tuple(self.extractor.extract_text("return 1").structural_names)
        dims = self.bundle.metadata.get("block_dims") or {}
        if dims.get("structural") and int(dims["structural"]) != len(self._feature_names):
            raise ModelNotTrainedError(
                "model metadata is inconsistent: structural feature dimension does not match "
                "the recorded schema. Re-train the model."
            )

    # ------------------------------------------------------------------ helpers
    def _session_inputs(self, model_name: str) -> List[str]:
        session = self.bundle.sessions[model_name]
        return [item.name for item in session.get_inputs()]

    def _run(self, model_name: str, blocks: Dict[str, np.ndarray]) -> np.ndarray:
        session = self.bundle.sessions[model_name]
        feeds = {}
        for name in self._session_inputs(model_name):
            block = next(
                (candidate for candidate in ("structural", "token", "char") if name.endswith(candidate)),
                None,
            )
            if block is None:
                raise ModelNotTrainedError(
                    f"unexpected input name {name!r} in {model_name}; the model package is inconsistent."
                )
            feeds[name] = blocks[block].astype(np.float32)
        output_names = [item.name for item in session.get_outputs()]
        selected = next((name for name in output_names if "prob" in name.lower()), output_names[-1])
        outputs = session.run([selected], feeds)
        return np.asarray(outputs[0], dtype=np.float64)

    @staticmethod
    def _apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
        logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / max(temperature, 1e-3)
        logits -= logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=-1, keepdims=True)

    @staticmethod
    def _isotonic(mapping: Dict[str, Sequence[float]], value: float) -> float:
        xs = np.asarray(mapping.get("x") or [0.0, 1.0], dtype=float)
        ys = np.asarray(mapping.get("y") or [0.0, 1.0], dtype=float)
        return float(np.interp([value], xs, ys)[0])

    def _ood_score(self, structural: np.ndarray) -> float:
        ood = (self.bundle.calibration or {}).get("ood") or {}
        mean = ood.get("mean")
        scale = ood.get("scale")
        centroids = ood.get("centroids")
        if not mean or not scale or not centroids:
            return 0.0
        mean_array = np.asarray(mean, dtype=float)
        scale_array = np.asarray(scale, dtype=float)
        scale_array[scale_array < 1e-9] = 1.0
        scaled = (structural.astype(float) - mean_array) / scale_array
        centroid_matrix = np.asarray([centroids[key] for key in sorted(centroids)], dtype=float)
        distances = np.sqrt(((scaled[None, :] - centroid_matrix) ** 2).sum(axis=1))
        return float(distances.min())

    # -------------------------------------------------------------------- detect
    def detect_file(self, path: Path | str) -> Prediction:
        path = Path(path)
        try:
            text = read_source(path)
        except SourceReadError as exc:
            raise DetectionError(f"cannot analyse {path.name}: {exc}") from exc
        return self.detect_text(text, name=str(path), file_size=path.stat().st_size)

    def detect_text(self, text: str, *, name: Optional[str] = None, file_size: Optional[int] = None) -> Prediction:
        vector = self.extractor.extract_text(text)
        blocks = {
            "char": vector.char.reshape(1, -1),
            "token": vector.token.reshape(1, -1),
            "structural": vector.structural.reshape(1, -1),
        }
        calibration = self.bundle.calibration or {}
        labels_meta = self.bundle.labels or {}

        gate_classes: List[str] = list(labels_meta.get("gate_classes") or ["clean", "obfuscated"])
        family_classes: List[str] = list(labels_meta.get("family_classes") or [])
        version_classes: List[str] = list(labels_meta.get("version_classes") or [])
        unreliable = set((self.bundle.training or {}).get("unreliable_versions") or [])

        gate_probabilities = self._run("detector.onnx", blocks)[0]
        if len(gate_probabilities) != len(gate_classes):
            gate_classes = ["clean", "obfuscated"][: len(gate_probabilities)]
        gate_conf = dict(zip(gate_classes, gate_probabilities))
        obfuscation_probability = float(gate_conf.get("obfuscated", gate_probabilities[-1]))
        gate_settings = calibration.get("gate") or {}
        gate_threshold = float(gate_settings.get("threshold", 0.5))
        gate_isotonic = gate_settings.get("isotonic") or {}

        family_probabilities_raw = self._run("family_classifier.onnx", blocks)[0]
        if len(family_probabilities_raw) != len(family_classes):
            raise ModelNotTrainedError(
                "family classifier output does not match the label mapping in the metadata."
            )
        family_settings = calibration.get("family") or {}
        family_temperature = float(family_settings.get("temperature", 1.0))
        family_threshold = float(family_settings.get("threshold", 0.35))
        family_calibrated = self._apply_temperature(family_probabilities_raw, family_temperature)
        order = np.argsort(family_calibrated)[::-1]
        top_family_index = int(order[0])
        top_family_key = family_classes[top_family_index]
        raw_family_confidence = float(family_calibrated[top_family_index])
        calibrated_family_confidence = self._isotonic(family_settings.get("isotonic") or {}, raw_family_confidence)
        ood = (self.bundle.calibration or {}).get("ood") or {}
        ood_score = self._ood_score(vector.structural)
        ood_threshold = float(ood.get("threshold", math.inf))

        family_display: List[Tuple[str, float]] = []
        for index in order:
            display = self.labels.display_name(family_classes[index], None)
            family_display.append((display, float(family_probabilities_raw[index])))
        if family_display:
            residual = max(0.0, 1.0 - calibrated_family_confidence)
            family_display.append(("Unknown", residual))
            total = sum(value for _, value in family_display) or 1.0
            family_display = [(display, value / total) for display, value in family_display]

        structural_summary = self._structural_summary(vector.summary)
        common = dict(
            file=name,
            file_size=int(file_size if file_size is not None else vector.size),
            structural=structural_summary,
            features=vector.summary,
            family_probabilities=family_display,
            obfuscation_probability=obfuscation_probability,
        )
        diagnostics = {
            "gate_threshold": gate_threshold,
            "family_threshold": family_threshold,
            "ood_score": round(ood_score, 4),
            "ood_threshold": None if math.isinf(ood_threshold) else ood_threshold,
            "family_confidence_raw": round(raw_family_confidence, 4),
            "family_confidence_calibrated": round(calibrated_family_confidence, 4),
            "parse_ok": vector.summary.get("parse_ok"),
            "parse_errors": vector.summary.get("parse_errors"),
            "tokens": vector.tokens,
            "model": self.bundle.metadata.get("created_at"),
        }

        # ------------------------------------------------------- clean rejection
        if obfuscation_probability < gate_threshold:
            clean_confidence = self._isotonic(gate_isotonic, 1.0 - obfuscation_probability)
            prediction = Prediction(
                obfuscated=False,
                status=STATUS_CLEAN,
                family_key=None,
                version=None,
                display_name=self.labels.format_detection(None, None, no_obfuscation=True),
                headline="No known obfuscation detected",
                confidence=max(clean_confidence, 1.0 - obfuscation_probability),
                confidence_display=f"Confidence: {(max(clean_confidence, 1.0 - obfuscation_probability)) * 100:.1f}%",
                raw_confidence=1.0 - obfuscation_probability,
                diagnostics=diagnostics,
                **common,
            )
            return self._finalise(prediction)

        # ------------------------------------------------- unknown obfuscator(s)
        evidence_failure = None
        if calibrated_family_confidence < family_threshold:
            evidence_failure = (
                f"family confidence {calibrated_family_confidence * 100:.1f}% below "
                f"threshold {family_threshold * 100:.1f}%"
            )
        elif ood_score > ood_threshold:
            # Out-of-distribution structure alone never vetoes a confident family
            # prediction (new versions of a known obfuscator drift structurally);
            # it only rejects when the family model is unsure as well.
            veto_confidence = float(ood.get("veto_confidence", 0.8))
            if calibrated_family_confidence < veto_confidence:
                evidence_failure = (
                    f"structural distance {ood_score:.2f} exceeds the calibrated rejection bound "
                    f"{ood_threshold:.2f} while family confidence is only "
                    f"{calibrated_family_confidence * 100:.1f}%"
                )
            else:
                diagnostics["ood_warning"] = (
                    f"structure is further from every trained family than the calibrated bound "
                    f"({ood_score:.2f} > {ood_threshold:.2f})"
                )
        elif self.labels.is_negative_family(top_family_key):
            evidence_failure = "the obfuscation gate fired but the family model favours clean source"

        if evidence_failure:
            diagnostics["rejection_reason"] = evidence_failure
            prediction = Prediction(
                obfuscated=True,
                status=STATUS_UNKNOWN,
                family_key=None,
                version=None,
                display_name="Unknown",
                headline="Unknown obfuscator detected",
                confidence=calibrated_family_confidence,
                confidence_display="Confidence: Insufficient evidence",
                raw_confidence=raw_family_confidence,
                diagnostics=diagnostics,
                **common,
            )
            return self._finalise(prediction)

        if diagnostics.get("ood_warning"):
            # Structure drifted away from every trained family: keep the family
            # verdict but damp (never inflate) the reported confidence.
            damped = calibrated_family_confidence * 0.85
            diagnostics["family_confidence_damped_from"] = round(calibrated_family_confidence, 4)
            calibrated_family_confidence = damped
            family_display = [(name, value) for name, value in family_display]

        family_key = top_family_key
        family_name = self.labels.display_name(family_key, None)

        # --------------------------------------------------------- version stage
        version_probabilities = self._run("version_classifier.onnx", blocks)[0]
        if len(version_probabilities) != len(version_classes):
            raise ModelNotTrainedError(
                "version classifier output does not match the label mapping in the metadata."
            )
        mask = np.asarray([class_key.split("::")[0] == family_key for class_key in version_classes])
        version_display: List[Tuple[str, float]] = []
        version_result = (None, 0.0, 0.0)
        version_threshold = float((calibration.get("version") or {}).get("threshold", 0.4))
        version_temperature = float((calibration.get("version") or {}).get("temperature", 1.0))
        version_confidence = 0.0
        if mask.any():
            masked = np.where(mask, version_probabilities, 0.0)
            total = float(masked.sum())
            if total > 0:
                masked = masked / total
                masked = self._apply_temperature(masked[None, :], version_temperature)[0]
                for index in np.argsort(masked)[::-1]:
                    if masked[index] <= 0:
                        continue
                    label = self.labels.label_from_class_key(version_classes[int(index)])
                    version_display.append((label.display_name, float(masked[index])))
                best_index = int(np.argmax(masked))
                candidate_key = version_classes[best_index]
                candidate_label = self.labels.label_from_class_key(candidate_key)
                version_confidence = self._isotonic(
                    (calibration.get("version") or {}).get("isotonic") or {}, float(masked[best_index])
                )
                version_result = (candidate_label.version, float(masked[best_index]), version_confidence)
                diagnostics["version_candidate"] = candidate_label.display_name
                diagnostics["version_unreliable"] = candidate_key in unreliable

        version = version_result[0]
        diagnostics["version_confidence"] = round(version_confidence, 4)
        if (
            version is None
            or version_confidence < version_threshold
            or diagnostics.get("version_unreliable")
            or version in ("unknown",)
        ):
            headline = f"{family_name} detected"
            prediction = Prediction(
                obfuscated=True,
                status=STATUS_FAMILY,
                family_key=family_key,
                version=None,
                display_name=family_name,
                headline=headline,
                confidence=calibrated_family_confidence,
                confidence_display=(
                    f"Version: Unknown\nConfidence: {calibrated_family_confidence * 100:.1f}%"
                ),
                raw_confidence=raw_family_confidence,
                version_probabilities=version_display,
                diagnostics=diagnostics,
                **common,
            )
            return self._finalise(prediction)

        display_name = self.labels.display_name(family_key, version)
        prediction = Prediction(
            obfuscated=True,
            status=STATUS_VERSION,
            family_key=family_key,
            version=version,
            display_name=display_name,
            headline=f"{display_name} detected",
            confidence=version_confidence,
            confidence_display=f"Confidence: {version_confidence * 100:.1f}%",
            raw_confidence=version_result[1],
            version_probabilities=version_display,
            diagnostics=diagnostics,
            **common,
        )
        return self._finalise(prediction)

    # ------------------------------------------------------------------ display
    def _finalise(self, prediction: Prediction) -> Prediction:
        prediction._family_name = (
            self.labels.display_name(prediction.family_key, None) if prediction.family_key else None
        )
        return prediction

    def _structural_summary(self, summary: Dict[str, object]) -> Dict[str, object]:
        scores = summary.get("scores") or {}
        vm = float(scores.get("vm_structure", 0.0) or 0.0)
        control = float(scores.get("control_flow", 0.0) or 0.0)
        encoding = float(scores.get("string_encoding", 0.0) or 0.0)
        opcode = float(scores.get("opcode_dispatch", 0.0) or 0.0)
        return {
            "VM structure": "Detected" if vm >= 0.5 else ("Partial" if vm >= 0.2 else "Not detected"),
            "Control flow": "Flattened" if control >= 0.45 else ("Partly flattened" if control >= 0.25 else "Structured"),
            "String encoding": "Detected" if encoding >= 0.15 else ("Partial" if encoding >= 0.05 else "Not detected"),
            "Opcode dispatch": "Detected" if opcode >= 0.5 else ("Partial" if opcode >= 0.2 else "Not detected"),
            "scores": {
                "vm_structure": round(vm, 3),
                "control_flow": round(control, 3),
                "string_encoding": round(encoding, 3),
                "opcode_dispatch": round(opcode, 3),
            },
            "dispatch_loops": int(summary.get("dispatch_loops", 0) or 0),
            "parse_ok": bool(summary.get("parse_ok", False)),
        }

    def render(
        self,
        prediction: Prediction,
        *,
        top: int = 5,
        verbose: bool = False,
    ) -> str:
        family_probabilities = prediction.family_probabilities[: top + 1]
        primary_keys = ("VM structure", "Control flow", "String encoding", "Opcode dispatch")
        structural_lines = [(name, str(prediction.structural[name])) for name in primary_keys if name in prediction.structural]
        extra: List[str] = []
        if prediction.status == STATUS_FAMILY:
            extra.append("Version could not be determined reliably for this sample.")
        if prediction.status == STATUS_UNKNOWN:
            extra.append("The script looks obfuscated but does not match any trained obfuscator.")
        if prediction.status == STATUS_CLEAN:
            extra.append("The script looks like ordinary (non-obfuscated) Luau source.")
        verbose_lines: List[str] = []
        if verbose:
            extra_structural = [
                (name, str(value))
                for name, value in prediction.structural.items()
                if name not in {"scores", "VM structure", "Control flow", "String encoding", "Opcode dispatch"}
            ]
            if extra_structural:
                verbose_lines.append("Structural details:")
                for name, value in extra_structural:
                    verbose_lines.append(f"  {name}: {value}")
            version_probabilities = prediction.version_probabilities[:top]
            if version_probabilities:
                verbose_lines.append("Version probabilities:")
                for name, probability in version_probabilities:
                    verbose_lines.append(f"  {name:<20s}{probability * 100:5.1f}%")
            verbose_lines.append("Diagnostics:")
            for key, value in prediction.diagnostics.items():
                verbose_lines.append(f"  {key}: {value}")
            verbose_lines.append("Feature summary:")
            for key, value in prediction.features.items():
                verbose_lines.append(f"  {key}: {value}")
        return format_detection_report(
            file_label=predictions_filename(prediction),
            file_size=prediction.file_size,
            headline=prediction.headline,
            confidence_line=prediction.confidence_display,
            family_probabilities=family_probabilities,
            structural=structural_lines,
            extra_lines=extra,
            verbose_lines=verbose_lines,
        )


def predictions_filename(prediction: Prediction) -> str:
    name = prediction.file or "<memory>"
    try:
        return Path(name).name
    except Exception:  # pragma: no cover - defensive
        return name
