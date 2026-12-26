"""ONNX serving contract: input names, probability outputs, validation, metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from src.classifier import ObfuscatorDetector  # noqa: E402
from src.label_manager import LabelManager  # noqa: E402
from src.model_manager import (  # noqa: E402
    METADATA_FILENAME,
    REQUIRED_MODELS,
    ModelBundle,
    ModelNotTrainedError,
)
from src.onnx_ensemble import validate_model  # noqa: E402

EXPECTED_INPUTS = {"m0__char", "m1__token", "m2__structural"}


@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists(),
    reason="trained models are not present",
)
@pytest.mark.parametrize("model_name", REQUIRED_MODELS)
def test_onnx_models_expose_the_serving_contract(model_name: str):
    model_dir = Path(__file__).resolve().parent.parent / "models"
    path = model_dir / model_name
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    graph_inputs = {item.name for item in model.graph.input}
    assert EXPECTED_INPUTS <= graph_inputs, graph_inputs
    output_names = [item.name for item in model.graph.output]
    assert any("prob" in name.lower() for name in output_names), output_names
    assert validate_model(path)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists(),
    reason="trained models are not present",
)
def test_metadata_matches_model_files():
    model_dir = Path(__file__).resolve().parent.parent / "models"
    metadata = json.loads((model_dir / METADATA_FILENAME).read_text())
    assert metadata["trained"] is True
    assert set(metadata["onnx"]["models"]) == set(REQUIRED_MODELS)
    for name, info in metadata["onnx"]["models"].items():
        on_disk = (model_dir / name).stat().st_size
        assert info["size_bytes"] == on_disk
        assert info["sha256"]
    assert metadata["labels"]["family_classes"]
    assert metadata["labels"]["version_classes"]
    assert metadata["calibration"]["gate"]["threshold"] >= 0
    assert metadata["feature_config"]["structural_features"] > 0


@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists(),
    reason="trained models are not present",
)
def test_bundle_inference_is_probabilistic():
    model_dir = Path(__file__).resolve().parent.parent / "models"
    bundle = ModelBundle.load(model_dir)
    detector = ObfuscatorDetector(bundle=bundle, labels=LabelManager.load())
    assert bundle.metadata["trained"] is True
    char = np.zeros((1, bundle.feature_config.char_ngram_dim), dtype=np.float32)
    token = np.zeros((1, bundle.feature_config.token_ngram_dim), dtype=np.float32)
    structural = np.zeros((1, bundle.metadata["feature_config"]["structural_features"]), dtype=np.float32)
    for name, n_classes in (
        ("detector.onnx", len(bundle.metadata["labels"]["gate_classes"])),
        ("family_classifier.onnx", len(bundle.metadata["labels"]["family_classes"])),
        ("version_classifier.onnx", len(bundle.metadata["labels"]["version_classes"])),
    ):
        probabilities = detector._run(name, {"char": char, "token": token, "structural": structural})
        assert probabilities.shape == (1, n_classes)
        assert np.isfinite(probabilities).all()
        assert probabilities.min() >= 0.0
        assert probabilities[0].sum() == pytest.approx(1.0, abs=1e-4)


def test_missing_models_raise_a_clear_error(tmp_path: Path):
    with pytest.raises(ModelNotTrainedError) as excinfo:
        ModelBundle.load(tmp_path)
    message = str(excinfo.value).lower()
    assert "train" in message
    assert "train.py" in message


class _FakeSession:
    """Stand-in for an onnxruntime session exposing a bogus input name."""

    def __init__(self, input_names):
        self._input_names = input_names

    def get_inputs(self):
        return [type("Input", (), {"name": name, "shape": [1, 4]})() for name in self._input_names]

    def get_outputs(self):
        return [type("Output", (), {"name": "probabilities", "shape": [1, 2]})()]

    def run(self, names, feeds):  # pragma: no cover - must never be reached
        raise AssertionError("session.run should not be called for inconsistent models")


def test_unknown_input_name_is_rejected_clearly():
    """An inconsistent model package must fail loudly instead of guessing a block."""
    bundle = ModelBundle(directory=Path("."), metadata={}, sessions={"detector.onnx": _FakeSession(["x0"])})
    detector = ObfuscatorDetector(bundle=bundle, labels=LabelManager.load())
    with pytest.raises(ModelNotTrainedError) as excinfo:
        detector._run("detector.onnx", {"char": np.zeros((1, 4), dtype=np.float32)})
    assert "unexpected input name" in str(excinfo.value)
