"""ONNX ensemble graph: merging must never change the members' probabilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import onnx  # noqa: E402
import onnxruntime as rt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.onnx_ensemble import (  # noqa: E402
    export_sklearn_model,
    merge_probability_models,
    model_checksum,
    validate_model,
)


def _probability_matrix(session: rt.InferenceSession, array: np.ndarray) -> np.ndarray:
    name = next((item.name for item in session.get_outputs() if "prob" in item.name.lower()), None)
    assert name, [item.name for item in session.get_outputs()]
    return session.run([name], {session.get_inputs()[0].name: array.astype(np.float32)})[0]


def _fit(n_classes: int, n_features: int = 12, rows: int = 240, seed: int = 0):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, n_features)).astype(np.float32)
    weights = rng.normal(size=(n_classes, n_features))
    logits = features @ weights.T
    labels = logits.argmax(axis=1)
    model = LogisticRegression(max_iter=500).fit(features, labels)
    return model, features


@pytest.mark.parametrize("n_classes", [2, 5])
def test_merged_probabilities_equal_member_probabilities(n_classes: int, tmp_path: Path):
    model_a, features = _fit(n_classes, seed=1)
    model_b, _ = _fit(n_classes, seed=2)
    graph_a = export_sklearn_model(model_a, features.shape[1])
    graph_b = export_sklearn_model(model_b, features.shape[1])

    merged = merge_probability_models(
        [(graph_a, "char", 0.6), (graph_b, "token", 0.4)],
        expected_classes=[n_classes, n_classes],
    )
    merged_path = tmp_path / "merged.onnx"
    onnx.save(merged, str(merged_path))
    assert validate_model(merged_path)

    session = rt.InferenceSession(str(merged_path), providers=["CPUExecutionProvider"])
    assert {item.name for item in session.get_inputs()} == {"m0__char", "m1__token"}
    outputs = session.run(None, {"m0__char": features, "m1__token": features})
    combined = outputs[[item.name for item in session.get_outputs()].index("probabilities")]

    expected_a = model_a.predict_proba(features)
    expected_b = model_b.predict_proba(features)
    expected = 0.6 * expected_a + 0.4 * expected_b
    assert combined.shape == expected.shape
    assert np.allclose(combined, expected, atol=1e-5)
    assert np.allclose(combined.sum(axis=1), 1.0, atol=1e-5)


def test_merging_does_not_mutate_the_member_graph():
    model_a, features = _fit(3, seed=5)
    graph_a = export_sklearn_model(model_a, features.shape[1])
    original_inputs = [item.name for item in graph_a.graph.input]
    merge_probability_models([(graph_a, "char", 1.0)], expected_classes=[3])
    assert [item.name for item in graph_a.graph.input] == original_inputs


def test_validate_model_rejects_broken_graphs(tmp_path: Path):
    model_a, features = _fit(3, seed=6)
    graph = export_sklearn_model(model_a, features.shape[1])
    broken = onnx.ModelProto()
    broken.CopyFrom(graph)
    del broken.graph.output[:]
    path = tmp_path / "broken.onnx"
    onnx.save(broken, str(path))
    assert validate_model(path) is False


def test_model_checksum_changes_with_content(tmp_path: Path):
    model_a, features = _fit(3, seed=7)
    one = tmp_path / "one.onnx"
    two = tmp_path / "two.onnx"
    onnx.save(export_sklearn_model(model_a, features.shape[1]), str(one))
    two.write_bytes(one.read_bytes() + b"\x00")
    assert model_checksum(one) != model_checksum(two)
    assert model_checksum(two) == model_checksum(two)
