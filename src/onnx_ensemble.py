"""ONNX export and graph-level ensembling.

Each stage of the detector (obfuscation gate, family, version) is an ensemble of
three block models that live in different feature spaces:

============  ==================================================
block         input
============  ==================================================
char          ``float32[N, char_ngram_dim]``
token         ``float32[N, token_ngram_dim]``
structural    ``float32[N, structural_dim]``
============  ==================================================

The block models are exported to ONNX individually, then merged into a single
graph whose output is the weighted average of the member probability matrices.
Merging is done by copying nodes/initializers from each subgraph with unique
name prefixes and splicing in ``Mul``/``Sum`` nodes, so inference needs exactly
one ONNX Runtime session per stage and no Python-side model arithmetic.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

__all__ = [
    "OnnxExportError",
    "export_sklearn_model",
    "export_lightgbm_model",
    "strip_zipmap",
    "merge_probability_models",
    "validate_model",
    "model_checksum",
]


class OnnxExportError(RuntimeError):
    pass


def _convert_sklearn(model, n_features: int, target_opset: int = 15) -> onnx.ModelProto:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    options = {id(model): {"zipmap": False}}
    try:
        onx = convert_sklearn(
            model,
            initial_types=[("input", FloatTensorType([None, n_features]))],
            options=options,
            target_opset=target_opset,
        )
    except Exception as exc:  # pragma: no cover - depends on estimator
        raise OnnxExportError(f"skl2onnx could not convert {type(model).__name__}: {exc}") from exc
    return onx


def strip_zipmap(model: onnx.ModelProto, n_classes: Optional[int] = None) -> onnx.ModelProto:
    """Remove a trailing ``ZipMap`` so the model returns a dense probability tensor."""
    graph = model.graph
    zip_nodes = [node for node in graph.node if node.op_type == "ZipMap"]
    if not zip_nodes:
        # Still make sure the float probability output carries a usable shape.
        for output in graph.output:
            if output.type.tensor_type.elem_type == TensorProto.FLOAT:
                if not output.type.tensor_type.HasField("shape"):
                    dims = ["batch", n_classes or "classes"]
                    output.type.tensor_type.shape.CopyFrom(
                        helper.make_tensor_value_info("x", TensorProto.FLOAT, dims).type.tensor_type.shape
                    )
        return model
    zip_node = zip_nodes[0]
    source = zip_node.input[0]
    graph.node.remove(zip_node)
    del graph.output[:]
    dims: List[object] = ["batch", int(n_classes)] if n_classes else ["batch", "classes"]
    graph.output.append(helper.make_tensor_value_info(source, TensorProto.FLOAT, dims))
    return model


def export_lightgbm_model(
    model, n_features: int, n_classes: Optional[int] = None, target_opset: int = 15
) -> onnx.ModelProto:
    try:
        from onnxmltools.convert import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType
    except Exception as exc:  # pragma: no cover - optional dependency
        raise OnnxExportError(f"onnxmltools unavailable: {exc}") from exc
    try:
        onx = convert_lightgbm(
            model,
            initial_types=[("input", FloatTensorType([None, n_features]))],
            target_opset=target_opset,
        )
    except Exception as exc:  # pragma: no cover - version dependent
        raise OnnxExportError(f"onnxmltools could not convert LightGBM model: {exc}") from exc
    classes = n_classes or len(getattr(model, "classes_", []) or [])
    return strip_zipmap(onx, classes)


def export_sklearn_model(model, n_features: int, target_opset: int = 15) -> onnx.ModelProto:
    return _convert_sklearn(model, n_features, target_opset)


# --------------------------------------------------------------------------- #
# Graph merging
# --------------------------------------------------------------------------- #
def _prefix_model(model_source: onnx.ModelProto, prefix: str, input_name: str) -> Tuple[List, List]:
    """Copy nodes/initializers of *model* renaming every tensor with *prefix*.

    The sub-graph's single input is renamed to *input_name* so the merged graph
    exposes self-describing inputs such as ``m0__char``.
    """
    model = onnx.ModelProto()
    model.CopyFrom(model_source)
    graph = model.graph
    original_input = graph.input[0].name
    if original_input != input_name:
        graph.input[0].name = input_name
        for node in graph.node:
            for index, name in enumerate(node.input):
                if name == original_input:
                    node.input[index] = input_name

    def rename(name: str) -> str:
        return f"{prefix}__{name}" if name else name

    initializers = []
    for initializer in graph.initializer:
        copy = onnx.TensorProto()
        copy.CopyFrom(initializer)
        copy.name = rename(initializer.name)
        initializers.append(copy)

    nodes = []
    for node in graph.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copy.name = rename(node.name) if node.name else rename(f"node{len(nodes)}")
        del copy.input[:]
        copy.input.extend(rename(name) for name in node.input)
        del copy.output[:]
        copy.output.extend(rename(name) for name in node.output)
        nodes.append(copy)

    return nodes, initializers


def _dims_of(value_info: onnx.ValueInfoProto) -> List[object]:
    dims: List[object] = []
    try:
        for dim in value_info.type.tensor_type.shape.dim:
            if dim.HasField("dim_value") and dim.dim_value > 0:
                dims.append(int(dim.dim_value))
            elif dim.dim_param:
                dims.append(dim.dim_param)
            else:
                dims.append("batch")
    except Exception:  # pragma: no cover - malformed value info
        return ["batch", "features"]
    return dims or ["batch", "features"]


def _input_dims(model: onnx.ModelProto) -> List[object]:
    return _dims_of(model.graph.input[0])


def _output_classes(model: onnx.ModelProto) -> int:
    for output in model.graph.output:
        if output.type.tensor_type.elem_type == TensorProto.FLOAT:
            dims = _dims_of(output)
            if len(dims) >= 2 and isinstance(dims[-1], int):
                return int(dims[-1])
    for node in model.graph.node:
        if node.op_type == "ZipMap":
            return 0
    return 0


def _probability_output(model: onnx.ModelProto) -> str:
    graph = model.graph
    outputs = list(graph.output)
    # ZipMap output is a sequence of maps: prefer a float tensor output.
    for output in outputs:
        if output.type.tensor_type.elem_type == TensorProto.FLOAT:
            return output.name
    for node in graph.node:
        if node.op_type == "ZipMap":
            return node.input[0]
    return outputs[0].name


def _probe_output_shape(model: onnx.ModelProto) -> Tuple[int, ...]:
    """Run the model once on zeros to learn the real probability output shape."""
    import onnxruntime as rt

    session = rt.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    item = session.get_inputs()[0]
    dims = [dim if isinstance(dim, int) and dim > 0 else 2 for dim in item.shape]
    feed = np.zeros(dims, dtype=np.float32)
    output_name = _probability_output(model)
    outputs = session.run([output_name], {item.name: feed})
    return tuple(np.asarray(outputs[0]).shape)


def merge_probability_models(
    parts: Sequence[Tuple[onnx.ModelProto, str, float]],
    *,
    output_name: str = "probabilities",
    graph_name: str = "ensemble",
    expected_classes: Optional[Sequence[int]] = None,
) -> onnx.ModelProto:
    """Merge ``(model, input_name, weight)`` triples into one probability-averaging graph."""
    nodes: List[onnx.NodeProto] = []
    initializers: List[onnx.TensorProto] = []
    inputs: List[onnx.ValueInfoProto] = []
    weighted: List[str] = []
    opset = 15
    opsets: Dict[str, int] = {"": 15}

    for index, (model, input_name, weight) in enumerate(parts):
        prefix = f"m{index}"
        prob_shape: Tuple[int, ...] = ()
        if expected_classes is not None:
            prob_shape = _probe_output_shape(model)
        expected = int(expected_classes[index]) if expected_classes is not None else 0
        model_nodes, model_initializers = _prefix_model(model, prefix, input_name)
        nodes.extend(model_nodes)
        initializers.extend(model_initializers)
        actual_input = f"{prefix}__{input_name}"
        dims = _input_dims(model)
        inputs.append(helper.make_tensor_value_info(actual_input, TensorProto.FLOAT, dims))
        probability_tensor = f"{prefix}__{_probability_output(model)}"
        # Binary classifiers exported from LightGBM return a single column of
        # P(class=1); rebuild the full [N, 2] matrix so every member of the
        # ensemble speaks the same tensor layout.
        single_column = expected == 2 and (
            len(prob_shape) == 1 or (len(prob_shape) == 2 and prob_shape[1] == 1)
        )
        if single_column:
            one_name = f"{prefix}__one"
            initializers.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), one_name))
            if len(prob_shape) == 1:
                axes_name = f"{prefix}__axes"
                initializers.append(numpy_helper.from_array(np.asarray([1], dtype=np.int64), axes_name))
                expanded = f"{prefix}__expanded"
                nodes.append(helper.make_node("Unsqueeze", [probability_tensor, axes_name], [expanded]))
                probability_tensor = expanded
            negated = f"{prefix}__negated"
            nodes.append(helper.make_node("Sub", [one_name, probability_tensor], [negated]))
            stacked = f"{prefix}__stacked"
            nodes.append(helper.make_node("Concat", [negated, probability_tensor], [stacked], axis=1))
            probability_tensor = stacked
        weight_name = f"{prefix}__weight"
        initializers.append(
            numpy_helper.from_array(np.asarray([weight], dtype=np.float32), weight_name)
        )
        scaled = f"{prefix}__scaled"
        nodes.append(helper.make_node("Mul", [probability_tensor, weight_name], [scaled]))
        weighted.append(scaled)
        num_classes = _output_classes(model)
        for opset_import in model.opset_import:
            domain = opset_import.domain or ""
            opsets[domain] = max(opsets.get(domain, 0), int(opset_import.version))
            if domain in ("", "ai.onnx"):
                opset = max(opset, int(opset_import.version))

    if len(weighted) == 1:
        nodes.append(helper.make_node("Identity", [weighted[0]], [output_name]))
    else:
        running = weighted[0]
        for index, tensor in enumerate(weighted[1:], start=1):
            target = output_name if index == len(weighted) - 1 else f"sum{index}"
            nodes.append(helper.make_node("Add", [running, tensor], [target]))
            running = target

    graph = helper.make_graph(
        nodes,
        graph_name,
        inputs,
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch", num_classes or "classes"])],
        initializer=initializers,
    )
    merged = helper.make_model(graph, producer_name="luau-obfuscator-detector")
    del merged.opset_import[:]
    for domain, version in sorted(opsets.items()):
        entry = merged.opset_import.add()
        entry.domain = domain
        entry.version = max(13, version) if domain == "" else version
    merged.ir_version = min(merged.ir_version, 9)
    onnx.checker.check_model(merged)
    return merged


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def validate_model(model: onnx.ModelProto | Path | str, *, sample_inputs: Optional[Dict[str, np.ndarray]] = None) -> bool:
    """Structural check plus (optional) real inference to prove the graph runs.

    Returns ``True`` only when the graph passes the ONNX checker and produces a
    finite ``[N, k]`` probability matrix.  Never raises: callers decide whether a
    failure is fatal (training does, discovery does not).
    """
    try:
        if isinstance(model, (Path, str)):
            model = onnx.load(str(model))
        onnx.checker.check_model(model)
    except Exception:
        return False
    import onnxruntime as rt

    try:
        session = rt.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    except Exception:
        return False
    if not session.get_outputs():
        return False
    feeds: Dict[str, np.ndarray] = {}
    for item in session.get_inputs():
        if sample_inputs and item.name in sample_inputs:
            feeds[item.name] = sample_inputs[item.name]
        elif sample_inputs and len(sample_inputs) == len(session.get_inputs()):
            feeds[item.name] = list(sample_inputs.values())[list(session.get_inputs()).index(item)]
        else:
            shape = [dim if isinstance(dim, int) else 2 for dim in item.shape]
            feeds[item.name] = np.zeros(shape, dtype=np.float32)
    output_names = [item.name for item in session.get_outputs()]
    probability_names = [name for name in output_names if "prob" in name.lower()]
    selected = probability_names[0] if probability_names else output_names[-1]
    try:
        outputs = session.run([selected], feeds)
    except Exception:
        return False
    if not outputs:
        return False
    probabilities = np.asarray(outputs[0], dtype=np.float64)
    if probabilities.ndim == 1:
        # Binary classifiers may expose a single P(class=1) column.
        probabilities = probabilities.reshape(-1, 1)
    if probabilities.ndim != 2:
        return False
    if not np.isfinite(probabilities).all():
        return False
    return True


def model_checksum(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
