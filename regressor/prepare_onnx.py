import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort


parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
args = parser.parse_args()
destination = args.model.with_name(args.model.stem + "_prepared.onnx")
if destination.exists() or destination.with_name(destination.name + ".data").exists():
    parser.error("Prepared ONNX and external-data outputs must be new")
model = onnx.load(str(args.model))
constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
producers = {name: node for node in model.graph.node for name in node.output}
consumers = {}
for node in model.graph.node:
    for name in node.input:
        consumers.setdefault(name, []).append(node)
shapes = {
    value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
    for value in list(model.graph.input) + list(model.graph.value_info)
}
restored_reductions = set()
for node in model.graph.node:
    if node.op_type != "Reshape" or node.input[1] not in constants:
        continue
    source = producers.get(node.input[0])
    if source is None or source.op_type not in {"ReduceMean", "ReduceSum"}:
        continue
    if len(consumers[node.input[0]]) != 1 or any(
        value.name == node.input[0] for value in model.graph.output
    ):
        continue
    attributes = {attr.name: attr for attr in source.attribute}
    if "keepdims" not in attributes or attributes["keepdims"].i != 0:
        continue
    if len(source.input) != 2 or source.input[1] not in constants:
        continue
    shape = shapes.get(source.input[0], [])
    if not shape or not all(shape):
        continue
    axes = set(int(axis) % len(shape) for axis in constants[source.input[1]].flat)
    restored = [1 if axis in axes else size for axis, size in enumerate(shape)]
    if list(constants[node.input[1]].flat) != restored:
        continue
    # Keep singleton reduction axes instead of reintroducing them as ambiguous layout groups.
    attributes["keepdims"].i = 1
    source.output[0] = node.output[0]
    restored_reductions.add(node.output[0])
nodes = []
folded = 0
biases = 0
for node in model.graph.node:
    if node.op_type == "Reshape" and node.output[0] in restored_reductions:
        continue
    if node.op_type in {"Constant", "Unsqueeze", "Squeeze", "Reshape", "Concat", "Transpose", "Cast", "Slice", "Gather"} and all(
        name in constants for name in node.input
    ):
        values = ReferenceEvaluator(node).run(None, {name: constants[name] for name in node.input})
        for name, value in zip(node.output, values, strict=True):
            constants[name] = value
            model.graph.initializer.append(numpy_helper.from_array(value, name))
        folded += 1
        continue
    if node.op_type == "LayerNormalization" and len(node.input) == 2:
        name = node.name + "_zero_bias"
        model.graph.initializer.append(numpy_helper.from_array(np.zeros_like(constants[node.input[1]]), name))
        node.input.append(name)
        biases += 1
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
used = {name for node in nodes for name in node.input} | {value.name for value in model.graph.output}
initializers = [tensor for tensor in model.graph.initializer if tensor.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
onnx.save_model(model, str(destination), save_as_external_data=True, all_tensors_to_one_file=True,
                location=destination.name + ".data", size_threshold=1024)
onnx.checker.check_model(str(destination))
print("FOLDED", folded, "LAYER NORM BIASES", biases,
      "PRESERVED REDUCTION AXES", len(restored_reductions), flush=True)
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.log_severity_level = 3
sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            for path in (args.model, destination)]
rng = np.random.default_rng(19)
for case in range(2):
    inputs = {}
    for value in sessions[0].get_inputs():
        if value.type == "tensor(float)":
            inputs[value.name] = rng.standard_normal(value.shape).astype(np.float32)
        elif value.type == "tensor(int64)":
            inputs[value.name] = rng.integers(0, 2, size=value.shape, dtype=np.int64)
        else:
            raise ValueError(f"Unsupported probe input type: {value.type}")
    for actual, expected in zip(sessions[1].run(None, inputs), sessions[0].run(None, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)
print("PREPARATION EXACT PARITY", destination, flush=True)
