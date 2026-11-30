import argparse
from pathlib import Path
import resource

import numpy as np
import onnx
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext


parser = argparse.ArgumentParser()
parser.add_argument("har", type=Path)
parser.add_argument("--metadata-only", action="store_true")
parser.add_argument("--classification", action="store_true",
                    help="Validate classifier logits/probabilities with integral float32 labels")
args = parser.parse_args()
resource.setrlimit(resource.RLIMIT_DATA, (4 * 1024**3, 4 * 1024**3))
runner = ClientRunner(har=str(args.har))
hn = runner.get_hn_dict()
inputs = {name: layer for name, layer in hn["layers"].items() if layer["type"] == "input_layer"}
outputs = {name: layer for name, layer in hn["layers"].items() if layer["type"] == "output_layer"}
print("NET PARAMS", hn["net_params"], flush=True)
for name, layer in {**inputs, **outputs}.items():
    print("IO", name, layer["original_names"], layer["output_shapes"], flush=True)
if args.metadata_only:
    raise SystemExit(0)

path = args.har.with_suffix(".onnx")
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.log_severity_level = 3
session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
graph = onnx.load(str(path), load_external_data=False).graph
producers = {name: node.name for node in graph.node for name in node.output}
output_names = [value.name for value in session.get_outputs()]
if args.classification:
    class_count = next(value.shape[-1] for value in session.get_outputs() if value.name == "logits")
order = hn["net_params"]["output_layers_order"]
output_indices = []
for name in order:
    original_names = hn["layers"][name]["original_names"]
    matches = [index for index, value in enumerate(output_names)
               if producers[value] in original_names or value in original_names]
    if len(matches) != 1:
        raise ValueError(f"Cannot map output {name}: {original_names}")
    output_indices.append(matches[0])

rng = np.random.default_rng(53)
with runner.infer_context(InferenceContext.SDK_NATIVE) as context:
    for case in range(5):
        values = {value.name: rng.standard_normal(value.shape).astype(np.float32)
                  for value in session.get_inputs()}
        if args.classification:
            values["context_y"] = rng.integers(
                0, class_count, size=values["context_y"].shape
            ).astype(np.float32)
        if case == 1:
            values["context_x"][:, 1] = values["context_x"][:, 0]
            values["context_x"][..., 0] = 1
        elif case == 2:
            values["context_x"][..., 0] = 2 + values["context_x"][..., 0] * 1e-5
            if not args.classification:
                y = values["context_y"]
                y *= 10000 / np.max(np.abs(y))
        elif case == 3:
            values["context_x"][0, 0, 0] = 10000
            values["target_x"][0, 1, 1] = -10000
        elif case == 4:
            values["context_x"].fill(0)
            values["context_y"].fill(1)
        for value in values.values():
            if not np.isfinite(value).all() or np.max(np.abs(value)) > 10000:
                raise ValueError("Finite-input HAR requires values within [-10000,10000]")
        supplied = {}
        for name, layer in inputs.items():
            if len(layer["original_names"]) != 1:
                raise ValueError(f"Unexpected input aliases: {layer['original_names']}")
            original_name = layer["original_names"][0]
            value = values[original_name]
            shape = [1 if dim == -1 else dim for dim in layer["output_shapes"][0]]
            if shape != [1, 1, *value.shape[1:]]:
                raise ValueError(f"Unexpected Hailo input layout: {name}: {shape}")
            supplied[name] = value.reshape(shape)
        expected = session.run(None, values)
        actual = runner.infer(context, supplied, batch_size=1)
        if len(actual) != len(output_indices):
            raise ValueError(f"Unexpected number of Hailo outputs: {len(actual)}")
        for value, index in zip(actual, output_indices, strict=True):
            wanted = expected[index]
            value = np.asarray(value).reshape(wanted.shape)
            error = float(np.max(np.abs(value - wanted)))
            scaled_error = float(np.max(np.abs(value - wanted) / (1 + np.abs(wanted))))
            print("FULL HAR PARITY", case, output_names[index], "abs", error,
                  "scaled", scaled_error, flush=True)
            np.testing.assert_allclose(value, wanted, rtol=1e-3, atol=1e-4)
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite Hailo output: {output_names[index]}")
            if output_names[index] == "probabilities":
                np.testing.assert_allclose(value.sum(-1), 1, rtol=1e-4, atol=1e-4)
                if np.any(value < 0):
                    raise ValueError("Negative histogram probabilities")
            elif output_names[index] == "borders" and np.any(np.diff(value, axis=-1) < 0):
                raise ValueError("Histogram borders are not monotonic")
