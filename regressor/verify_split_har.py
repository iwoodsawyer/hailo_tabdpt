"""Compare chained full-precision split HARs with their ONNX counterparts."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import resource
import sys

import numpy as np
import onnx
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "classifier"))
from host_preprocess import preprocess_features

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "normalized_y", "mean_y", "std_y")
OUTPUTS = ("predictions", "probabilities", "borders")


def io_mapping(runner, path, input_names, output_names):
    hn = runner.get_hn_dict()
    layers = hn["layers"]
    inputs = {}
    for name, layer in layers.items():
        if layer["type"] != "input_layer":
            continue
        aliases = layer["original_names"]
        if len(aliases) != 1 or aliases[0] not in input_names or aliases[0] in inputs:
            raise ValueError(f"Unexpected HAR input aliases: {name}: {aliases}")
        inputs[aliases[0]] = (name, layer["output_shapes"][0])
    if set(inputs) != set(input_names):
        raise ValueError(f"HAR inputs do not match ONNX: {list(inputs)}")

    graph = onnx.load(str(path), load_external_data=False).graph
    producers = {name: node.name for node in graph.node for name in node.output}
    outputs = []
    for name in hn["net_params"]["output_layers_order"]:
        aliases = layers[name]["original_names"]
        matches = [output for output in output_names
                   if producers.get(output) in aliases or output in aliases]
        if len(matches) != 1:
            raise ValueError(f"Cannot map HAR output {name}: {aliases}")
        outputs.append(matches[0])
    if set(outputs) != set(output_names) or len(outputs) != len(output_names):
        raise ValueError(f"HAR outputs do not match ONNX: {outputs}")
    return inputs, outputs


def infer(runner, context, mapping, values):
    inputs, outputs = mapping
    supplied = {}
    for alias, (name, declared_shape) in inputs.items():
        value = values[alias]
        shape = tuple(1 if dim == -1 else dim for dim in declared_shape)
        if shape != (1, 1, *value.shape[1:]):
            raise ValueError(f"Unexpected HAR input layout for {alias}: {shape} vs {value.shape}")
        supplied[name] = np.ascontiguousarray(value.reshape(shape))
    actual = runner.infer(context, supplied, batch_size=1)
    if len(actual) != len(outputs):
        raise ValueError(f"Unexpected HAR output count: {len(actual)}")
    return dict(zip(outputs, (np.asarray(value) for value in actual), strict=True))


def compare(actual, expected, label, maxima):
    for name, wanted in expected.items():
        value = actual[name].reshape(wanted.shape)
        if not np.isfinite(value).all() or not np.isfinite(wanted).all():
            raise ValueError(f"Non-finite {label} {name}")
        error = float(np.max(np.abs(value - wanted)))
        maxima[f"{label}.{name}"] = max(maxima.get(f"{label}.{name}", 0.0), error)
        np.testing.assert_allclose(value, wanted, rtol=1e-3, atol=1e-4, equal_nan=False,
                                   err_msg=f"{label} {name}")
        actual[name] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the prepared ONNX and HAR pairs")
    parser.add_argument("--evaluation", type=Path,
                        default=ROOT / "calibration-airfoil" / "evaluation-standardized.npz")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--memory-limit-gib", type=int, default=12)
    parser.add_argument("--prefix", default="tabdpt_v1_3_regressor_block")
    parser.add_argument("--host-preprocessing", action="store_true",
                        help="Preprocess features for a host-preprocessed block 1")
    args = parser.parse_args()
    if args.tasks < 1 or args.memory_limit_gib < 1:
        parser.error("--tasks and --memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in INPUTS}
    if args.host_preprocessing:
        data["context_x"], data["target_x"] = preprocess_features(
            data["context_x"], data["target_x"])
    count = data["context_x"].shape[0]
    if args.tasks > count:
        parser.error(f"--tasks must not exceed {count}")
    paths = [args.directory / f"{args.prefix}_{index}_prepared.onnx" for index in (1, 2)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for path in paths]
    input_shapes = {value.name: tuple(value.shape) for value in sessions[0].get_inputs()}
    if set(input_shapes) != set(INPUTS):
        raise ValueError("Unexpected ONNX input names")
    for key, shape in input_shapes.items():
        value = data[key]
        if (value.shape != (count, *shape) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid {key}: {value.shape}, {value.dtype}")

    for session, names_in, names_out in zip(sessions, (INPUTS, STATE), (STATE, OUTPUTS), strict=True):
        if tuple(item.name for item in session.get_inputs()) != names_in:
            raise ValueError("Unexpected ONNX input names")
        if tuple(item.name for item in session.get_outputs()) != names_out:
            raise ValueError("Unexpected ONNX output names")
    runners = [ClientRunner(har=str(path.with_suffix(".har"))) for path in paths]
    mappings = [io_mapping(runner, path, names_in, names_out)
                for runner, path, names_in, names_out in
                zip(runners, paths, (INPUTS, STATE), (STATE, OUTPUTS), strict=True)]
    maxima = {}
    with ExitStack() as stack:
        contexts = [stack.enter_context(runner.infer_context(InferenceContext.SDK_NATIVE))
                    for runner in runners]
        for index in range(args.tasks):
            inputs = {key: data[key][index] for key in INPUTS}
            expected_state = dict(zip(STATE, sessions[0].run(list(STATE), inputs), strict=True))
            expected_outputs = dict(zip(OUTPUTS, sessions[1].run(list(OUTPUTS), expected_state), strict=True))
            state = infer(runners[0], contexts[0], mappings[0], inputs)
            compare(state, expected_state, "boundary", maxima)
            outputs = infer(runners[1], contexts[1], mappings[1], state)
            compare(outputs, expected_outputs, "chained", maxima)
            print(f"VALIDATED task={index}", flush=True)
    print("MAX ABS ERROR", maxima, flush=True)


if __name__ == "__main__":
    main()
