"""Evaluate chained classifier split HARs against held-out CPU ONNX results."""

import argparse
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_client.exposed_definitions import States

from host_preprocess import preprocess_features

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "regressor"))
from verify_split_har import io_mapping

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


def run_block(directory, prefix, index, input_names, output_names, values, count):
    onnx_path = directory / f"{prefix}_{index}_prepared.onnx"
    runner = ClientRunner(har=str(directory / f"block{index}-quantized.har"))
    if runner.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Expected quantized block {index}, got {runner.state}")
    inputs, outputs = io_mapping(runner, onnx_path, input_names, output_names)
    supplied = {}
    for alias, (name, shape) in inputs.items():
        value = values[alias]
        if (value.shape != (count, *shape[1:]) or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError(f"Invalid block {index} input {alias}: {value.shape}")
        supplied[name] = np.ascontiguousarray(value)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    shapes = {value.name: tuple(value.shape) for value in session.get_outputs()}
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        result = runner.infer(context, supplied, batch_size=1)
    if len(result) != len(outputs):
        raise ValueError("Unexpected output count")
    mapped = {}
    for alias, value in zip(outputs, result, strict=True):
        value = np.asarray(value, dtype=np.float32)
        shape = (count, *shapes[alias])
        if value.size != np.prod(shape) or not np.isfinite(value).all():
            raise ValueError(f"Invalid block {index} output {alias}: {value.shape}")
        mapped[alias] = np.ascontiguousarray(value.reshape(shape))
    return mapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "calibration-letter16" / "evaluation.npz")
    parser.add_argument("--baseline", type=Path, default=ROOT / "calibration-letter16" / "baseline_probabilities.npy")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--prefix", default="letter16_block")
    parser.add_argument("--host-preprocessing", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.memory_limit_gib < 1:
        parser.error("output must be new and memory limit must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (*INPUTS, "target_y")}
    count = 128
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    first_onnx = args.directory / f"{args.prefix}_1_prepared.onnx"
    session = ort.InferenceSession(str(first_onnx), sess_options=options, providers=["CPUExecutionProvider"])
    shapes = {value.name: tuple(value.shape) for value in session.get_inputs()}
    if set(shapes) != set(INPUTS):
        raise ValueError("Unexpected ONNX input names")
    for name, shape in shapes.items():
        value = data[name]
        if (value.shape != (count, *shape) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid evaluation input {name}")
    targets = data["target_y"]
    baseline = np.load(args.baseline, allow_pickle=False)
    queries = shapes["target_x"][1]
    if (baseline.ndim != 3 or baseline.shape[:2] != (count, queries)
            or targets.shape != (count, queries)
            or not np.isfinite(targets).all() or not np.isfinite(baseline).all()
            or np.any(targets < 0) or np.any(targets >= baseline.shape[-1])
            or not np.equal(targets, np.rint(targets)).all()):
        raise ValueError("Invalid held-out targets or ONNX baseline")
    if args.host_preprocessing:
        data["context_x"], data["target_x"] = preprocess_features(data["context_x"], data["target_x"])
    print("Running quantized block 1", flush=True)
    state = run_block(args.directory, args.prefix, 1, INPUTS, STATE, data, count)
    gc.collect()
    print("Running quantized block 2 with block 1 outputs", flush=True)
    result = run_block(args.directory, args.prefix, 2, STATE, OUTPUTS, state, count)
    probabilities = result["probabilities"].reshape(baseline.shape)
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Quantized probabilities outside [0,1]")
    report = {
        "context": "SDK_QUANTIZED chained block 1 and block 2",
        "host_preprocessing": args.host_preprocessing,
        "held_out_tasks": count, "query_points": int(targets.size),
        "onnx_accuracy": float(np.mean(baseline.argmax(-1) == targets)),
        "quantized_accuracy": float(np.mean(probabilities.argmax(-1) == targets)),
        "prediction_agreement": float(np.mean(probabilities.argmax(-1) == baseline.argmax(-1))),
        "probability_mae": float(np.mean(np.abs(probabilities - baseline))),
        "probability_max_abs_error": float(np.max(np.abs(probabilities - baseline))),
        "maximum_probability_sum_error": float(np.max(np.abs(probabilities.sum(-1) - 1))),
        "limitation": "Repeated held-out rows; SDK emulation, not hardware or deployment validation.",
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
