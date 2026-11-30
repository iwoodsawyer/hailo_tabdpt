"""Evaluate chained quantized split HARs on held-out regression tasks."""

import argparse
import gc
import json
from pathlib import Path
import resource

import numpy as np
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_client.exposed_definitions import States

from verify_split_har import INPUTS, OUTPUTS, STATE, io_mapping, preprocess_features


ROOT = Path(__file__).resolve().parent
def run_block(directory, prefix, block, names_in, names_out, values, count, shapes):
    runner = ClientRunner(har=str(directory / f"block{block}-quantized.har"))
    if runner.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Expected quantized block {block}, got {runner.state}")
    inputs, outputs = io_mapping(
        runner, directory / f"{prefix}_{block}_prepared.onnx",
        names_in, names_out)
    supplied = {}
    for alias, (name, shape) in inputs.items():
        value = values[alias]
        expected = (count, *shape[1:])
        if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid block {block} input {alias}: {value.shape}, {value.dtype}")
        supplied[name] = np.ascontiguousarray(value)
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        result = runner.infer(context, supplied, batch_size=1)
    if len(result) != len(outputs):
        raise ValueError(f"Unexpected block {block} output count")
    mapped = {}
    for name, value in zip(outputs, result, strict=True):
        array = np.asarray(value, dtype=np.float32)
        expected = (count, *shapes[name])
        if array.size != np.prod(expected) or not np.isfinite(array).all():
            raise ValueError(f"Invalid block {block} output {name}: {array.shape}")
        mapped[name] = np.ascontiguousarray(array.reshape(expected))
    return mapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path, help="New evaluation JSON")
    parser.add_argument("--evaluation", type=Path,
                        default=ROOT / "calibration-airfoil" / "evaluation-standardized.npz")
    parser.add_argument("--baseline", type=Path,
                        default=ROOT / "calibration-airfoil" / "baseline_predictions_standardized.npy")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--prefix", default="tabdpt_v1_3_regressor_block")
    parser.add_argument("--target-unit", choices=("dB", "dataset_units"), default="dB")
    parser.add_argument("--host-preprocessing", action="store_true",
                        help="Preprocess features for a host-preprocessed block 1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new file")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (*INPUTS, "target_y")}
    if args.host_preprocessing:
        data["context_x"], data["target_x"] = preprocess_features(
            data["context_x"], data["target_x"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(args.directory / f"{args.prefix}_{index}_prepared.onnx"),
                                     sess_options=options, providers=["CPUExecutionProvider"])
                for index in (1, 2)]
    shapes = {value.name: tuple(value.shape)
              for session in sessions for value in (*session.get_inputs(), *session.get_outputs())}
    if not set((*INPUTS, *STATE, *OUTPUTS)).issubset(shapes):
        raise ValueError("Unexpected ONNX input/output names")
    count = 128
    for name in INPUTS:
        value = data[name]
        if (value.shape != (count, *shapes[name]) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid evaluation input {name}: {value.shape}, {value.dtype}")
    targets = data["target_y"]
    baseline = np.load(args.baseline, allow_pickle=False)
    queries = shapes["target_x"][1]
    if (targets.shape != (count, queries) or baseline.shape != (count, queries)
            or not np.isfinite(targets).all() or not np.isfinite(baseline).all()):
        raise ValueError("Invalid targets or ONNX baseline")

    print("Running quantized block 1", flush=True)
    state = run_block(args.directory, args.prefix, 1, INPUTS, STATE, data, count, shapes)
    gc.collect()
    print("Running quantized block 2 with block 1 outputs", flush=True)
    outputs = run_block(args.directory, args.prefix, 2, STATE, OUTPUTS, state, count, shapes)
    predictions = outputs["predictions"].reshape(count, queries).astype(np.float64)
    probabilities = outputs["probabilities"].reshape(count, queries, shapes["probabilities"][-1])
    borders = outputs["borders"].reshape(count, shapes["borders"][-1])
    target_error = predictions - targets
    baseline_error = baseline.astype(np.float64) - targets
    difference = predictions - baseline
    report = {
        "context": "SDK_QUANTIZED chained block 1 and block 2",
        "held_out_tasks": count,
        "query_points": int(targets.size),
        f"baseline_mae_{args.target_unit}": float(np.mean(np.abs(baseline_error))),
        f"baseline_rmse_{args.target_unit}": float(np.sqrt(np.mean(baseline_error**2))),
        f"quantized_mae_{args.target_unit}": float(np.mean(np.abs(target_error))),
        f"quantized_rmse_{args.target_unit}": float(np.sqrt(np.mean(target_error**2))),
        f"prediction_mae_vs_baseline_{args.target_unit}": float(np.mean(np.abs(difference))),
        f"prediction_max_abs_error_vs_baseline_{args.target_unit}": float(np.max(np.abs(difference))),
        "probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(-1) - 1))),
        "probability_min": float(probabilities.min()),
        "borders_monotonic": bool(np.all(np.diff(borders, axis=-1) >= 0)),
        "limitation": "Repeated held-out benchmark rows; SDK emulation, not hardware or deployment validation.",
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
