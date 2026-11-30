"""Evaluate the two compiled regressor blocks on a Hailo-10H."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hailo_platform import Device, FormatType, HEF, VDevice

ROOT = Path(__file__).resolve().parent
BLOCKS = ROOT.parent / "models" / "regressor" / "16_3_5" / "hailo10h"
DATA = ROOT / "calibration-airfoil"

# Mappings verified against each quantized HAR's ONNX aliases and output order.
BLOCK1_INPUTS = {
    "context_x": ("attention_probe/input_layer1", (1, 16, 5)),
    "context_y": ("attention_probe/input_layer2", (1, 16, 1)),
    "target_x": ("attention_probe/input_layer3", (1, 3, 5)),
}
BLOCK1_OUTPUTS = {
    "rows": ("attention_probe/ew_add68", (1, 83, 512)),
    "normalized_y": ("attention_probe/ew_mult1", (1, 16, 1)),
    "mean_y": ("attention_probe/avgpool1", (1,)),
    "std_y": ("attention_probe/mul_and_add2", (1,)),
}
BLOCK2_INPUTS = {
    "rows": ("attention_probe/input_layer1", (1, 83, 512)),
    "normalized_y": ("attention_probe/input_layer2", (1, 16, 1)),
    "mean_y": ("attention_probe/input_layer3", (1, 1, 1)),
    "std_y": ("attention_probe/input_layer4", (1, 1, 1)),
}
BLOCK2_OUTPUTS = {
    "predictions": ("attention_probe/ew_add66", (1, 3, 1)),
    "probabilities": ("attention_probe/ew_mult_softmax17", (1, 3, 2048)),
    "borders": ("attention_probe/ew_add1", (1, 1, 2049)),
}


def run_block(device, path, inputs, outputs, values, tasks):
    model = device.create_infer_model(str(path))
    for mapping, actual, label in ((inputs, model.input_names, "input"),
                                    (outputs, model.output_names, "output")):
        if set(actual) != {name for name, _ in mapping.values()}:
            raise ValueError(f"{path.name}: unexpected {label} streams {actual}")
        for name, shape in mapping.values():
            stream = model.input(name) if label == "input" else model.output(name)
            if tuple(stream.shape) != shape:
                raise ValueError(f"{path.name}: unexpected shape for {name}: {stream.shape}")
            stream.set_format_type(FormatType.FLOAT32)

    quantization = {info.name: info.quant_info for info in HEF(str(path)).get_input_vstream_infos()}
    clipped = {alias: 0 for alias in inputs}
    sizes = {alias: 0 for alias in inputs}
    result = {alias: [] for alias in outputs}
    with model.configure() as configured:
        started = time.perf_counter()
        for index in range(tasks):
            in_buffers = {}
            for alias, (name, shape) in inputs.items():
                value = np.ascontiguousarray(values[alias][index].reshape(shape), dtype=np.float32)
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite {path.name} input {alias} at task {index}")
                q = quantization[name]
                if q.qp_scale <= 0 or not np.isfinite(q.qp_scale) or not np.isfinite(q.qp_zp):
                    raise ValueError(f"Invalid quantization metadata for {name}")
                rounded = np.rint(value / q.qp_scale + q.qp_zp)
                clipped[alias] += int(np.count_nonzero((rounded < 0) | (rounded > 255)))
                sizes[alias] += value.size
                in_buffers[name] = value
            out_buffers = {name: np.empty(shape, dtype=np.float32)
                           for name, shape in outputs.values()}
            bindings = configured.create_bindings(input_buffers=in_buffers, output_buffers=out_buffers)
            configured.run([bindings], 30000)
            for alias, (name, _) in outputs.items():
                value = out_buffers[name]
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite {path.name} output {alias} at task {index}")
                result[alias].append(value)
        elapsed = time.perf_counter() - started
    print(f"{path.name}: {tasks} tasks in {elapsed:.2f} seconds", flush=True)
    return ({key: np.stack(value) for key, value in result.items()},
            {key: {"clipped_values": clipped[key], "total_values": sizes[key]} for key in inputs},
            elapsed)


def evaluate(tasks, device_id):
    if not 1 <= tasks <= 128:
        raise ValueError("tasks must be in [1,128]")
    if device_id not in Device.scan():
        raise ValueError("Requested device was not found by HailoRT")
    with Device(device_id) as physical:
        identity = physical.control.identify()
        if str(identity.device_architecture) != "HAILO10H":
            raise ValueError("A Hailo-10H is required")
        firmware = str(identity.firmware_version)

    with np.load(DATA / "evaluation-standardized.npz", allow_pickle=False) as archive:
        data = {key: archive[key][:tasks] for key in (*BLOCK1_INPUTS, "target_y", "row_ids")}
    with np.load(DATA / "evaluation.npz", allow_pickle=False) as archive:
        raw = {key: archive[key][:tasks] for key in (*BLOCK1_INPUTS, "target_y", "row_ids")}
    with np.load(DATA / "split.npz", allow_pickle=False) as archive:
        if (np.intersect1d(archive["calibration_pool"], archive["evaluation_pool"]).size
                or not np.isin(data["row_ids"], archive["evaluation_pool"]).all()):
            raise ValueError("Evaluation rows do not belong exclusively to the held-out pool")
    if data["row_ids"].shape != (tasks, 19) or any(
            np.unique(row).size != 19 for row in data["row_ids"]):
        raise ValueError("Each task must contain 19 distinct held-out rows")
    for key in ("row_ids", "context_y", "target_y"):
        np.testing.assert_array_equal(data[key], raw[key])
    standardization = json.loads((DATA / "feature_standardization.json").read_text(encoding="utf-8"))
    mean = np.asarray(standardization["mean"], dtype=np.float32)
    std = np.asarray(standardization["std"], dtype=np.float32)
    if mean.shape != (5,) or std.shape != (5,) or not np.isfinite(mean).all() \
            or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid feature-standardization constants")
    for key in ("context_x", "target_x"):
        np.testing.assert_array_equal(data[key], (raw[key] - mean) / std)
    baseline = np.load(DATA / "baseline_predictions_standardized.npy", allow_pickle=False)[:tasks]
    for alias, (_, shape) in BLOCK1_INPUTS.items():
        value = data[alias]
        if value.shape != (tasks, *shape) or value.dtype != np.float32:
            raise ValueError(f"Invalid standardized evaluation input {alias}: {value.shape}, {value.dtype}")
    targets = data["target_y"]
    if (targets.shape != (tasks, 3) or baseline.shape != targets.shape
            or not np.isfinite(targets).all() or not np.isfinite(baseline).all()):
        raise ValueError("Invalid held-out targets or ONNX baseline")

    with VDevice(device_ids=[device_id]) as device:
        state, input_saturation, first_seconds = run_block(
            device, BLOCKS / "tabdpt_v1_3_regressor_r16_q3_f5_block_1.hef",
            BLOCK1_INPUTS, BLOCK1_OUTPUTS, data, tasks)
        outputs, boundary_saturation, second_seconds = run_block(
            device, BLOCKS / "tabdpt_v1_3_regressor_r16_q3_f5_block_2.hef",
            BLOCK2_INPUTS, BLOCK2_OUTPUTS, state, tasks)

    predictions = outputs["predictions"].reshape(tasks, 3).astype(np.float64)
    probabilities = outputs["probabilities"].reshape(tasks, 3, 2048)
    borders = outputs["borders"].reshape(tasks, 2049)
    errors = predictions - targets
    baseline_error = baseline.astype(np.float64) - targets
    difference = predictions - baseline
    report = {
        "device": "Hailo-10H",
        "device_id": device_id,
        "firmware": firmware,
        "held_out_tasks": tasks,
        "query_points": int(targets.size),
        "hardware_mae_dB": float(np.mean(np.abs(errors))),
        "hardware_rmse_dB": float(np.sqrt(np.mean(errors**2))),
        "onnx_mae_dB": float(np.mean(np.abs(baseline_error))),
        "onnx_rmse_dB": float(np.sqrt(np.mean(baseline_error**2))),
        "prediction_mae_vs_onnx_dB": float(np.mean(np.abs(difference))),
        "prediction_max_abs_error_vs_onnx_dB": float(np.max(np.abs(difference))),
        "probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(-1) - 1))),
        "probability_min": float(probabilities.min()),
        "borders_monotonic": bool(np.all(np.diff(borders, axis=-1) >= 0)),
        "block1_input_saturation": input_saturation,
        "block2_input_saturation": boundary_saturation,
        "block1_inference_seconds": first_seconds,
        "block2_inference_seconds": second_seconds,
        "predictions_dB": predictions.tolist(),
        "limitation": "Repeated held-out benchmark rows; not unseen conditions or deployment validation.",
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.tasks <= 128:
        parser.error("--tasks must be in [1,128]")
    if args.output.exists():
        parser.error("--output must be a new file")
    report = evaluate(args.tasks, args.device_id)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "predictions_dB"},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
