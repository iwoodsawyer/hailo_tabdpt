"""Evaluate a mapped 64/4/8 split regressor on held-out building-energy tasks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hailo_platform import Device, FormatType, HEF, VDevice

from evaluate_split_hailo import run_block

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "normalized_y", "mean_y", "std_y")
OUTPUTS = ("predictions", "probabilities", "borders")


def runtime_mapping(block, path, names_in, names_out):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != block["hef_sha256"]:
            raise ValueError(f"{path.name}: HEF checksum differs from mapping")
    hef = HEF(str(path))
    result = []
    for key, aliases, infos in (
        ("inputs", names_in, hef.get_input_vstream_infos()),
        ("outputs", names_out, hef.get_output_vstream_infos()),
    ):
        mapping = block[key]
        if set(mapping) != set(aliases) or {item["name"] for item in mapping.values()} != {
                info.name for info in infos}:
            raise ValueError(f"{path.name}: unexpected {key} streams")
        by_name = {info.name: info for info in infos}
        adapted = {}
        for alias, item in mapping.items():
            info = by_name[item["name"]]
            actual_shape = tuple(info.shape)
            onnx_shape = tuple(item["shape"])
            if tuple(n for n in actual_shape if n != 1) != tuple(n for n in onnx_shape if n != 1):
                raise ValueError(f"{path.name}: incompatible {alias} shape {actual_shape} vs {onnx_shape}")
            if key == "inputs" and info.format.type != FormatType.UINT8:
                raise ValueError(f"{path.name}: saturation reporting expects UINT8 input {info.name}")
            adapted[alias] = (info.name, actual_shape)
        result.append(adapted)
    return tuple(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--hef-prefix", default="block",
                        help="HEF filename prefix; block numbers 1 and 2 follow it")
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.tasks <= 128:
        parser.error("output must be new and tasks must be between 1 and 128")
    document = json.loads(args.mapping.read_text(encoding="utf-8"))
    if document.get("model_kind") != "regressor" or document.get("host_preprocessing"):
        raise ValueError("Expected a regressor mapping without host preprocessing")
    suffix = document.get("hef_suffix")
    if not isinstance(suffix, str) or (suffix and (
            Path(suffix).name != suffix or not suffix.startswith("-"))):
        raise ValueError("Invalid HEF filename suffix")
    blocks = document["blocks"]
    if len(blocks) != 2:
        raise ValueError("Expected two mapped blocks")
    paths = [args.directory / f"{args.hef_prefix}{i}{suffix}.hef" for i in (1, 2)]
    mappings = [runtime_mapping(block, path, names_in, names_out)
                for block, path, names_in, names_out in zip(
                    blocks, paths, (INPUTS, STATE), (STATE, OUTPUTS), strict=True)]
    with np.load(args.fixture / "evaluation.npz", allow_pickle=False) as archive:
        data = {key: archive[key][:args.tasks] for key in (*INPUTS, "target_y", "row_ids")}
    with np.load(args.fixture / "split.npz", allow_pickle=False) as archive:
        train, test = archive["calibration_pool"], archive["evaluation_pool"]
        calibration_rows = archive["calibration_row_ids"]
    rows = data["row_ids"]
    if (rows.shape != (args.tasks, 68) or np.intersect1d(train, test).size
            or not np.isin(rows[:, :64], train).all() or not np.isin(rows[:, 64:], test).all()
            or np.intersect1d(calibration_rows, rows[:, 64:]).size
            or any(np.unique(row).size != 68 for row in rows)):
        raise ValueError("Evaluation rows violate the held-out energy fixture contract")
    for key, shape in (("context_x", (1, 64, 8)), ("context_y", (1, 64, 1)),
                       ("target_x", (1, 4, 8))):
        value = data[key]
        if (value.shape != (args.tasks, *shape) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid evaluation input {key}: {value.shape}")
    targets = data["target_y"]
    baseline = np.load(args.fixture / "baseline.npy", allow_pickle=False)[:args.tasks]
    if (targets.shape != (args.tasks, 4) or baseline.shape != targets.shape
            or not np.isfinite(targets).all() or not np.isfinite(baseline).all()):
        raise ValueError("Invalid targets or ONNX baseline")
    if args.device_id not in Device.scan():
        raise ValueError("Requested device was not found")
    with Device(args.device_id) as physical:
        identity = physical.control.identify()
        if str(identity.device_architecture) != "HAILO10H":
            raise ValueError("A Hailo-10H is required")
        firmware = str(identity.firmware_version)
    with VDevice(device_ids=[args.device_id]) as device:
        state, input_saturation, time1 = run_block(
            device, paths[0], *mappings[0], data, args.tasks)
        outputs, boundary_saturation, time2 = run_block(
            device, paths[1], *mappings[1], state, args.tasks)
    predictions = outputs["predictions"].reshape(args.tasks, 4).astype(np.float64)
    probabilities = outputs["probabilities"].reshape(args.tasks, 4, 2048)
    borders = outputs["borders"].reshape(args.tasks, 2049)
    errors = predictions - targets
    onnx_errors = baseline.astype(np.float64) - targets
    difference = predictions - baseline
    total_variation = np.sum((targets - targets.mean()) ** 2)
    if total_variation == 0:
        raise ValueError("Held-out targets have zero variance")
    sum_error = np.abs(probabilities.sum(-1) - 1)
    report = {
        "device": "Hailo-10H", "device_id": args.device_id, "firmware": firmware,
        "dataset": "UCI Energy Efficiency heating load; eight standardized features",
        "held_out_tasks": args.tasks, "query_points": int(targets.size),
        "hardware_mae": float(np.mean(np.abs(errors))),
        "hardware_rmse": float(np.sqrt(np.mean(errors**2))),
        "hardware_r2": float(1 - np.sum(errors**2) / total_variation),
        "onnx_mae": float(np.mean(np.abs(onnx_errors))),
        "onnx_rmse": float(np.sqrt(np.mean(onnx_errors**2))),
        "onnx_r2": float(1 - np.sum(onnx_errors**2) / total_variation),
        "prediction_mae_vs_onnx": float(np.mean(np.abs(difference))),
        "prediction_max_abs_error_vs_onnx": float(np.max(np.abs(difference))),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_sum_mean_abs_error": float(np.mean(sum_error)),
        "probability_sum_max_abs_error": float(np.max(sum_error)),
        "probability_sums_over_0_05_error": int(np.count_nonzero(sum_error > 0.05)),
        "borders_monotonic": bool(np.all(np.diff(borders, axis=-1) >= 0)),
        "block1_input_saturation": input_saturation,
        "block2_input_saturation": boundary_saturation,
        "block1_inference_seconds": time1, "block2_inference_seconds": time2,
        "limitation": "Repeated held-out query rows; not deployment validation.",
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
