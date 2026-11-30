"""Evaluate a split classifier on Hailo-10H using quantized-HAR stream mappings."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from hailo_platform import Device, FormatType, VDevice

from host_preprocess import preprocess_features

ROOT = Path(__file__).resolve().parent
INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


def run_block(device, path, mapping, values, count):
    model = device.create_infer_model(str(path))
    for io, actual in (("inputs", model.input_names), ("outputs", model.output_names)):
        if set(actual) != {item["name"] for item in mapping[io].values()}:
            raise ValueError(f"{path.name}: HEF {io} differ from quantized HAR mappings: {actual}")
        for item in mapping[io].values():
            stream = model.input(item["name"]) if io == "inputs" else model.output(item["name"])
            if tuple(stream.shape) != tuple(item["shape"]):
                raise ValueError(f"{path.name}: incorrect shape for {item['name']}: {stream.shape}")
            stream.set_format_type(FormatType.FLOAT32)
    result = {alias: [] for alias in mapping["outputs"]}
    with model.configure() as configured:
        started = time.perf_counter()
        for index in range(count):
            inputs = {}
            for alias, item in mapping["inputs"].items():
                value = np.ascontiguousarray(values[alias][index].reshape(item["shape"]), dtype=np.float32)
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite {path.name} input {alias}")
                inputs[item["name"]] = value
            outputs = {item["name"]: np.empty(item["shape"], dtype=np.float32)
                       for item in mapping["outputs"].values()}
            bindings = configured.create_bindings(input_buffers=inputs, output_buffers=outputs)
            configured.run([bindings], 30000)
            for alias, item in mapping["outputs"].items():
                value = outputs[item["name"]]
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite {path.name} output {alias}")
                result[alias].append(value)
        elapsed = time.perf_counter() - started
    return {alias: np.stack(values) for alias, values in result.items()}, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "calibration-letter16" / "evaluation.npz")
    parser.add_argument("--baseline", type=Path, default=ROOT / "calibration-letter16" / "baseline_probabilities.npy")
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--hef-prefix", default="block",
                        help="HEF filename prefix; block numbers 1 and 2 follow it")
    parser.add_argument("--host-preprocessing", action="store_true",
                        help="Apply TabDPT feature preprocessing on the host before block 1")
    args = parser.parse_args()
    if args.output.exists() or args.tasks < 1:
        parser.error("output must be new and tasks must be positive")
    mapping_document = json.loads(args.mapping.read_text(encoding="utf-8"))
    preprocessing = mapping_document.get("host_preprocessing", False)
    if not isinstance(preprocessing, bool) or preprocessing != args.host_preprocessing:
        raise ValueError("Host-preprocessing option does not match the HEF mapping")
    mappings = mapping_document["blocks"]
    if len(mappings) != 2:
        raise ValueError("Expected two block mappings")
    for index, (block, names_in, names_out) in enumerate(
        zip(mappings, (INPUTS, STATE), (STATE, OUTPUTS), strict=True), start=1,
    ):
        if set(block["inputs"]) != set(names_in) or set(block["outputs"]) != set(names_out):
            raise ValueError("Unexpected semantic split mapping")
        with (args.directory / f"{args.hef_prefix}{index}.hef").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != block["hef_sha256"]:
                raise ValueError(f"Block {index} HEF checksum differs from its mapping")
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key][:args.tasks] for key in (*INPUTS, "target_y")}
    baseline = np.load(args.baseline, allow_pickle=False)[:args.tasks]
    targets = data["target_y"]
    query_count = mappings[0]["inputs"]["target_x"]["shape"][1]
    class_count = mappings[1]["outputs"]["probabilities"]["shape"][-1]
    if (targets.shape != (args.tasks, query_count)
            or baseline.shape != (args.tasks, query_count, class_count)
            or not np.isfinite(targets).all() or not np.isfinite(baseline).all()
            or not np.equal(targets, np.rint(targets)).all()
            or np.any(targets < 0) or np.any(targets >= class_count)):
        raise ValueError("Invalid held-out targets or ONNX baseline")
    for alias in INPUTS:
        shape = tuple(mappings[0]["inputs"][alias]["shape"])
        if data[alias].shape != (args.tasks, *shape) or data[alias].dtype != np.float32:
            raise ValueError(f"Invalid evaluation input {alias}: {data[alias].shape}")
    labels = data["context_y"]
    if (not np.isfinite(labels).all() or not np.equal(labels, np.rint(labels)).all()
            or np.any(labels < 0) or np.any(labels >= class_count)):
        raise ValueError("Invalid context class labels")
    if args.host_preprocessing:
        data["context_x"], data["target_x"] = preprocess_features(data["context_x"], data["target_x"])
    if args.device_id not in Device.scan():
        raise ValueError("Requested device was not found")
    with Device(args.device_id) as physical:
        identity = physical.control.identify()
        if str(identity.device_architecture) != "HAILO10H":
            raise ValueError("A Hailo-10H is required")
        firmware = str(identity.firmware_version)
    with VDevice(device_ids=[args.device_id]) as device:
        state, time1 = run_block(device, args.directory / f"{args.hef_prefix}1.hef", mappings[0], data, args.tasks)
        result, time2 = run_block(device, args.directory / f"{args.hef_prefix}2.hef", mappings[1], state, args.tasks)
    probs = result["probabilities"].reshape(baseline.shape)
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Hardware probabilities are outside [0,1]")
    report = {
        "device": "Hailo-10H", "device_id": args.device_id, "firmware": firmware,
        "held_out_tasks": args.tasks, "query_points": int(targets.size),
        "onnx_accuracy": float(np.mean(baseline.argmax(-1) == targets)),
        "hardware_accuracy": float(np.mean(probs.argmax(-1) == targets)),
        "prediction_agreement": float(np.mean(probs.argmax(-1) == baseline.argmax(-1))),
        "probability_mae": float(np.mean(np.abs(probs - baseline))),
        "maximum_probability_sum_error": float(np.max(np.abs(probs.sum(-1) - 1))),
        "block1_inference_seconds": time1, "block2_inference_seconds": time2,
        "host_preprocessing": args.host_preprocessing,
        "limitation": "Repeated held-out rows; not deployment validation.",
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
