"""Generate classifier block 2 calibration inputs from quantized block 1."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys

import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_client.exposed_definitions import States


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "regressor"))
from verify_split_har import io_mapping

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration-letter16" / "calibration.npz")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--prefix", default="letter16_block")
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists() or args.output.suffix != ".npz":
        parser.error("output must be a new .npz with a new provenance report")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    block1 = args.directory / "block1-quantized.har"
    first = ClientRunner(har=str(block1))
    second = ClientRunner(har=str(args.directory / f"{args.prefix}_2_prepared.har"))
    if first.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Expected quantized block 1, got {first.state}")
    map1 = io_mapping(first, args.directory / f"{args.prefix}_1_prepared.onnx", INPUTS, STATE)
    map2 = io_mapping(second, args.directory / f"{args.prefix}_2_prepared.onnx", STATE, OUTPUTS)
    with np.load(args.calibration, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    if set(data) != {name for name, _ in map1[0].values()}:
        raise ValueError("Calibration inputs do not match block 1")
    for alias, (name, shape) in map1[0].items():
        value = data[name]
        if (value.shape != (1024, *shape[1:]) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid calibration input {alias}: {value.shape}")
    print("Running quantized classifier block 1 on 1024 calibration tasks", flush=True)
    with first.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        raw = first.infer(context, data, batch_size=1)
    if len(raw) != len(map1[1]):
        raise ValueError("Unexpected block 1 output count")
    outputs = dict(zip(map1[1], raw, strict=True))
    calibration, ranges = {}, {}
    for alias, (name, shape) in map2[0].items():
        value = np.asarray(outputs[alias], dtype=np.float32)
        expected = (1024, *shape[1:])
        if value.size != np.prod(expected) or not np.isfinite(value).all():
            raise ValueError(f"Invalid boundary output {alias}: {value.shape}")
        value = np.ascontiguousarray(value.reshape(expected))
        if np.max(np.abs(value)) > 10000:
            raise ValueError(f"Boundary output {alias} exceeds supported range")
        calibration[name] = value
        ranges[alias] = {"shape": list(value.shape), "min": float(value.min()), "max": float(value.max())}
    hashes = {}
    for label, path in (("block1", block1), ("calibration", args.calibration)):
        with path.open("rb") as file:
            hashes[label + "_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    report = {"source": "SDK_QUANTIZED block 1 outputs on training calibration tasks",
              "tasks": 1024, **hashes, "boundary": ranges,
              "limitation": "Calibration data only; not held-out or hardware results."}
    with args.output.open("xb") as file:
        np.savez(file, **calibration)
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
