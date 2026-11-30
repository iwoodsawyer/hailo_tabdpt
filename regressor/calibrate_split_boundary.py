"""Generate block 2 calibration inputs using quantized block 1."""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_client.exposed_definitions import States

from verify_split_har import INPUTS, STATE, io_mapping


ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path, help="New block 2 calibration NPZ")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "calibration-airfoil" / "calibration-standardized.npz")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--prefix", default="tabdpt_v1_3_regressor_block")
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists():
        parser.error("output and provenance report must be new")
    if args.output.suffix != ".npz":
        parser.error("output must have the .npz extension")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    block1 = args.directory / "block1-quantized.har"
    block2 = args.directory / f"{args.prefix}_2_prepared.har"
    runner1 = ClientRunner(har=str(block1))
    if runner1.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Expected quantized block 1, got {runner1.state}")
    runner2 = ClientRunner(har=str(block2))
    map1 = io_mapping(
        runner1, args.directory / f"{args.prefix}_1_prepared.onnx", INPUTS, STATE)
    map2 = io_mapping(runner2, args.directory / f"{args.prefix}_2_prepared.onnx",
                      STATE, ("predictions", "probabilities", "borders"))
    with np.load(args.calibration, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    expected_names = {name for name, _ in map1[0].values()}
    if set(data) != expected_names:
        raise ValueError(f"Calibration inputs do not match block 1: {list(data)}")
    for alias, (name, shape) in map1[0].items():
        value = data[name]
        if (value.shape != (1024, *shape[1:]) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid calibration input {alias}: {value.shape}, {value.dtype}")

    print("Running quantized block 1 on 1024 calibration tasks", flush=True)
    with runner1.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        raw = runner1.infer(context, data, batch_size=1)
    if len(raw) != len(map1[1]):
        raise ValueError("Unexpected block 1 output count")
    outputs = dict(zip(map1[1], raw, strict=True))
    calibration = {}
    ranges = {}
    for alias, (name, shape) in map2[0].items():
        value = np.asarray(outputs[alias], dtype=np.float32)
        expected = (1024, *shape[1:])
        if value.size != np.prod(expected):
            raise ValueError(f"Wrong block 1 output size for {alias}: {value.shape}")
        value = np.ascontiguousarray(value.reshape(expected))
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 10000:
            raise ValueError(f"Invalid block 2 calibration values for {alias}")
        calibration[name] = value
        ranges[alias] = {"shape": list(value.shape), "min": float(value.min()), "max": float(value.max())}

    provenance = {
        "source": "SDK_QUANTIZED block 1 outputs on standardized training calibration tasks",
        "tasks": 1024,
        "block1_sha256": sha256(block1),
        "calibration_sha256": sha256(args.calibration),
        "boundary": ranges,
        "limitation": "Calibration pool only; not held-out evaluation or device outputs.",
    }
    with args.output.open("xb") as output:
        np.savez(output, **calibration)
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(provenance, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
