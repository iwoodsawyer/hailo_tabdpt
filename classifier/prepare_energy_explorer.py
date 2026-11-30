"""Prepare verified building-energy predictions for the MATLAB explorer."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import savemat

from select_hailo_device import select_hailo_device

REGRESSOR = Path(__file__).resolve().parent.parent / "regressor"
BENCHMARK = REGRESSOR / "benchmark-building-energy"
INPUTS = ("context_x", "context_y", "target_x")


def load_tasks(count):
    provenance = json.loads((BENCHMARK / "provenance.json").read_text(encoding="utf-8"))
    if hashlib.sha256((BENCHMARK / "energy-efficiency.csv").read_bytes()).hexdigest() != provenance["source_sha256"]:
        raise ValueError("Energy source data does not match the recorded fingerprint")
    raw = np.loadtxt(BENCHMARK / "energy-efficiency.csv", delimiter=",", skiprows=1)
    x, y = raw[:, provenance["feature_indices"]], raw[:, 8]
    with np.load(BENCHMARK / "evaluation.npz", allow_pickle=False) as archive:
        data = {key: archive[key][:count] for key in archive.files}
    rows = data["row_ids"]
    if (rows.shape != (count, 19) or not np.issubdtype(rows.dtype, np.integer)
            or np.any(rows < 0) or np.any(rows >= len(raw))
            or any(np.unique(row).size != 19 for row in rows)):
        raise ValueError("Invalid task source-row IDs")
    with np.load(BENCHMARK / "split.npz", allow_pickle=False) as archive:
        training, validation, test = (archive[key] for key in
                                     ("training_pool", "validation_pool", "evaluation_pool"))
        _, groups = np.unique(x, axis=0, return_inverse=True)
        np.testing.assert_array_equal(groups, archive["feature_groups"])
        for a, b in ((training, validation), (training, test), (validation, test)):
            if np.intersect1d(groups[a], groups[b]).size:
                raise ValueError("Building-design groups cross the dataset splits")
        if not np.isin(rows[:, :16], training).all() or not np.isin(rows[:, 16:], test).all():
            raise ValueError("Contexts must be training rows and queries must be held-out designs")
        np.testing.assert_allclose(x[training].mean(0), provenance["feature_mean"], atol=1e-12)
        np.testing.assert_allclose(x[training].std(0), provenance["feature_std"], atol=1e-12)
        np.testing.assert_allclose(y[training].mean(), provenance["target_mean"], atol=1e-12)
        np.testing.assert_allclose(y[training].std(), provenance["target_std"], atol=1e-12)
        provenance["hardware_feature_min"] = x[training].min(0).tolist()
        provenance["hardware_feature_scale"] = ((x[training].max(0) - x[training].min(0)) / 3).tolist()
    np.testing.assert_array_equal(data["context_x"], x[rows[:, :16]][:, None].astype(np.float32))
    np.testing.assert_array_equal(data["target_x"], x[rows[:, 16:]][:, None].astype(np.float32))
    np.testing.assert_array_equal(data["context_y"], y[rows[:, :16]][:, None, :, None].astype(np.float32))
    np.testing.assert_array_equal(data["target_y"], y[rows[:, 16:]].astype(np.float32))
    return data, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--backend", choices=("auto", "hailo", "cpu"), default="auto")
    parser.add_argument("--device-id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not 1 <= args.tasks <= 128:
        parser.error("--tasks must be in [1,128]")
    if args.output.exists() or (args.report is not None and
                               (args.report.exists() or args.report.resolve() == args.output.resolve())):
        parser.error("output and optional report must be new distinct files")
    if args.backend == "cpu" and args.device_id is not None:
        parser.error("--device-id cannot be used with CPU")
    data, provenance = load_tasks(args.tasks)
    sys.path.insert(0, str(REGRESSOR))
    from build_energy_demo import metrics

    baseline = np.load(BENCHMARK / "baseline_predictions.npy", allow_pickle=False)[:args.tasks]
    device_id, reason = None, "CPU backend explicitly requested"
    if args.backend != "cpu":
        device_id, reason = select_hailo_device(args.device_id)
        if device_id is None and args.backend == "hailo":
            raise RuntimeError(f"Hailo backend requested but unavailable: {reason}")
    extra = {}
    if device_id is None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        session = ort.InferenceSession(str(REGRESSOR.parent / "models" / "regressor" / "16_3_5" /
                                           "onnx" / "tabdpt_v1_3_regressor_r16_q3_f5.onnx"),
                                      sess_options=options, providers=["CPUExecutionProvider"])
        predictions = np.stack([session.run(["predictions"],
                                {key: data[key][i] for key in INPUTS})[0][0, :, 0]
                                for i in range(args.tasks)])
        np.testing.assert_allclose(predictions, baseline, rtol=1e-4, atol=1e-3)
    else:
        from hailo_platform import VDevice
        from evaluate_split_hailo import (BLOCKS, BLOCK1_INPUTS, BLOCK1_OUTPUTS,
                                         BLOCK2_INPUTS, BLOCK2_OUTPUTS, run_block)

        constants = json.loads((REGRESSOR / "calibration-airfoil" / "feature_standardization.json").read_text())
        feature_min = np.asarray(provenance["hardware_feature_min"], dtype=np.float32)
        feature_scale = np.asarray(provenance["hardware_feature_scale"], dtype=np.float32)
        airfoil_mean = np.asarray(constants["mean"], dtype=np.float32)
        airfoil_std = np.asarray(constants["std"], dtype=np.float32)
        # Reversible training-only affine mapping to the existing HEFs' calibrated domain.
        values = {key: data[key].copy() for key in INPUTS}
        for key in ("context_x", "target_x"):
            adapted = ((data[key] - feature_min) / feature_scale - .5) * airfoil_std + airfoil_mean
            values[key] = ((adapted - airfoil_mean) / airfoil_std).astype(np.float32)
        values["context_y"] = ((data["context_y"] - provenance["target_mean"]) *
                              (6 / provenance["target_std"]) + 125).astype(np.float32)
        with VDevice(device_ids=[device_id]) as device:
            state, saturation1, seconds1 = run_block(
                device, BLOCKS / "tabdpt_v1_3_regressor_r16_q3_f5_block_1.hef", BLOCK1_INPUTS, BLOCK1_OUTPUTS, values, args.tasks)
            outputs, saturation2, seconds2 = run_block(
                device, BLOCKS / "tabdpt_v1_3_regressor_r16_q3_f5_block_2.hef", BLOCK2_INPUTS, BLOCK2_OUTPUTS, state, args.tasks)
        predictions = ((outputs["predictions"].reshape(args.tasks, 3) - 125) *
                       (provenance["target_std"] / 6) + provenance["target_mean"]).astype(np.float32)
        extra = {"block1_input_saturation": saturation1, "block2_input_saturation": saturation2,
                 "hardware_inference_seconds": seconds1 + seconds2,
                 "hardware_feature_min": feature_min.tolist(),
                 "hardware_feature_scale": feature_scale.tolist()}
    if predictions.shape != (args.tasks, 3) or not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction shape or values")
    score = metrics(predictions, data["target_y"])
    report = {"tasks": args.tasks, "queries": args.tasks * 3,
              "backend": "hailo" if device_id else "cpu", "device_id": device_id or "",
              "backend_reason": "Hailo-10H detected" if device_id else reason,
              **score, "cpu_baseline": metrics(baseline, data["target_y"]), **extra,
              "limitation": provenance["limitation"],
              "dataset": provenance["dataset"]}
    payload = {"context_features": data["context_x"][:, 0],
               "context_targets": data["context_y"][:, 0, :, 0],
               "query_features": data["target_x"][:, 0],
               "query_targets": data["target_y"], "row_ids": data["row_ids"],
               "predictions": predictions, "baseline_predictions": baseline,
               "report_json": json.dumps(report, allow_nan=False)}
    with args.output.open("xb") as file:
        savemat(file, payload, do_compression=True)
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
