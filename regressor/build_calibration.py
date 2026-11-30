import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import onnxruntime as ort


URL = "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip"
KEYS = {
    "context_x": "attention_probe/input_layer1",
    "context_y": "attention_probe/input_layer2",
    "target_x": "attention_probe/input_layer3",
}


def tasks(data, pool, count, rng):
    ids = np.stack([rng.choice(pool, 19, replace=False) for _ in range(count)])
    return {
        "context_x": data[ids[:, :16], :5][:, None].astype(np.float32),
        "context_y": data[ids[:, :16], 5][:, None, :, None].astype(np.float32),
        "target_x": data[ids[:, 16:], :5][:, None].astype(np.float32),
        "target_y": data[ids[:, 16:], 5].astype(np.float32),
        "row_ids": ids,
    }


def validate(values, count):
    for name, shape in (("context_x", (count, 1, 16, 5)),
                        ("context_y", (count, 1, 16, 1)),
                        ("target_x", (count, 1, 3, 5))):
        value = values[name]
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(f"Invalid tensor {name}: {value.shape}, {value.dtype}")
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 10000:
            raise ValueError(f"Out-of-contract values in {name}")
    if any(len(np.unique(ids)) != 19 for ids in values["row_ids"]):
        raise ValueError("Context/query rows overlap within a task")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new to preserve previous calibration")
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "airfoil_self_noise.dat"
    if not source.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = response.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            source.write_bytes(zipped.read("airfoil_self_noise.dat"))
    raw = np.loadtxt(source, dtype=np.float64)
    if raw.shape != (1503, 6):
        raise ValueError(f"Unexpected source dataset shape: {raw.shape}")
    allowed = np.isfinite(raw).all(axis=1) & (np.abs(raw) <= 10000).all(axis=1)
    eligible = np.flatnonzero(allowed)
    rng = np.random.default_rng(20261113)
    shuffled = rng.permutation(eligible)
    split = int(len(shuffled) * 0.8)
    calibration_pool, evaluation_pool = shuffled[:split], shuffled[split:]
    if min(len(calibration_pool), len(evaluation_pool)) < 19:
        raise ValueError("Insufficient eligible rows for disjoint task pools")
    calibration = tasks(raw, calibration_pool, 1024, rng)
    evaluation = tasks(raw, evaluation_pool, 128, rng)
    validate(calibration, 1024)
    validate(evaluation, 128)
    if np.intersect1d(calibration["row_ids"], evaluation["row_ids"]).size:
        raise ValueError("Calibration/evaluation row leakage")
    np.savez(args.output / "calibration.npz",
             **{KEYS[name]: calibration[name] for name in KEYS})
    np.savez(args.output / "evaluation.npz", **evaluation)
    np.savez(args.output / "split.npz", calibration_pool=calibration_pool,
             evaluation_pool=evaluation_pool, calibration_row_ids=calibration["row_ids"])
    with np.load(args.output / "calibration.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(KEYS.values()):
            raise ValueError("Saved calibration has unexpected input keys")
        for name, key in KEYS.items():
            np.testing.assert_array_equal(saved[key], calibration[name])

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.onnx), sess_options=options,
                                  providers=["CPUExecutionProvider"])
    predictions = []
    for index in range(128):
        inputs = {name: evaluation[name][index].reshape(shape)
                  for name, shape in (("context_x", (1, 16, 5)),
                                      ("context_y", (1, 16, 1)),
                                      ("target_x", (1, 3, 5)))}
        predicted, probabilities, borders = session.run(
            ["predictions", "probabilities", "borders"], inputs)
        if not all(np.isfinite(value).all() for value in (predicted, probabilities, borders)):
            raise ValueError(f"Non-finite baseline output on evaluation task {index}")
        np.testing.assert_allclose(probabilities.sum(-1), 1, rtol=1e-4, atol=1e-4)
        if np.any(probabilities < 0) or np.any(np.diff(borders, axis=-1) < 0):
            raise ValueError(f"Invalid histogram on evaluation task {index}")
        predictions.append(predicted.reshape(3))
    predictions = np.stack(predictions)
    np.save(args.output / "baseline_predictions.npy", predictions)
    residuals = predictions - evaluation["target_y"]
    report = {
        "purpose": "Public-benchmark experimental HEF calibration; not deployment-representative",
        "dataset": "UCI Airfoil Self-Noise",
        "citation": "Brooks, T., Pope, D., & Marcolini, M. (1989). Airfoil Self-Noise. "
                    "UCI Machine Learning Repository. https://doi.org/10.24432/C5VW2C",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": URL,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "features": ["frequency_Hz", "attack_angle_degrees", "chord_length_m",
                     "free_stream_velocity_m_per_s", "displacement_thickness_m"],
        "target": "scaled_sound_pressure_dB",
        "source_rows": len(raw),
        "excluded_rows_outside_contract": int((~allowed).sum()),
        "eligible_rows": len(eligible),
        "calibration_pool_rows": len(calibration_pool),
        "evaluation_pool_rows": len(evaluation_pool),
        "calibration_tasks": 1024,
        "evaluation_tasks": 128,
        "seed": 20261113,
        "preprocessing": "Raw physical units; no external normalization or clipping",
        "sampling": "19 distinct rows per task; 16 context and 3 query. Tasks reuse rows "
                    "within their own pool; calibration and evaluation pools are disjoint.",
        "limitation": "Random row split is not a held-out airfoil/test-condition split; "
                      "metrics are an experimental baseline, not a deployment accuracy claim.",
        "feature_min": raw[eligible, :5].min(axis=0).tolist(),
        "feature_max": raw[eligible, :5].max(axis=0).tolist(),
        "target_range": [float(raw[eligible, 5].min()), float(raw[eligible, 5].max())],
        "calibration_input_shapes": {key: list(calibration[name].shape) for name, key in KEYS.items()},
        "onnx_baseline_mae_dB": float(np.mean(np.abs(residuals))),
        "onnx_baseline_rmse_dB": float(np.sqrt(np.mean(residuals ** 2))),
        "context_mean_baseline_rmse_dB": float(np.sqrt(np.mean(
            (evaluation["context_y"].mean(axis=(1, 2, 3))[:, None]
             - evaluation["target_y"]) ** 2))),
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("CALIBRATION VALIDATED", args.output, flush=True)


if __name__ == "__main__":
    main()
