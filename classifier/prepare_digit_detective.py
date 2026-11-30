"""Run TabDPT on Hailo-10H or CPU ONNX and prepare images for MATLAB.

The display uses full 8x8 digits, but inference receives only the five pixels
recorded by the existing calibration contract. Images are reconstructed from
scikit-learn's bundled data and checked against every displayed task input.
No model conversion or checkpoint download occurs here.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.io import savemat
from sklearn.datasets import load_digits

from select_hailo_device import select_hailo_device

ROOT = Path(__file__).resolve().parent


def prepare_visualization(
    evaluation: Path, provenance: Path, split: Path, tasks: int
) -> dict[str, np.ndarray]:
    """Validate held-out provenance before reconstructing reference/query images."""
    with np.load(evaluation, allow_pickle=False) as archive:
        data = {name: archive[name] for name in
                ("context_x", "context_y", "target_x", "target_y", "row_ids")}
    count = data["target_y"].shape[0]
    if not 1 <= tasks <= count:
        raise ValueError(f"tasks must be between 1 and {count}")
    metadata = json.loads(provenance.read_text(encoding="utf-8"))
    dataset = load_digits()
    fingerprint = hashlib.sha256(
        dataset.data.astype("<f8").tobytes() + dataset.target.astype("<i8").tobytes()
    ).hexdigest()
    if fingerprint != metadata["source_canonical_sha256"]:
        raise ValueError("Installed digits data does not match calibration provenance")
    pixels = np.asarray(metadata["pixel_indices"])
    if (pixels.shape != (5,) or not np.issubdtype(pixels.dtype, np.integer)
            or np.unique(pixels).size != 5 or np.any(pixels < 0) or np.any(pixels >= 64)):
        raise ValueError("Expected five distinct row-major pixel indices in [0,63]")
    selected = dataset.target < 2
    images = dataset.images[selected]
    labels = dataset.target[selected]
    features = dataset.data[selected][:, pixels].astype(np.float32)
    rows = data["row_ids"]
    if (rows.shape != (count, 19) or not np.issubdtype(rows.dtype, np.integer)
            or np.any(rows < 0) or np.any(rows >= len(images))):
        raise ValueError("Invalid source-row indices")
    if any(np.unique(task).size != 19 for task in rows):
        raise ValueError("Each task must contain 19 distinct source rows")
    with np.load(split, allow_pickle=False) as archive:
        calibration_pool = archive["calibration_pool"]
        evaluation_pool = archive["evaluation_pool"]
    if np.intersect1d(calibration_pool, evaluation_pool).size or not np.isin(rows, evaluation_pool).all():
        raise ValueError("Displayed tasks must belong exclusively to the held-out pool")
    # These exact comparisons prevent presenting images unrelated to HEF inputs.
    np.testing.assert_array_equal(data["context_x"], features[rows[:, :16]][:, None])
    np.testing.assert_array_equal(data["target_x"], features[rows[:, 16:]][:, None])
    np.testing.assert_array_equal(data["context_y"], labels[rows[:, :16]][:, None, :, None])
    np.testing.assert_array_equal(data["target_y"], labels[rows[:, 16:]])
    return {
        "context_images": images[rows[:tasks, :16]],
        "query_images": images[rows[:tasks, 16:]],
        "context_labels": labels[rows[:tasks, :16]],
        "query_labels": labels[rows[:tasks, 16:]],
        "row_ids": rows[:tasks],
        "pixel_indices": pixels,
    }


def run_cpu(evaluation: Path, baseline_path: Path, tasks: int) -> tuple[dict, np.ndarray]:
    """Run the binary ONNX graph and check its saved full-precision baseline."""
    import onnxruntime as ort

    with np.load(evaluation, allow_pickle=False) as archive:
        data = {name: archive[name][:tasks] for name in
                ("context_x", "context_y", "target_x", "target_y")}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(ROOT.parent / "models" / "classifier" / "16_3_5" / "onnx" /
            "tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx"),
        sess_options=options, providers=["CPUExecutionProvider"],
    )
    inputs = ("context_x", "context_y", "target_x")
    if ([item.name for item in session.get_inputs()] != list(inputs)
            or [item.name for item in session.get_outputs()] != ["logits", "probabilities"]):
        raise ValueError("Unexpected ONNX model interface")
    started = time.perf_counter()
    results = []
    for index in range(tasks):
        logits, probabilities = session.run(
            ["logits", "probabilities"], {name: data[name][index] for name in inputs}
        )
        if (logits.shape != (1, 3, 2) or probabilities.shape != (1, 3, 2)
                or not np.isfinite(logits).all() or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.allclose(probabilities.sum(axis=-1), 1, atol=1e-4)):
            raise ValueError(f"Invalid ONNX output for task {index}")
        results.append(probabilities[0])
    elapsed = time.perf_counter() - started
    probabilities = np.stack(results)
    baseline = np.load(baseline_path, allow_pickle=False)[:tasks]
    np.testing.assert_allclose(probabilities, baseline, rtol=1e-4, atol=1e-5)
    accuracy = float(np.mean(probabilities.argmax(axis=-1) == data["target_y"]))
    report = {
        "device": "CPU ONNX",
        "dataset": "scikit-learn digits 0/1, five selected pixels",
        "tasks": tasks,
        "query_predictions": int(data["target_y"].size),
        "accuracy": accuracy,
        "onnx_accuracy": accuracy,
        "elapsed_seconds": elapsed,
        "tasks_per_second": tasks / elapsed,
        "limitation": "Fixed binary digits benchmark; query rows recur across tasks. "
                      "Not general TabDPT or deployment accuracy.",
    }
    return report, probabilities


def main() -> None:
    """Write a new MATLAB exchange file only after inference succeeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--device-id")
    parser.add_argument("--backend", choices=("auto", "hailo", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.backend == "cpu" and args.device_id is not None:
        parser.error("--device-id cannot be used with --backend cpu")
    benchmark = ROOT / "calibration-digits-binary"
    evaluation = benchmark / "evaluation.npz"
    payload = prepare_visualization(
        evaluation, benchmark / "provenance.json", benchmark / "split.npz", args.tasks
    )
    baseline_path = benchmark / "baseline_probabilities.npy"
    reason = "CPU backend explicitly requested"
    device_id = None
    if args.backend != "cpu":
        device_id, reason = select_hailo_device(args.device_id)
        if device_id is None and args.backend == "hailo":
            raise RuntimeError(f"Hailo backend requested but unavailable: {reason}")
    if device_id is None:
        print(f"Using CPU ONNX: {reason}", flush=True)
        report, probabilities = run_cpu(evaluation, baseline_path, args.tasks)
        report.update(backend="cpu", backend_reason=reason, device_id="")
    else:
        from demo_digits_hailo10h import run_benchmark

        report, probabilities = run_benchmark(
            ROOT.parent / "models" / "classifier" / "16_3_5" / "hailo10h" /
            "tabdpt_v1_3_classifier_c2_r16_q3_f5.hef",
            evaluation, baseline_path, args.tasks, device_id,
        )
        report.update(backend="hailo", backend_reason="Hailo-10H detected",
                      device_id=device_id, accuracy=report["hardware_accuracy"])
    baseline = np.load(baseline_path, allow_pickle=False)[:args.tasks]
    payload["probabilities"] = probabilities
    payload["baseline_probabilities"] = baseline
    payload["predicted_labels"] = probabilities.argmax(axis=-1)
    payload["baseline_labels"] = baseline.argmax(axis=-1)
    # Exclusive creation preserves existing reports; MATLAB cleans its temp file.
    with args.output.open("xb") as output:
        savemat(output, {
            **payload,
            "device_id": device_id or "",
            "report_json": json.dumps(report, allow_nan=False),
        }, do_compression=True)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
