"""Run held-out TabDPT letter classification or airfoil regression for MATLAB."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat
from select_hailo_device import select_hailo_device


ROOT = Path(__file__).resolve().parent
REGRESSOR = ROOT.parent / "regressor"
INPUTS = ("context_x", "context_y", "target_x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("letters", "airfoil"))
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "hailo", "cpu"), default="auto")
    parser.add_argument("--device-id")
    args = parser.parse_args()
    if not 1 <= args.tasks <= 128:
        parser.error("--tasks must be in [1,128]")
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.example == "letters" and (args.backend != "auto" or args.device_id is not None):
        parser.error("backend and device selection are only supported for airfoil")
    if args.backend == "cpu" and args.device_id is not None:
        parser.error("--device-id cannot be used with --backend cpu")
    if args.example == "letters":
        benchmark = ROOT / "calibration-letter16"
        model = ROOT.parent / "models" / "classifier" / "16_3_5" / "onnx" / "tabdpt_v1_3_classifier_c16_r16_q3_f5.onnx"
        names = ["logits", "probabilities"]
    else:
        benchmark = REGRESSOR / "calibration-airfoil"
        model = ROOT.parent / "models" / "regressor" / "16_3_5" / "onnx" / "tabdpt_v1_3_regressor_r16_q3_f5.onnx"
        names = ["predictions", "probabilities", "borders"]
    with np.load(benchmark / "evaluation.npz", allow_pickle=False) as archive:
        data = {key: archive[key][:args.tasks] for key in (*INPUTS, "target_y", "row_ids")}
    count = args.tasks
    for key, shape in (("context_x", (count, 1, 16, 5)), ("context_y", (count, 1, 16, 1)),
                       ("target_x", (count, 1, 3, 5))):
        value = data[key]
        if (value.shape != shape or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid {key}: {value.shape}, {value.dtype}")
    if data["target_y"].shape != (count, 3) or not np.isfinite(data["target_y"]).all():
        raise ValueError("Invalid target labels")
    if data["row_ids"].shape != (count, 19) or any(np.unique(row).size != 19 for row in data["row_ids"]):
        raise ValueError("Invalid task row IDs")
    with np.load(benchmark / "split.npz", allow_pickle=False) as archive:
        if (np.intersect1d(archive["calibration_pool"], archive["evaluation_pool"]).size
                or not np.isin(data["row_ids"], archive["evaluation_pool"]).all()):
            raise ValueError("Evaluation rows are not exclusively from the held-out pool")
    device_id = None
    reason = "CPU backend explicitly requested"
    if args.example == "airfoil" and args.backend != "cpu":
        device_id, reason = select_hailo_device(args.device_id)
        if device_id is None and args.backend == "hailo":
            raise RuntimeError(f"Hailo backend requested but unavailable: {reason}")
    results = []
    if device_id is None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        if [v.name for v in session.get_inputs()] != list(INPUTS) or [v.name for v in session.get_outputs()] != names:
            raise ValueError("Unexpected ONNX model interface")
        for index in range(count):
            outputs = session.run(names, {name: data[name][index] for name in INPUTS})
            if not all(np.isfinite(value).all() for value in outputs):
                raise ValueError(f"Non-finite model output for task {index}")
            results.append(outputs)
    payload = {
        "context_features": data["context_x"][:, 0],
        "context_targets": data["context_y"][:, 0, :, 0],
        "query_features": data["target_x"][:, 0],
        "query_targets": data["target_y"],
        "row_ids": data["row_ids"],
    }
    if args.example == "letters":
        labels = data["target_y"]
        context_labels = payload["context_targets"]
        if (not np.isin(labels, np.arange(16)).all()
                or not np.all(np.sort(context_labels, axis=1) == np.arange(16))):
            raise ValueError("Invalid 16-class letter labels")
        probabilities = np.stack([value[1][0] for value in results])
        if probabilities.shape != (count, 3, 16) or np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("Invalid 16-class probabilities")
        np.testing.assert_allclose(probabilities.sum(-1), 1, rtol=1e-4, atol=1e-4)
        baseline = np.load(benchmark / "baseline_probabilities.npy", allow_pickle=False)[:count]
        np.testing.assert_allclose(probabilities, baseline, rtol=1e-4, atol=1e-5)
        predicted = probabilities.argmax(-1)
        payload.update(probabilities=probabilities, predictions=predicted)
        report = {"tasks": count, "queries": count * 3,
                  "accuracy": float(np.mean(predicted == labels))}
    else:
        baseline = np.load(benchmark / "baseline_predictions.npy", allow_pickle=False)[:count]
        if device_id is None:
            predictions = np.stack([value[0][0, :, 0] for value in results])
            np.testing.assert_allclose(predictions, baseline, rtol=1e-4, atol=1e-3)
            backend = "cpu"
        else:
            sys.path.insert(0, str(REGRESSOR))
            from evaluate_split_hailo import evaluate

            hardware = evaluate(count, device_id)
            predictions = np.asarray(hardware["predictions_dB"], dtype=np.float32)
            if predictions.shape != (count, 3) or not np.isfinite(predictions).all():
                raise ValueError("Invalid Hailo prediction shape or values")
            backend = "hailo"
            reason = "Hailo-10H detected"
        payload["predictions"] = predictions
        payload["baseline_predictions"] = baseline
        errors = predictions - data["target_y"]
        report = {"tasks": count, "queries": count * 3,
                  "backend": backend, "backend_reason": reason, "device_id": device_id or "",
                  "mae_dB": float(np.mean(np.abs(errors))),
                  "rmse_dB": float(np.sqrt(np.mean(errors**2)))}
    payload["report_json"] = json.dumps(report, allow_nan=False)
    with args.output.open("xb") as file:
        savemat(file, payload, do_compression=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
