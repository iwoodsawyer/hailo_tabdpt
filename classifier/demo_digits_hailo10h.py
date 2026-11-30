"""Classify held-out handwritten zeros and ones on a Hailo-10H."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hailo_platform import FormatType, VDevice


ROOT = Path(__file__).resolve().parent
INPUTS = {
    "context_x": ("attention_probe/input_layer1", (1, 16, 5)),
    "context_y": ("attention_probe/input_layer2", (1, 16, 1)),
    "target_x": ("attention_probe/input_layer3", (1, 3, 5)),
}
PROBABILITIES = "attention_probe/ew_mult_softmax33"
LOGITS = "attention_probe/slice37"


def run_benchmark(
    hef: Path,
    evaluation: Path,
    baseline_path: Path,
    tasks: int = 128,
    device_id: str | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Run real tasks once and return the existing report plus all probabilities.

    A caller may explicitly select a physical device; None preserves the
    original command-line demo's automatic VDevice selection. Device/model
    resources are released before returning, including on inference errors.
    """
    if tasks < 1:
        raise ValueError("tasks must be positive")
    with np.load(evaluation, allow_pickle=False) as archive:
        data = {name: archive[name] for name in (*INPUTS, "target_y")}
    count = data["target_y"].shape[0]
    if tasks > count or data["target_y"].shape != (count, 3):
        raise ValueError(f"Expected up to {count} tasks with three labels each")
    if not np.isin(data["target_y"], [0, 1]).all():
        raise ValueError("Query labels must be binary")
    for key, (_, shape) in INPUTS.items():
        value = data[key]
        if (value.shape != (count, *shape) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid {key} input: {value.shape}, {value.dtype}")
    if not np.isin(data["context_y"], [0, 1]).all():
        raise ValueError("Context labels must be binary")
    baseline = np.load(baseline_path, allow_pickle=False)
    if (baseline.shape != (count, 3, 2) or not np.isfinite(baseline).all()
            or np.any(baseline < 0) or np.any(baseline > 1)
            or not np.allclose(baseline.sum(axis=-1), 1, atol=1e-4)):
        raise ValueError("Invalid ONNX baseline probabilities")

    results = []
    with VDevice(device_ids=None if device_id is None else [device_id]) as device:
        model = device.create_infer_model(str(hef))
        if set(model.input_names) != {name for name, _ in INPUTS.values()}:
            raise ValueError(f"Unexpected HEF inputs: {model.input_names}")
        if set(model.output_names) != {LOGITS, PROBABILITIES}:
            raise ValueError(f"Unexpected HEF outputs: {model.output_names}")
        for stream in model.inputs + model.outputs:
            stream.set_format_type(FormatType.FLOAT32)
        if any(tuple(model.input(name).shape) != shape for name, shape in INPUTS.values()):
            raise ValueError("HEF input shapes do not match the benchmark")
        if any(tuple(model.output(name).shape) != (1, 3, 2) for name in (LOGITS, PROBABILITIES)):
            raise ValueError("HEF output shapes do not match the binary classifier")

        with model.configure() as configured:
            started = time.perf_counter()
            for index in range(tasks):
                inputs = {
                    stream: np.ascontiguousarray(data[key][index])
                    for key, (stream, _) in INPUTS.items()
                }
                outputs = {
                    name: np.empty((1, 3, 2), dtype=np.float32)
                    for name in (LOGITS, PROBABILITIES)
                }
                bindings = configured.create_bindings(input_buffers=inputs, output_buffers=outputs)
                configured.run([bindings], 30000)
                logits, probabilities = outputs[LOGITS][0], outputs[PROBABILITIES][0]
                if (not np.isfinite(logits).all() or not np.isfinite(probabilities).all()
                        or np.any(probabilities < 0) or np.any(probabilities > 1)
                        or not np.allclose(probabilities.sum(axis=-1), 1, atol=0.05)):
                    raise ValueError(f"Invalid device output for task {index}")
                results.append(probabilities.copy())
            elapsed = time.perf_counter() - started

    probabilities = np.stack(results)
    labels = data["target_y"][:tasks]
    reference = baseline[:tasks]
    predicted = probabilities.argmax(axis=-1)
    reference_predicted = reference.argmax(axis=-1)
    report = {
        "device": "Hailo-10H",
        "dataset": "scikit-learn digits 0/1, five selected pixels",
        "tasks": tasks,
        "query_predictions": int(labels.size),
        "hardware_accuracy": float(np.mean(predicted == labels)),
        "onnx_accuracy": float(np.mean(reference_predicted == labels)),
        "agreement_with_onnx": float(np.mean(predicted == reference_predicted)),
        "probability_mae_vs_onnx": float(np.mean(np.abs(probabilities - reference))),
        "elapsed_seconds": elapsed,
        "tasks_per_second": tasks / elapsed,
        "examples": [
            {
                "task": i,
                "true_digits": labels[i].tolist(),
                "predicted_digits": predicted[i].tolist(),
                "probabilities": probabilities[i].tolist(),
            }
            for i in range(min(tasks, 3))
        ],
        "limitation": "Fixed binary digits benchmark; query rows recur across tasks. "
                      "Not general TabDPT or deployment accuracy.",
    }
    return report, probabilities


def main() -> None:
    """Preserve the original JSON-report CLI while sharing its inference loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hef", type=Path, default=ROOT.parent / "models" / "classifier" /
                        "16_3_5" / "hailo10h" / "tabdpt_v1_3_classifier_c2_r16_q3_f5.hef")
    parser.add_argument("--evaluation", type=Path,
                        default=ROOT / "calibration-digits-binary" / "evaluation.npz")
    parser.add_argument("--baseline", type=Path,
                        default=ROOT / "calibration-digits-binary" / "baseline_probabilities.npy")
    parser.add_argument("--tasks", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Write a new JSON report")
    args = parser.parse_args()
    if args.tasks < 1:
        parser.error("--tasks must be positive")
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new file")
    report, _ = run_benchmark(args.hef, args.evaluation, args.baseline, args.tasks)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(text + "\n")


if __name__ == "__main__":
    main()
