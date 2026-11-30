import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


KEYS = {
    "context_x": "attention_probe/input_layer1",
    "context_y": "attention_probe/input_layer2",
    "target_x": "attention_probe/input_layer3",
}
PIXELS = [19, 20, 27, 28, 36]
SEED = 20261113


def sample_tasks(features, labels, pool, count, rng):
    rows = []
    for _ in range(count):
        for _ in range(100):
            ids = rng.choice(pool, 19, replace=False)
            if np.unique(labels[ids[:16]]).size == 2:
                break
        else:
            raise ValueError("Could not sample a context containing both classes")
        rows.append(ids)
    rows = np.stack(rows)
    return {
        "context_x": features[rows[:, :16], :][:, None].astype(np.float32),
        "context_y": labels[rows[:, :16]][:, None, :, None].astype(np.float32),
        "target_x": features[rows[:, 16:], :][:, None].astype(np.float32),
        "target_y": labels[rows[:, 16:]].astype(np.int64),
        "row_ids": rows,
    }


def validate(tasks, count):
    for name, shape in (("context_x", (count, 1, 16, 5)),
                        ("context_y", (count, 1, 16, 1)),
                        ("target_x", (count, 1, 3, 5))):
        value = tasks[name]
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(f"Invalid tensor {name}: {value.shape}, {value.dtype}")
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 10000:
            raise ValueError(f"Out-of-contract values in {name}")
    labels = tasks["context_y"]
    if not np.isin(labels, [0, 1]).all() or not all(
        np.unique(task).size == 2 for task in labels
    ):
        raise ValueError("Each context must contain both binary labels")
    if not np.isin(tasks["target_y"], [0, 1]).all():
        raise ValueError("Invalid query labels")
    if any(len(np.unique(ids)) != 19 for ids in tasks["row_ids"]):
        raise ValueError("Context/query rows overlap within a task")


def main():
    parser = argparse.ArgumentParser(description="Build binary TabDPT digits calibration tasks.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory to preserve previous calibration")

    dataset = load_digits()
    selected = dataset.target < 2
    features = dataset.data[selected][:, PIXELS].astype(np.float32)
    labels = dataset.target[selected].astype(np.int64)
    if features.shape != (360, 5) or not np.isfinite(features).all():
        raise ValueError("Unexpected digits dataset shape or values")
    calibration_pool, evaluation_pool = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=SEED, stratify=labels,
    )
    rng = np.random.default_rng(SEED)
    calibration = sample_tasks(features, labels, calibration_pool, 1024, rng)
    evaluation = sample_tasks(features, labels, evaluation_pool, 128, rng)
    validate(calibration, 1024)
    validate(evaluation, 128)
    if np.intersect1d(calibration["row_ids"], evaluation["row_ids"]).size:
        raise ValueError("Calibration/evaluation source-row leakage")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.onnx), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    outputs = {output.name: output.shape for output in session.get_outputs()}
    if outputs != {"logits": [1, 3, 2], "probabilities": [1, 3, 2]}:
        raise ValueError(f"Expected a binary classifier graph, got {outputs}")
    probabilities = []
    for index in range(128):
        supplied = {name: evaluation[name][index] for name in KEYS}
        logits, probs = session.run(["logits", "probabilities"], supplied)
        if not np.isfinite(logits).all() or not np.isfinite(probs).all():
            raise ValueError(f"Non-finite ONNX output on evaluation task {index}")
        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError(f"Invalid probabilities on evaluation task {index}")
        np.testing.assert_allclose(probs.sum(-1), 1, rtol=1e-4, atol=1e-4)
        probabilities.append(probs[0])
    probabilities = np.stack(probabilities)

    args.output.mkdir(parents=True)
    np.savez(args.output / "calibration.npz",
             **{KEYS[name]: calibration[name] for name in KEYS})
    np.savez(args.output / "evaluation.npz", **evaluation)
    np.savez(args.output / "split.npz", calibration_pool=calibration_pool,
             evaluation_pool=evaluation_pool, calibration_row_ids=calibration["row_ids"])
    np.save(args.output / "baseline_probabilities.npy", probabilities)
    with np.load(args.output / "calibration.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(KEYS.values()):
            raise ValueError("Saved calibration has unexpected input keys")
        for name, key in KEYS.items():
            np.testing.assert_array_equal(saved[key], calibration[name])
    fingerprint = hashlib.sha256(
        dataset.data.astype("<f8").tobytes() + dataset.target.astype("<i8").tobytes()
    ).hexdigest()
    external_data = args.onnx.with_name(args.onnx.name + ".data")
    with external_data.open("rb") as weights:
        weights_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    predicted = probabilities.argmax(axis=-1)
    report = {
        "purpose": "Experimental public benchmark; not deployment-representative",
        "dataset": "scikit-learn load_digits, classes 0 and 1",
        "source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
        "tabdpt_example": "https://github.com/layer6ai-labs/TabDPT-inference/blob/main/examples/cls_example.py",
        "sklearn_version": version("scikit-learn"),
        "source_canonical_sha256": fingerprint,
        "source_hash_encoding": "all float64 little-endian features in C order, then int64 little-endian labels",
        "pixel_indices": PIXELS,
        "preprocessing": "Five fixed row-major pixel columns; raw intensity values; labels unchanged",
        "seed": SEED,
        "source_rows": len(labels),
        "calibration_pool_rows": len(calibration_pool),
        "evaluation_pool_rows": len(evaluation_pool),
        "calibration_tasks": 1024,
        "evaluation_tasks": 128,
        "sampling": "Stratified 80/20 source-row split; 19 distinct rows per task, "
                    "16 context and 3 queries; both classes in context. Rows recur within pools.",
        "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "onnx_external_data_sha256": weights_hash,
        "onnx_evaluation_accuracy": float(np.mean(predicted == evaluation["target_y"])),
        "limitations": "Binary subset and five selected pixels, not the upstream full digits example. "
                       "Repeated query rows, no unseen-dataset or deployment accuracy claim. "
                       "Model-internal normalization only; sklearn estimator preprocessing is not included.",
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("CALIBRATION VALIDATED", args.output, flush=True)


if __name__ == "__main__":
    main()
