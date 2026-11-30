"""Build 16-class UCI letter-recognition calibration and evaluation tasks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
KEYS = {"context_x": "attention_probe/input_layer1",
        "context_y": "attention_probe/input_layer2",
        "target_x": "attention_probe/input_layer3"}
FEATURES = [5, 6, 7, 8, 9]
SEED = 20261127


def sample_tasks(features, labels, pool, count, rng):
    by_class = [pool[labels[pool] == label] for label in range(16)]
    if any(len(rows) < 4 for rows in by_class):
        raise ValueError("Each class needs at least four rows in each pool")
    rows = np.empty((count, 19), dtype=np.int64)
    queries = np.tile(np.arange(16), (count * 3 + 15) // 16)[:count * 3]
    rng.shuffle(queries)
    for index in range(count):
        query_labels = queries[3 * index:3 * index + 3]
        selected = {}
        for label in range(16):
            number = 1 + np.count_nonzero(query_labels == label)
            selected[label] = iter(rng.choice(by_class[label], int(number), replace=False))
        context = np.array([next(selected[label]) for label in range(16)])
        rng.shuffle(context)
        rows[index] = np.concatenate((context, [next(selected[label]) for label in query_labels]))
    return {
        "context_x": features[rows[:, :16]][:, None].astype(np.float32),
        "context_y": labels[rows[:, :16]][:, None, :, None].astype(np.float32),
        "target_x": features[rows[:, 16:]][:, None].astype(np.float32),
        "target_y": labels[rows[:, 16:]].astype(np.int64),
        "row_ids": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "letter-recognition-uci.data")
    parser.add_argument("--onnx", type=Path, default=ROOT.parent / "models" / "classifier" /
                        "16_3_5" / "onnx" / "tabdpt_v1_3_classifier_c16_r16_q3_f5.onnx")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new")
    source = args.dataset.read_bytes()
    raw = np.genfromtxt(args.dataset, delimiter=",", dtype=str)
    if raw.shape != (20000, 17) or set(raw[:, 0]) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError(f"Unexpected UCI dataset shape or labels: {raw.shape}")
    numeric = raw[:, 1:].astype(np.float32)
    if not np.isfinite(numeric).all() or np.any(numeric < 0) or np.any(numeric > 15):
        raise ValueError("Unexpected feature values")
    mask = np.isin(raw[:, 0], list("ABCDEFGHIJKLMNOP"))
    labels = np.array([ord(label) - ord("A") for label in raw[mask, 0]], dtype=np.int64)
    features = numeric[mask][:, FEATURES]
    pool, held_out = train_test_split(np.arange(len(labels)), test_size=0.2,
                                      random_state=SEED, stratify=labels)
    rng = np.random.default_rng(SEED)
    calibration = sample_tasks(features, labels, pool, 1024, rng)
    evaluation = sample_tasks(features, labels, held_out, 128, rng)
    if np.intersect1d(calibration["row_ids"], evaluation["row_ids"]).size:
        raise ValueError("Calibration/evaluation leakage")
    for tasks in (calibration, evaluation):
        if any(np.unique(ids).size != 19 for ids in tasks["row_ids"]):
            raise ValueError("Duplicate rows within task")
        if not np.all(np.sort(tasks["context_y"][:, 0, :, 0], axis=1) == np.arange(16)):
            raise ValueError("Every context must contain one example per class")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.onnx), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    if {v.name: v.shape for v in session.get_outputs()} != {
        "logits": [1, 3, 16], "probabilities": [1, 3, 16]
    }:
        raise ValueError("Expected 16-class classifier")
    probabilities = []
    for index in range(128):
        logits, probs = session.run(["logits", "probabilities"],
                                    {name: evaluation[name][index] for name in KEYS})
        if not np.isfinite(logits).all() or not np.isfinite(probs).all():
            raise ValueError(f"Non-finite ONNX outputs for task {index}")
        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError(f"Invalid probabilities for task {index}")
        np.testing.assert_allclose(probs.sum(-1), 1, rtol=1e-4, atol=1e-4)
        probabilities.append(probs[0])
    probabilities = np.stack(probabilities)

    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "calibration.npz", **{KEYS[name]: calibration[name] for name in KEYS})
    np.savez(args.output / "evaluation.npz", **evaluation)
    np.savez(args.output / "split.npz", calibration_pool=pool, evaluation_pool=held_out,
             calibration_row_ids=calibration["row_ids"])
    np.save(args.output / "baseline_probabilities.npy", probabilities)
    weights = args.onnx.with_name(args.onnx.name + ".data")
    with weights.open("rb") as file:
        weights_hash = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "dataset": "UCI Letter Recognition, Slate (1991), letters A through P",
        "source": "https://doi.org/10.24432/C5ZP40",
        "license": "CC BY 4.0",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "class_mapping": {chr(ord("A") + i): i for i in range(16)},
        "feature_indices_zero_based": FEATURES,
        "features": ["x-bar", "y-bar", "x2bar", "y2bar", "xybar"],
        "seed": SEED,
        "source_rows": len(labels),
        "calibration_pool_rows": len(pool),
        "evaluation_pool_rows": len(held_out),
        "calibration_tasks": 1024,
        "evaluation_tasks": 128,
        "sampling": "Stratified 80/20 source-row split; one context per class, "
                    "three balanced queries, no duplicate rows per task; rows recur within pools.",
        "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "onnx_external_data_sha256": weights_hash,
        "onnx_evaluation_accuracy": float(np.mean(probabilities.argmax(-1) == evaluation["target_y"])),
        "limitation": "Experimental 16-letter, five-feature, one-example-per-class benchmark; "
                      "repeated query rows, not unseen-dataset or deployment accuracy.",
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
