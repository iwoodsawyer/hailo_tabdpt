"""Build disjoint fixed-shape benchmark tasks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.datasets import load_digits


ROOT = Path(__file__).resolve().parent
REGRESSOR = ROOT.parent / "regressor"
KEYS = {
    "context_x": "attention_probe/input_layer1",
    "context_y": "attention_probe/input_layer2",
    "target_x": "attention_probe/input_layer3",
}


def load_dataset(kind, feature_count=8):
    if kind == "binary":
        dataset = load_digits()
        selected = dataset.target < 2
        x = dataset.data[selected][:, [19, 20, 27, 28, 36, 21, 29, 35]]
        y = dataset.target[selected]
        split = ROOT / "calibration-digits-binary" / "split.npz"
        features = "Eight fixed digit-pixel columns: 19, 20, 27, 28, 36, 21, 29, 35"
    elif kind == "letter16":
        raw = np.genfromtxt(ROOT / "letter-recognition-uci.data", delimiter=",", dtype=str)
        mask = np.isin(raw[:, 0], list("ABCDEFGHIJKLMNOP"))
        y = np.array([ord(label) - ord("A") for label in raw[mask, 0]])
        x = raw[mask, 1:].astype(np.float32)
        if feature_count == 8:
            x = x[:, 5:13]
            features = "Eight UCI letter feature columns with zero-based indices 5 through 12"
        elif feature_count == 16:
            features = "All sixteen UCI letter feature columns"
        else:
            raise ValueError("Letter features must be 8 or 16")
        split = ROOT / "calibration-letter16" / "split.npz"
    elif kind == "airfoil":
        raw = np.loadtxt(REGRESSOR / "calibration-airfoil" / "airfoil_self_noise.dat")
        x = np.pad(raw[:, :5], ((0, 0), (0, 3)))
        y = raw[:, 5]
        split = REGRESSOR / "calibration-airfoil" / "split.npz"
        features = "Five airfoil measurements, followed by three constant zero columns"
    else:
        raw = np.loadtxt(REGRESSOR / "benchmark-building-energy" / "energy-efficiency.csv",
                         delimiter=",", skiprows=1)
        x, y = raw[:, :8], raw[:, 8]
        split = REGRESSOR / "benchmark-building-energy" / "split.npz"
        features = "All eight UCI Energy Efficiency building-design features"
    with np.load(split, allow_pickle=False) as archive:
        train_key = "training_pool" if kind == "energy" else "calibration_pool"
        train, test = archive[train_key].copy(), archive["evaluation_pool"].copy()
    if np.intersect1d(train, test).size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid source data or overlapping train/evaluation pools")
    return x.astype(np.float32), y, train, test, features


def sample(x, y, pool, count, kind, seed, query_pool=None, references=64):
    if references < 1 or (kind == "letter16" and references % 16):
        raise ValueError("Letter references must be a positive multiple of 16")
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(count):
        if kind == "letter16":
            context = np.concatenate([rng.choice(pool[y[pool] == label], references // 16, replace=False)
                                      for label in range(16)])
            rng.shuffle(context)
            remaining = pool[~np.isin(pool, context)]
            query_labels = rng.choice(16, 4, replace=False)
            query = np.array([rng.choice(remaining[y[remaining] == label]) for label in query_labels])
            rows = np.concatenate((context, query))
        elif query_pool is not None:
            rows = np.concatenate((rng.choice(pool, references, replace=False),
                                   rng.choice(query_pool, 4, replace=False)))
        else:
            for attempt in range(100):
                rows = rng.choice(pool, references + 4, replace=False)
                if kind != "binary" or np.unique(y[rows[:references]]).size == 2:
                    break
            else:
                raise ValueError("Could not sample both binary context labels")
        if np.unique(rows).size != references + 4:
            raise ValueError("Duplicate reference/query rows")
        tasks.append(rows)
    rows = np.stack(tasks)
    return {
        "context_x": x[rows[:, :references]][:, None],
        "context_y": y[rows[:, :references]][:, None, :, None].astype(np.float32),
        "target_x": x[rows[:, references:]][:, None],
        "target_y": y[rows[:, references:]],
        "row_ids": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("binary", "letter16", "airfoil", "energy"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--references", type=int, default=64)
    parser.add_argument("--features", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new")
    if args.kind != "letter16" and (args.references != 64 or args.features != 8):
        parser.error("Custom dimensions are supported only for letter16")
    if args.references < 16 or args.references % 16 or args.features not in (8, 16):
        parser.error("References must be a positive multiple of 16 and features must be 8 or 16")
    x, y, train, test, features = load_dataset(args.kind, args.features)
    calibration = sample(x, y, train, 1024, args.kind, 20261127, references=args.references)
    if args.kind == "energy":
        evaluation = sample(x, y, train, 128, args.kind, 20261128, query_pool=test,
                            references=args.references)
    else:
        evaluation = sample(x, y, test, 128, args.kind, 20261128, references=args.references)
    if np.intersect1d(calibration["row_ids"], evaluation["row_ids"][:, args.references:]).size:
        raise ValueError("Calibration/evaluation leakage")
    if args.kind in ("airfoil", "energy"):
        feature_count = 5 if args.kind == "airfoil" else 8
        mean = x[train, :feature_count].mean(axis=0)
        std = x[train, :feature_count].std(axis=0)
        if np.any(std <= 0):
            raise ValueError("Non-positive calibration feature standard deviation")
        for values in (calibration, evaluation):
            for key in ("context_x", "target_x"):
                values[key][..., :feature_count] = (values[key][..., :feature_count] - mean) / std
        normalization = {"mean": mean.tolist(), "std": std.tolist(),
                         "formula": ("Standardize first five features using training pool; pad three zeros"
                                     if args.kind == "airfoil" else
                                     "Standardize all eight features using training pool")}
    else:
        normalization = None
    for values in (calibration, evaluation):
        for key in KEYS:
            if not np.isfinite(values[key]).all() or np.max(np.abs(values[key])) > 10000:
                raise ValueError(f"Invalid finite-input contract: {key}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
    expected = {"context_x": [1, args.references, args.features],
                "context_y": [1, args.references, 1], "target_x": [1, 4, args.features]}
    if {value.name: value.shape for value in session.get_inputs()} != expected:
        raise ValueError("ONNX input names/shapes do not match the requested contract")
    output_name = "predictions" if args.kind in ("airfoil", "energy") else "probabilities"
    baseline = np.stack([session.run([output_name], {k: evaluation[k][i] for k in KEYS})[0][0]
                         for i in range(128)])
    if not np.isfinite(baseline).all():
        raise ValueError("Non-finite ONNX baseline")
    if args.kind in ("airfoil", "energy"):
        baseline = baseline.reshape(128, 4)
        error = baseline - evaluation["target_y"]
        centered_targets = evaluation["target_y"] - evaluation["target_y"].mean()
        if not np.any(centered_targets):
            raise ValueError("Held-out targets have zero variance")
        metrics = {"mae": float(np.mean(np.abs(error))),
                   "rmse": float(np.sqrt(np.mean(error**2))),
                   "r2": float(1 - np.sum(error**2) / np.sum(centered_targets**2))}
    else:
        classes = 2 if args.kind == "binary" else 16
        if baseline.shape != (128, 4, classes):
            raise ValueError(f"Invalid classifier probabilities: {baseline.shape}")
        np.testing.assert_allclose(baseline.sum(-1), 1, rtol=1e-4, atol=1e-4)
        metrics = {"accuracy": float(np.mean(baseline.argmax(-1) == evaluation["target_y"]))}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "calibration.npz", **{KEYS[key]: calibration[key] for key in KEYS})
    np.savez(args.output / "evaluation.npz", **evaluation)
    np.save(args.output / "baseline.npy", baseline)
    np.savez(args.output / "split.npz", calibration_pool=train, evaluation_pool=test,
             calibration_row_ids=calibration["row_ids"])
    with args.onnx.open("rb") as file:
        model_hash = hashlib.file_digest(file, "sha256").hexdigest()
    weights = args.onnx.with_name(args.onnx.name + ".data")
    with weights.open("rb") as file:
        weights_hash = hashlib.file_digest(file, "sha256").hexdigest()
    report = {"kind": args.kind, "features": features, "normalization": normalization,
              "onnx_sha256": model_hash, "onnx_external_data_sha256": weights_hash,
              "calibration_tasks": 1024, "evaluation_tasks": 128,
              "context_rows": args.references, "queries": 4, "features_per_row": args.features, "cpu": metrics,
              "sampling": (f"{args.references + 4} distinct rows per task; held-out queries and calibration rows are disjoint; "
                           "rows recur across tasks. " +
                           ("Energy references come from the training pool and queries from "
                            "held-out five-feature design groups." if args.kind == "energy" else
                            "Evaluation references and queries come from the held-out pool."
                            + (f" Letter contexts contain {args.references // 16} rows per class."
                               if args.kind == "letter16" else ""))),
              "limitation": "Experimental benchmark; not a deployment accuracy claim."}
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
