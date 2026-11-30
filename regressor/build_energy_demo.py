"""Prepare a held-out UCI building-heating-load demo for the existing model."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
FEATURES = [0, 2, 3, 4, 6]
INPUTS = ("context_x", "context_y", "target_x")
URL = "https://archive.ics.uci.edu/static/public/242/data.csv"


def metrics(predictions, targets):
    error = predictions.astype(np.float64) - targets
    return {"mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "r2": float(1 - np.sum(error**2) / np.sum((targets - targets.mean())**2))}


def make_tasks(x, y, groups, training, queries, count, seed, strategy, mean, std):
    rng = np.random.default_rng(seed)
    candidates = np.unique(groups[training])
    representatives = np.array([rng.choice(training[groups[training] == group]) for group in candidates])
    rows = []
    for _ in range(count):
        query = rng.choice(queries, 3, replace=False)
        if strategy == "random":
            context = rng.choice(representatives, 16, replace=False)
        else:
            distances = np.sum(((x[representatives, None] - x[query]) / std)**2, axis=-1)
            order = np.argsort(distances, axis=0, kind="stable")
            chosen = []
            for rank in range(len(representatives)):
                for q in range(3):
                    candidate = int(order[rank, q])
                    if candidate not in chosen:
                        chosen.append(candidate)
                    if len(chosen) == 16:
                        break
                if len(chosen) == 16:
                    break
            context = representatives[chosen]
        rows.append(np.concatenate((context, query)))
    ids = np.stack(rows)
    return {"context_x": x[ids[:, :16]][:, None].astype(np.float32),
            "context_y": y[ids[:, :16]][:, None, :, None].astype(np.float32),
            "target_x": x[ids[:, 16:]][:, None].astype(np.float32),
            "target_y": y[ids[:, 16:]].astype(np.float32), "row_ids": ids}


def infer(session, values):
    return np.stack([session.run(["predictions"], {key: values[key][i] for key in INPUTS})[0][0, :, 0]
                     for i in range(len(values["target_y"]))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new")
    args.output.mkdir(parents=True)
    source = args.output / "energy-efficiency.csv"
    with urllib.request.urlopen(URL, timeout=60) as response:
        source.write_bytes(response.read())
    raw = np.loadtxt(source, delimiter=",", skiprows=1, dtype=np.float64)
    if raw.shape != (768, 10) or not np.isfinite(raw).all():
        raise ValueError("Unexpected energy dataset")
    x, y = raw[:, FEATURES], raw[:, 8]
    _, groups = np.unique(x, axis=0, return_inverse=True)
    rng = np.random.default_rng(20261127)
    shuffled = rng.permutation(np.unique(groups))
    train_groups, validation_groups, test_groups = np.split(shuffled, [int(.6*len(shuffled)), int(.8*len(shuffled))])
    pools = [np.flatnonzero(np.isin(groups, chosen)) for chosen in
             (train_groups, validation_groups, test_groups)]
    training, validation, test = pools
    mean, std = x[training].mean(0), x[training].std(0)
    if np.any(std <= 0) or len(train_groups) < 16:
        raise ValueError("Insufficient distinct training designs")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(str(ROOT.parent / "models" / "regressor" / "16_3_5" /
                                       "onnx" / "tabdpt_v1_3_regressor_r16_q3_f5.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    scores = {}
    for strategy in ("random", "nearest"):
        values = make_tasks(x, y, groups, training, validation, 32, 101, strategy, mean, std)
        scores[strategy] = metrics(infer(session, values), values["target_y"])
        print("VALIDATION", strategy, scores[strategy], flush=True)
    strategy = min(scores, key=lambda key: scores[key]["rmse"])
    evaluation = make_tasks(x, y, groups, training, test, 128, 102, strategy, mean, std)
    predictions = infer(session, evaluation)
    score = metrics(predictions, evaluation["target_y"])
    constants = json.loads((ROOT / "calibration-airfoil" / "feature_standardization.json").read_text())
    airfoil_mean = np.asarray(constants["mean"], dtype=np.float32)
    airfoil_std = np.asarray(constants["std"], dtype=np.float32)
    target_mean, target_std = float(y[training].mean()), float(y[training].std())
    adapted = {key: value.copy() for key, value in evaluation.items()}
    feature_min = x[training].min(0).astype(np.float32)
    feature_scale = ((x[training].max(0) - feature_min) / 3).astype(np.float32)
    for key in ("context_x", "target_x"):
        adapted[key] = (((evaluation[key] - feature_min) / feature_scale - .5)
                        * airfoil_std + airfoil_mean).astype(np.float32)
    adapted["context_y"] = ((evaluation["context_y"] - target_mean) * (6 / target_std) + 125).astype(np.float32)
    adapted_predictions = (infer(session, adapted) - 125) * (target_std / 6) + target_mean
    np.testing.assert_allclose(adapted_predictions, predictions, rtol=1e-3, atol=.01)
    standardized = {key: value.copy() for key, value in adapted.items()}
    for key in ("context_x", "target_x"):
        standardized[key] = ((adapted[key] - airfoil_mean) / airfoil_std).astype(np.float32)
    for key in INPUTS:
        if not np.isfinite(standardized[key]).all():
            raise ValueError(f"Invalid hardware inputs: {key}")
    np.savez(args.output / "evaluation.npz", **evaluation)
    np.savez(args.output / "hardware-inputs.npz", **standardized)
    np.save(args.output / "baseline_predictions.npy", predictions)
    np.savez(args.output / "split.npz", training_pool=training, validation_pool=validation,
             evaluation_pool=test, feature_groups=groups)
    context_mean = evaluation["context_y"].mean(axis=(1, 2, 3))[:, None]
    report = {
        "dataset": "UCI Energy Efficiency (Ecotect simulations, not measured buildings)",
        "source": "https://doi.org/10.24432/C51307", "source_url": URL, "license": "CC BY 4.0",
        "citation": "Tsanas, A. & Xifara, A. (2012). Energy Efficiency. UCI Machine Learning Repository.",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "features": ["Relative compactness", "Wall area", "Roof area", "Overall height", "Glazing area"],
        "feature_indices": FEATURES, "target": "Heating load (dataset units)",
        "split": "60/20/20 by identical five-feature design groups; no group crosses pools",
        "training_rows": len(training), "validation_rows": len(validation), "test_rows": len(test),
        "validation_scores": scores, "context_strategy": strategy, "held_out_cpu": score,
        "context_mean_baseline": metrics(np.broadcast_to(context_mean, predictions.shape), evaluation["target_y"]),
        "target_mean": target_mean, "target_std": target_std,
        "feature_mean": mean.tolist(), "feature_std": std.tolist(),
        "adapted_onnx_max_difference": float(np.max(np.abs(adapted_predictions-predictions))),
        "limitation": "Only five of eight features; repeated query occurrences; held-out parameter combinations, not unseen building families.",
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
