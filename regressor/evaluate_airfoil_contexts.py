"""Measure original TabDPT airfoil accuracy as its reference context grows."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from tabdpt import TabDPTRegressor

ROOT = Path(__file__).resolve().parent


def metrics(targets, predictions):
    if predictions.shape != targets.shape or not np.isfinite(predictions).all():
        raise ValueError("Invalid original-estimator prediction shape or values")
    return {"r2": float(r2_score(targets, predictions)),
            "mae_dB": float(mean_absolute_error(targets, predictions)),
            "rmse_dB": float(np.sqrt(mean_squared_error(targets, predictions)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 768])
    parser.add_argument("--ensembles", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=.9)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.ensembles < 1 or args.threads < 1 or any(size < 2 for size in args.contexts):
        parser.error("Positive ensemble/thread counts and contexts >= 2 are required")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0,1]")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    benchmark = ROOT / "calibration-airfoil"
    source = benchmark / "airfoil_self_noise.dat"
    provenance = json.loads((benchmark / "provenance.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != provenance["source_sha256"]:
        raise ValueError("Airfoil source fingerprint changed")
    raw = np.loadtxt(source, dtype=np.float64)
    with np.load(benchmark / "split.npz", allow_pickle=False) as archive:
        pool, test = archive["calibration_pool"], archive["evaluation_pool"]
    if np.intersect1d(pool, test).size or not np.isfinite(raw[np.concatenate((pool, test))]).all():
        raise ValueError("Invalid source-row split")
    rng = np.random.default_rng(20261127)
    shuffled = rng.permutation(pool)
    cut = int(.8 * len(shuffled))
    train, validation = shuffled[:cut], shuffled[cut:]
    contexts = sorted(set(min(size, len(train)) for size in args.contexts) | {len(train)})
    estimator = TabDPTRegressor(
        device="cpu", use_flash=False, compile=False, verbose=False,
        model_weight_path=str(ROOT / "checkpoint" / "tabdpt1_3.safetensors"),
    )
    estimator.fit(raw[train, :5], raw[train, 5])
    report = {
        "estimator": "Original tabdpt.TabDPTRegressor; CPU, unmodified package",
        "normalizer": estimator.normalizer, "context_reduction": estimator.context_reduction,
        "n_ensembles": args.ensembles, "prediction_seed": 20261127,
        "threshold": args.threshold, "training_rows": len(train),
        "validation_rows": len(validation), "held_out_rows": len(test),
        "validation": [], "selected_context": None,
        "limitation": "Smallest tested context reaching validation threshold, not a universal minimum. "
                      "Random source-row split is not unseen airfoil/test-condition validation.",
    }
    selected = None
    for size in contexts:
        started = time.perf_counter()
        predictions = estimator.predict(raw[validation, :5], context_size=size,
                                        n_ensembles=args.ensembles, batch_size=256, seed=20261127)
        result = {"context_size": size, **metrics(raw[validation, 5], predictions),
                  "elapsed_seconds": time.perf_counter() - started}
        report["validation"].append(result)
        print("VALIDATION", json.dumps(result, allow_nan=False), flush=True)
        # Save progress before another potentially long inference run.
        with args.output.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        if result["r2"] >= args.threshold:
            selected = size
            break
    report["selected_context"] = selected
    if selected is not None:
        estimator.fit(raw[pool, :5], raw[pool, 5])
        started = time.perf_counter()
        predictions = estimator.predict(raw[test, :5], context_size=selected,
                                        n_ensembles=args.ensembles, batch_size=256, seed=20261127)
        report["held_out"] = {**metrics(raw[test, 5], predictions),
                              "context_size": selected, "available_training_rows": len(pool),
                              "elapsed_seconds": time.perf_counter() - started}
        report["held_out_threshold_met"] = report["held_out"]["r2"] >= args.threshold
        print("HELD OUT", json.dumps(report["held_out"], allow_nan=False), flush=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    main()
