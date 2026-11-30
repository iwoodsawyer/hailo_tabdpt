"""Generate static MATLAB fixtures from the verified benchmark data."""

from pathlib import Path
import sys

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "classifier"))
from build_64_fixtures import load_dataset
from prepare_digit_detective import prepare_visualization
from prepare_energy_explorer import load_tasks


def load_evaluation(directory):
    with np.load(directory / "evaluation.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in ("context_x", "context_y", "target_x", "target_y", "row_ids")}


def main():
    destination = ROOT / "matlab" / "fixtures"
    files = [destination / f"{name}.mat" for name in ("digits", "energy", "airfoil", "letters")]
    if any(path.exists() for path in files):
        raise FileExistsError("MATLAB fixtures must not already exist")
    destination.mkdir(parents=True, exist_ok=True)

    digits = ROOT / "classifier" / "calibration-digits-binary"
    data = load_evaluation(digits)
    visual = prepare_visualization(digits / "evaluation.npz", digits / "provenance.json",
                                   digits / "split.npz", 128)
    visual["baseline"] = np.load(digits / "baseline_probabilities.npy", allow_pickle=False)
    savemat(files[0], {**data, **visual}, do_compression=True)

    data, provenance = load_tasks(128)
    energy = ROOT / "regressor" / "benchmark-building-energy"
    savemat(files[1], {**data,
                       "baseline": np.load(energy / "baseline_predictions.npy", allow_pickle=False),
                       "feature_min": provenance["hardware_feature_min"],
                       "feature_scale": provenance["hardware_feature_scale"],
                       "target_mean": provenance["target_mean"],
                       "target_std": provenance["target_std"]}, do_compression=True)

    for kind, directory, output, features, references in (
        ("airfoil", ROOT / "regressor" / "benchmark-airfoil-64", files[2], 8, 64),
        ("letter16", ROOT / "classifier" / "benchmark-letter-128", files[3], 16, 128),
    ):
        data = load_evaluation(directory)
        x, y, training, evaluation, _ = load_dataset(kind, features)
        rows = data["row_ids"]
        if (rows.shape != (128, references + 4)
                or not np.isin(rows, evaluation).all()
                or any(np.unique(row).size != references + 4 for row in rows)):
            raise ValueError(f"Invalid {kind} held-out rows")
        np.testing.assert_array_equal(data["context_y"], y[rows[:, :references]][:, None, :, None].astype(np.float32))
        np.testing.assert_array_equal(data["target_y"], y[rows[:, references:]])
        display_context, display_query = x[rows[:, :references]], x[rows[:, references:]]
        expected_context, expected_query = display_context.copy(), display_query.copy()
        if kind == "airfoil":
            mean, std = x[training, :5].mean(axis=0), x[training, :5].std(axis=0)
            for value in (expected_context, expected_query):
                value[..., :5] = (value[..., :5] - mean) / std
        np.testing.assert_array_equal(data["context_x"][:, 0], expected_context)
        np.testing.assert_array_equal(data["target_x"][:, 0], expected_query)
        payload = {**data, "display_context": display_context, "display_query": display_query,
                   "baseline": np.load(directory / "baseline.npy", allow_pickle=False)}
        if kind == "airfoil":
            payload.update(training_target_min=float(y[training].min()),
                           training_target_max=float(y[training].max()))
        savemat(output, payload, do_compression=True)
    print("Created MATLAB fixtures:", *(str(path) for path in files), sep="\n")


if __name__ == "__main__":
    main()
