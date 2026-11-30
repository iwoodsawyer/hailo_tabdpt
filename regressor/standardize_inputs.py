"""Derive fixed per-feature standardization constants and apply them to the calibration and evaluation sets.

The TabDPT and TabICL graphs standardize every feature with context statistics, which is invariant to
a fixed per-feature affine map. DFC quantizes each tensor with one scale, so raw tabular features whose
magnitudes differ by orders of magnitude (airfoil about 4e-4 to 1e4) cannot share an 8-bit tensor. The
standardization constants therefore have to be applied by the host before the HEF input. They come
from the real calibration set only (never the evaluation set).
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("calibration", type=Path)
parser.add_argument("evaluation", type=Path)
parser.add_argument("constants", type=Path, help="New JSON file with the per-feature mean and std")
parser.add_argument("calibration_out", type=Path)
parser.add_argument("evaluation_out", type=Path)
parser.add_argument("--calibration-features", nargs=2, metavar=("CONTEXT_X", "TARGET_X"),
                    default=["attention_probe/input_layer1", "attention_probe/input_layer3"],
                    help="Calibration archive keys holding the context and target features")
args = parser.parse_args()
for path in (args.constants, args.calibration_out, args.evaluation_out):
    if path.exists():
        raise ValueError(f"{path} already exists")

CALIBRATION_KEYS = dict(zip(("context_x", "target_x"), args.calibration_features))
with np.load(args.calibration, allow_pickle=False) as archive:
    calibration = {name: archive[name] for name in archive.files}
features = np.concatenate([calibration[key].reshape(-1, calibration[key].shape[-1])
                           for key in CALIBRATION_KEYS.values()]).astype(np.float64)
mean = features.mean(0)
std = features.std(0)
if not (np.all(np.isfinite(mean)) and np.all(std > 0)):
    raise ValueError("Calibration features must be finite with non-zero spread")
mean32, std32 = mean.astype(np.float32), std.astype(np.float32)


def standardize(values):
    return ((values - mean32) / std32).astype(np.float32)


for key in CALIBRATION_KEYS.values():
    calibration[key] = standardize(calibration[key])
with np.load(args.evaluation, allow_pickle=False) as archive:
    evaluation = {name: archive[name] for name in archive.files}
for key in CALIBRATION_KEYS:
    evaluation[key] = standardize(evaluation[key])

np.savez(args.calibration_out, **calibration)
np.savez(args.evaluation_out, **evaluation)
args.constants.write_text(json.dumps({
    "source": str(args.calibration),
    "rows": int(features.shape[0]),
    "mean": mean32.tolist(),
    "std": std32.tolist(),
    "applies_to": ["context_x", "target_x"],
    "formula": "(x - mean) / std per feature; context_y is not changed",
}, indent=2))
print("raw range ", features.min(0).tolist(), features.max(0).tolist())
print("standardized range", np.concatenate([calibration[k].reshape(-1, 5) for k in CALIBRATION_KEYS.values()]).min(0),
      np.concatenate([calibration[k].reshape(-1, 5) for k in CALIBRATION_KEYS.values()]).max(0))
