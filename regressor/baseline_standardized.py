"""ONNX reference predictions for the standardized evaluation set, plus parity against the raw-input baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("onnx", type=Path)
parser.add_argument("evaluation_standardized", type=Path)
parser.add_argument("raw_baseline", type=Path)
parser.add_argument("output_baseline", type=Path, help="New .npy file with predictions on standardized inputs")
args = parser.parse_args()
if args.output_baseline.exists():
    raise ValueError("Output must be new")

with np.load(args.evaluation_standardized, allow_pickle=False) as archive:
    data = {name: archive[name] for name in archive.files}
raw = np.load(args.raw_baseline, allow_pickle=False)
options = ort.SessionOptions()
options.intra_op_num_threads = 8
session = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
names = ("context_x", "context_y", "target_x")
predictions = np.stack([session.run(["predictions"], {n: data[n][i] for n in names})[0][0, :, 0]
                        for i in range(raw.shape[0])]).astype(np.float32)
np.save(args.output_baseline, predictions)
difference = np.abs(predictions - raw)
targets = data["target_y"]
print(json.dumps({
    "max_abs_diff_vs_raw_baseline_dB": float(difference.max()),
    "mean_abs_diff_vs_raw_baseline_dB": float(difference.mean()),
    "raw_baseline_mae_dB": float(np.abs(raw - targets).mean()),
    "standardized_baseline_mae_dB": float(np.abs(predictions - targets).mean()),
}, indent=2))
