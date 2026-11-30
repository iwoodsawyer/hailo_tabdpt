"""Export and validate a two-block, 16/16-layer TabDPT regressor."""

import argparse
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tabdpt import TabDPTRegressor
from torch import nn
from torch.nn import functional as F

from export_regressor import BatchFirstRegressor, normalize


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "classifier"))
from host_preprocess import preprocess_features

INPUT_NAMES = ("context_x", "context_y", "target_x")
STATE_NAMES = ("rows", "normalized_y", "mean_y", "std_y")
OUTPUT_NAMES = ("predictions", "probabilities", "borders")


class FirstBlock(nn.Module):
    def __init__(self, model, host_preprocessing=False):
        super().__init__()
        self.model = model
        self.host_preprocessing = host_preprocessing

    def forward(self, context_x, context_y, target_x):
        model = self.model
        rows = model.encode_features(context_x, target_x, preprocessed=self.host_preprocessing)
        y, mean_y, std_y = normalize(context_y, model.count, finite=True,
                                     stable=model.stable_normalization)
        for layer, encoder in zip(model.layers[:16], model.model.reg_y_encoders[:16], strict=True):
            rows = rows + layer(rows, model.pad_targets(encoder(y)))
        return rows, y, mean_y, std_y


class SecondBlock(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rows, normalized_y, mean_y, std_y):
        model = self.model
        native = model.model
        for layer, encoder in zip(model.layers[16:], native.reg_y_encoders[16:], strict=True):
            rows = rows + layer(rows, model.pad_targets(encoder(normalized_y)))
        logits = native.head(rows[:, model.count + native.n_thinking_rows:]).float()[..., native.n_out:]
        probabilities = logits.softmax(dim=-1)
        predictions = (probabilities * model.centres).sum(-1, keepdim=True) * std_y + mean_y
        borders = F.linear(std_y, model.edges.reshape(-1, 1)) + mean_y
        return predictions, probabilities, borders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for both ONNX models")
    parser.add_argument("--tasks", type=int, default=8, help="Number of held-out tasks to validate")
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--features", type=int, default=5)
    parser.add_argument("--host-preprocessing", action="store_true",
                        help="Expect features preprocessed on the host instead of inside block 1")
    parser.add_argument("--evaluation", type=Path,
                        default=ROOT / "calibration-airfoil" / "evaluation-standardized.npz")
    parser.add_argument("--reference", type=Path,
                        default=ROOT.parent / "models" / "regressor" / "16_3_5" /
                        "onnx" / "tabdpt_v1_3_regressor_r16_q3_f5.onnx")
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "checkpoint" / "tabdpt1_3.safetensors")
    args = parser.parse_args()
    if args.tasks < 1 or args.references < 2 or args.queries < 1 or args.features < 1:
        parser.error("Invalid task count or input dimensions")
    if args.output_dir.exists():
        parser.error("output directory must not already exist")

    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in INPUT_NAMES}
    count = data["context_x"].shape[0]
    if args.tasks > count:
        parser.error(f"--tasks must not exceed {count}")
    for key, shape in (("context_x", (1, args.references, args.features)),
                       ("context_y", (1, args.references, 1)),
                       ("target_x", (1, args.queries, args.features))):
        value = data[key]
        if (value.shape != (count, *shape) or value.dtype != np.float32
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid {key}: {value.shape}, {value.dtype}")

    torch.set_num_threads(2)
    native = TabDPTRegressor(device="cpu", use_flash=False, compile=False,
                             model_weight_path=str(args.weights)).model.eval()
    if args.features > native.num_features:
        parser.error(f"--features must not exceed {native.num_features}")
    model = BatchFirstRegressor(native, count=args.references, finite=True).eval()
    if len(model.layers) != 32 or len(native.reg_y_encoders) != 32:
        raise ValueError("Expected 32 encoder layers and target encoders")
    first, second = FirstBlock(model, args.host_preprocessing).eval(), SecondBlock(model).eval()
    processed = dict(data)
    if args.host_preprocessing:
        processed["context_x"], processed["target_x"] = preprocess_features(
            data["context_x"], data["target_x"], sigma=native.clip_sigma)
    sample = tuple(torch.from_numpy(processed[key][0].copy()) for key in INPUT_NAMES)
    with torch.inference_mode():
        state = first(*sample)
    if [tuple(value.shape) for value in state] != [
        (1, args.references + args.queries + native.n_thinking_rows, native.ninp),
        (1, args.references, 1), (1, 1, 1), (1, 1, 1),
    ]:
        raise ValueError(f"Unexpected boundary shapes: {[tuple(value.shape) for value in state]}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    paths = (
        args.output_dir / "tabdpt_v1_3_regressor_block_1.onnx",
        args.output_dir / "tabdpt_v1_3_regressor_block_2.onnx",
    )
    with torch.no_grad():
        torch.onnx.export(first, sample, str(paths[0]), dynamo=True, opset_version=18,
                          input_names=list(INPUT_NAMES), output_names=list(STATE_NAMES),
                          external_data=True, verbose=False)
        torch.onnx.export(second, state, str(paths[1]), dynamo=True, opset_version=18,
                          input_names=list(STATE_NAMES), output_names=list(OUTPUT_NAMES),
                          external_data=True, verbose=False)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    for path in paths:
        onnx.checker.check_model(str(path))
    sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for path in (*paths, args.reference)]
    for session, inputs, outputs in zip(
        sessions,
        (INPUT_NAMES, STATE_NAMES, INPUT_NAMES),
        (STATE_NAMES, OUTPUT_NAMES, OUTPUT_NAMES),
        strict=True,
    ):
        if tuple(item.name for item in session.get_inputs()) != inputs:
            raise ValueError(f"Unexpected ONNX inputs: {[item.name for item in session.get_inputs()]}")
        if tuple(item.name for item in session.get_outputs()) != outputs:
            raise ValueError(f"Unexpected ONNX outputs: {[item.name for item in session.get_outputs()]}")

    maxima = {name: 0.0 for name in (*STATE_NAMES, *OUTPUT_NAMES)}
    for index in range(args.tasks):
        values = tuple(torch.from_numpy(processed[key][index].copy()) for key in INPUT_NAMES)
        raw_values = tuple(torch.from_numpy(data[key][index].copy()) for key in INPUT_NAMES)
        with torch.inference_mode():
            torch_state = first(*values)
            torch_results = model(*raw_values)
        input_dict = dict(zip(INPUT_NAMES, (value.numpy() for value in values), strict=True))
        onnx_state = sessions[0].run(list(STATE_NAMES), input_dict)
        for name, actual, expected in zip(STATE_NAMES, onnx_state, torch_state, strict=True):
            if not np.isfinite(actual).all() or not torch.isfinite(expected).all():
                raise ValueError(f"Non-finite {name} boundary on task {index}")
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-4, equal_nan=False)
            maxima[name] = max(maxima[name], float(np.max(np.abs(actual - expected.numpy()))))
        result = sessions[1].run(list(OUTPUT_NAMES), dict(zip(STATE_NAMES, onnx_state, strict=True)))
        reference = sessions[2].run(list(OUTPUT_NAMES),
                                    {key: data[key][index] for key in INPUT_NAMES})
        expected_shapes = [(1, args.queries, 1), (1, args.queries, native.regression_bin_count),
                           (1, 1, native.regression_bin_count + 1)]
        if [value.shape for value in result] != expected_shapes:
            raise ValueError(f"Unexpected output shapes: {[value.shape for value in result]}")
        for name, actual, expected, unsplit in zip(OUTPUT_NAMES, result, torch_results, reference, strict=True):
            if (not np.isfinite(actual).all() or not np.isfinite(unsplit).all()
                    or not torch.isfinite(expected).all()):
                raise ValueError(f"Non-finite {name} output on task {index}")
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-4, equal_nan=False)
            np.testing.assert_allclose(actual, unsplit, rtol=1e-3, atol=1e-4, equal_nan=False)
            maxima[name] = max(maxima[name], float(np.max(np.abs(actual - unsplit))))
        print(f"VALIDATED task={index}", flush=True)

    print("MAX ABS ERROR (state vs PyTorch; outputs vs unsplit ONNX)", maxima, flush=True)
    for path in paths:
        print("EXPORTED", path, flush=True)


if __name__ == "__main__":
    main()
