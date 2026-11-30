"""Export and validate a two-block finite-input TabDPT classifier."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tabdpt import TabDPTClassifier
from torch import nn
from torch.nn import functional as F

from export_classifier import BatchFirstClassifier, REGRESSOR_DIR
from host_preprocess import preprocess_features


ROOT = Path(__file__).resolve().parent
INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


class FirstBlock(nn.Module):
    def __init__(self, model, host_preprocessing=False):
        super().__init__()
        self.model = model
        self.host_preprocessing = host_preprocessing

    def forward(self, context_x, context_y, target_x):
        model = self.model
        rows = model.encode_features(context_x, target_x, preprocessed=self.host_preprocessing)
        indicators = torch.cat(
            [F.relu(1 - F.relu(context_y - index) - F.relu(index - context_y))
             for index in range(model.classes)], dim=-1,
        )
        for layer, encoder in zip(model.layers[:16], model.model.cls_y_encoders[:16], strict=True):
            targets = F.linear(indicators, encoder.weight[:model.classes].transpose(0, 1))
            rows = rows + layer(rows, model.pad_targets(targets))
        return rows, indicators


class SecondBlock(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rows, indicators):
        model = self.model
        native = model.model
        for layer, encoder in zip(model.layers[16:], native.cls_y_encoders[16:], strict=True):
            targets = F.linear(indicators, encoder.weight[:model.classes].transpose(0, 1))
            rows = rows + layer(rows, model.pad_targets(targets))
        logits = native.head(rows[:, model.count + native.n_thinking_rows:]).float()[..., :model.classes]
        return logits, logits.softmax(dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for both ONNX blocks")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "calibration-letter16" / "evaluation.npz")
    parser.add_argument("--reference", type=Path, default=ROOT.parent / "models" / "classifier" /
                        "16_3_5" / "onnx" / "tabdpt_v1_3_classifier_c16_r16_q3_f5.onnx")
    parser.add_argument("--weights", type=Path, default=REGRESSOR_DIR / "checkpoint" / "tabdpt1_3.safetensors")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--features", type=int, default=5)
    parser.add_argument("--prefix", default="letter16_block")
    parser.add_argument("--host-preprocessing", action="store_true",
                        help="Expect features preprocessed on the host instead of inside block 1")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory must be new")
    if (args.tasks < 1 or not 2 <= args.classes <= 16 or args.references < 2
            or args.queries < 1 or args.features < 1):
        parser.error("Invalid task count, class count, or input dimensions")
    if not args.prefix or Path(args.prefix).name != args.prefix:
        parser.error("--prefix must be a filename prefix without directory components")
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in INPUTS}
    for key, shape in (("context_x", (1, args.references, args.features)),
                       ("context_y", (1, args.references, 1)),
                       ("target_x", (1, args.queries, args.features))):
        value = data[key]
        if (value.ndim != len(shape) + 1 or value.shape[1:] != shape
                or value.dtype != np.float32 or not np.isfinite(value).all()
                or np.max(np.abs(value)) > 10000 or len(value) < args.tasks):
            raise ValueError(f"Invalid {key}: {value.shape}, {value.dtype}")
    labels = data["context_y"]
    if (not np.equal(labels, np.rint(labels)).all() or labels.min() < 0
            or labels.max() >= args.classes):
        raise ValueError("Context labels must be integer-valued IDs within the class count")

    torch.set_num_threads(2)
    native = TabDPTClassifier(device="cpu", use_flash=False, compile=False,
                              model_weight_path=str(args.weights)).model.eval()
    if args.features > native.num_features:
        parser.error(f"--features must not exceed {native.num_features}")
    model = BatchFirstClassifier(native, args.classes, count=args.references).eval()
    if len(model.layers) != 32 or len(native.cls_y_encoders) != 32:
        raise ValueError("Expected 32 transformer and target-encoder layers")
    first, second = FirstBlock(model, args.host_preprocessing).eval(), SecondBlock(model).eval()
    processed = dict(data)
    if args.host_preprocessing:
        processed["context_x"], processed["target_x"] = preprocess_features(
            data["context_x"], data["target_x"], sigma=native.clip_sigma)
    sample = tuple(torch.from_numpy(processed[key][0].copy()) for key in INPUTS)
    with torch.inference_mode():
        state = first(*sample)
    if [tuple(value.shape) for value in state] != [
        (1, args.references + args.queries + native.n_thinking_rows, native.ninp),
        (1, args.references, args.classes),
    ]:
        raise ValueError(f"Unexpected boundary shapes: {[tuple(value.shape) for value in state]}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    paths = [args.output_dir / f"{args.prefix}_{index}.onnx" for index in (1, 2)]
    with torch.no_grad():
        torch.onnx.export(first, sample, str(paths[0]), dynamo=True, opset_version=18,
                          input_names=list(INPUTS), output_names=list(STATE),
                          external_data=True, verbose=False)
        torch.onnx.export(second, state, str(paths[1]), dynamo=True, opset_version=18,
                          input_names=list(STATE), output_names=list(OUTPUTS),
                          external_data=True, verbose=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    for path in paths:
        onnx.checker.check_model(str(path))
    sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for path in (*paths, args.reference)]
    for session, names_in, names_out in zip(
        sessions, (INPUTS, STATE, INPUTS), (STATE, OUTPUTS, OUTPUTS), strict=True,
    ):
        if tuple(item.name for item in session.get_inputs()) != names_in:
            raise ValueError("Unexpected ONNX input names")
        if tuple(item.name for item in session.get_outputs()) != names_out:
            raise ValueError("Unexpected ONNX output names")
    maxima = {name: 0.0 for name in (*STATE, *OUTPUTS)}
    for index in range(args.tasks):
        inputs = {key: processed[key][index] for key in INPUTS}
        raw_inputs = {key: data[key][index] for key in INPUTS}
        values = tuple(torch.from_numpy(inputs[key].copy()) for key in INPUTS)
        raw_values = tuple(torch.from_numpy(raw_inputs[key].copy()) for key in INPUTS)
        with torch.inference_mode():
            native_state = first(*values)
            native_output = model(*raw_values)
        state = sessions[0].run(list(STATE), inputs)
        for name, actual, expected in zip(STATE, state, native_state, strict=True):
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-4)
            maxima[name] = max(maxima[name], float(np.max(np.abs(actual - expected.numpy()))))
        result = sessions[1].run(list(OUTPUTS), dict(zip(STATE, state, strict=True)))
        reference = sessions[2].run(list(OUTPUTS), raw_inputs)
        for name, actual, expected, unsplit in zip(OUTPUTS, result, native_output, reference, strict=True):
            if actual.shape != (1, args.queries, args.classes) or not np.isfinite(actual).all():
                raise ValueError(f"Invalid {name} output: {actual.shape}")
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(actual, unsplit, rtol=1e-3, atol=1e-4)
            maxima[name] = max(maxima[name], float(np.max(np.abs(actual - unsplit))))
        print(f"VALIDATED task={index}", flush=True)
    print("MAX ABS ERROR", maxima, flush=True)


if __name__ == "__main__":
    main()
