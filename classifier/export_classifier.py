import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn import functional as F
from tabdpt import TabDPTClassifier


REGRESSOR_DIR = Path(__file__).resolve().parent.parent / "regressor"
if not REGRESSOR_DIR.is_dir():
    raise FileNotFoundError(f"Shared regressor components are required: {REGRESSOR_DIR}")
sys.path.insert(0, str(REGRESSOR_DIR))
from native_reference import TabDPTExport
from export_regressor import BatchFirstBackbone


class BatchFirstClassifier(BatchFirstBackbone):
    def __init__(self, model, classes, count=16):
        super().__init__(model, count=count, finite=True)
        if not 2 <= classes <= model.n_out:
            raise ValueError(f"Class count must be between 2 and {model.n_out}")
        self.classes = classes

    def forward(self, context_x, context_y, target_x):
        m = self.model
        rows = self.encode_features(context_x, target_x)
        indicators = torch.cat(
            [F.relu(1 - F.relu(context_y - index) - F.relu(index - context_y))
             for index in range(self.classes)],
            dim=-1,
        )
        for layer, y_encoder in zip(self.layers, m.cls_y_encoders, strict=True):
            targets = F.linear(indicators, y_encoder.weight[:self.classes].transpose(0, 1))
            rows = rows + layer(rows, self.pad_targets(targets))
        logits = m.head(rows[:, self.count + m.n_thinking_rows:]).float()[..., :self.classes]
        return logits, logits.softmax(dim=-1)


def validate_inputs(values, classes, count=16, queries=3, features=5):
    shapes = ((1, count, features), (1, count, 1), (1, queries, features))
    for value, shape in zip(values, shapes, strict=True):
        if value.shape != shape or value.dtype != torch.float32:
            raise ValueError(f"Expected float32 {shape}, got {value.shape}, {value.dtype}")
        if not torch.isfinite(value).all() or value.abs().max() > 10000:
            raise ValueError("Classifier inputs must be finite and within [-10000,10000]")
    labels = values[1]
    if not torch.equal(labels, labels.round()) or labels.min() < 0 or labels.max() >= classes:
        raise ValueError(f"Context labels must be integer-valued float32 in [0,{classes - 1}]")


def main():
    parser = argparse.ArgumentParser(description="Export the finite-input TabDPT v1.3 classifier.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--features", type=int, default=5)
    parser.add_argument("--weights", type=Path,
                        default=REGRESSOR_DIR / "checkpoint" / "tabdpt1_3.safetensors")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_name(args.output.name + ".data").exists():
        raise ValueError("Export requires a new ONNX output and external-data path")
    if args.references < 2 or args.queries < 2 or args.features < 2:
        parser.error("--references, --queries, and --features must be at least 2")
    torch.set_num_threads(2)
    torch.manual_seed(61)
    native = TabDPTClassifier(device="cpu", use_flash=False, compile=False,
                              model_weight_path=str(args.weights)).model.eval()
    if not 2 <= args.classes <= native.n_out:
        parser.error(f"--classes must be between 2 and {native.n_out}")
    if args.features > native.num_features:
        parser.error(f"--features must not exceed {native.num_features}")
    reference = TabDPTExport(copy.deepcopy(native), is_cls=True).eval()
    model = BatchFirstClassifier(native, args.classes, count=args.references).eval()
    print("CLASSIFIER", args.classes, "CLASSES", len(model.layers), "LAYERS",
          "PARAMETERS", sum(p.numel() for p in native.parameters()), flush=True)
    cases = []
    for case in range(5):
        context = torch.randn(1, args.references, args.features)
        labels = torch.randint(args.classes, (1, args.references, 1)).float()
        query = torch.randn(1, args.queries, args.features)
        if case == 1:
            context[:, 1] = context[:, 0]
            context[..., 0] = 1
            labels.zero_()
        elif case == 2:
            context[..., 0] = 2 + context[..., 0] * 1e-5
            labels[:, ::2] = 0
            labels[:, 1::2] = args.classes - 1
        elif case == 3:
            context[0, 0, 0] = 10000
            query[0, 1, 1] = -10000
        elif case == 4:
            context.zero_()
            labels.fill_(args.classes - 1)
        values = (context, labels, query)
        validate_inputs(values, args.classes, args.references, args.queries, args.features)
        with torch.no_grad():
            logits = reference(context, labels.squeeze(-1).long(), query)
            logits = logits.transpose(0, 1)[..., :args.classes]
            expected = (logits, logits.softmax(dim=-1))
            actual = model(*values)
        for name, value, wanted in zip(("logits", "probabilities"), actual, expected, strict=True):
            torch.testing.assert_close(value, wanted, rtol=1e-3, atol=1e-4)
            print("CLASSIFIER NATIVE PARITY", case, name,
                  float((value - wanted).abs().max()), flush=True)
        cases.append(values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model, cases[0], str(args.output), dynamo=True, verbose=False, opset_version=18,
            input_names=["context_x", "context_y", "target_x"],
            output_names=["logits", "probabilities"],
        )
    onnx.checker.check_model(str(args.output))
    graph = onnx.load(str(args.output), load_external_data=False).graph
    forbidden = {"Gather", "GatherElements", "GatherND", "OneHot", "IsNaN", "IsInf", "Where"}
    remaining = {node.op_type for node in graph.node} & forbidden
    if remaining:
        raise ValueError(f"Unexpected dynamic embedding or missing-value operators: {sorted(remaining)}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.output), sess_options=options,
                                  providers=["CPUExecutionProvider"])
    for case, values in enumerate(cases):
        with torch.no_grad():
            expected = model(*values)
        actual = session.run(None, dict(zip(
            ("context_x", "context_y", "target_x"),
            (value.numpy() for value in values), strict=True,
        )))
        for name, value, wanted in zip(("logits", "probabilities"), actual, expected, strict=True):
            if value.shape != (1, args.queries, args.classes) or not np.isfinite(value).all():
                raise ValueError(f"Invalid classifier {name}: {value.shape}")
            np.testing.assert_allclose(value, wanted.numpy(), rtol=1e-3, atol=1e-4)
            print("CLASSIFIER ONNX PARITY", case, name,
                  float(np.max(np.abs(value - wanted.numpy()))), flush=True)
        np.testing.assert_allclose(actual[1].sum(-1), 1, rtol=1e-4, atol=1e-4)
    print("CLASSIFIER EXPORTED", args.output, flush=True)


if __name__ == "__main__":
    main()
