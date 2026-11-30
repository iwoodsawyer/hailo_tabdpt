import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F
from tabdpt import TabDPTRegressor

from native_reference import TabDPTExport
from attention import PackedLayer


def statistics(data, mask=None):
    if mask is None:
        mean = data.mean(dim=1, keepdim=True)
        std = ((data - mean).square().sum(dim=1, keepdim=True) / (data.shape[1] - 1)).sqrt()
        return mean, std
    count = mask.sum(dim=1, keepdim=True)
    mean = torch.where(mask, data, 0).sum(dim=1, keepdim=True) / count
    differences = torch.where(mask, mean - data, 0)
    std = (differences.square().sum(dim=1, keepdim=True) / (count - 1)).sqrt()
    return mean, std


def normalize(data, count, finite=False, stable=False):
    context = data[:, :count]
    if stable and finite:
        # Center before reduction to avoid float32 cancellation on nearly constant columns.
        origin = context[:, :1]
        shifted = data - origin
        offset = shifted[:, :count].mean(dim=1, keepdim=True)
        mean = origin + offset
        std = ((context - mean).square().sum(dim=1, keepdim=True) / (count - 1)).sqrt()
        std = std + 1e-6
        return (data - mean) / std, mean, std
    mean, std = statistics(context, None if finite else ~torch.isnan(context))
    std = std + 1e-6
    return (data - mean) / std, mean, std


def clip(data, count, sigma, finite=False, stable=False):
    context = data[:, :count]
    if finite:
        if stable:
            origin = context[:, :1]
            mean = origin + (context - origin).mean(dim=1, keepdim=True)
            std = ((context - mean).square().sum(dim=1, keepdim=True) / (count - 1)).sqrt()
        else:
            mean, std = statistics(context)
        # Sample z-scores are bounded by (n - 1) / sqrt(n).
        if sigma < (count - 1) / (count ** 0.5):
            mask = ((context - mean).abs() <= sigma * std).to(data.dtype)
            retained = mask.sum(dim=1, keepdim=True)
            refit_mean = (context * mask).sum(dim=1, keepdim=True) / retained
            std = (((context - refit_mean).square() * mask).sum(dim=1, keepdim=True)
                   / (retained - 1)).sqrt()
        lower, upper = mean - sigma * std, mean + sigma * std
        return data + F.relu(lower - data) - F.relu(data - upper)
    mask = ~torch.isnan(context)
    mean, std = statistics(context, mask)
    mask = mask & (sigma * std >= (context - mean).abs())
    _, std = statistics(context, mask)
    return torch.clamp(data, mean - sigma * std, mean + sigma * std)


class BatchFirstBackbone(nn.Module):
    def __init__(self, model, count=16, finite=False):
        super().__init__()
        if count < 2:
            raise ValueError("Sample standard deviation requires at least two context rows")
        self.model = model
        self.count = count
        self.finite = finite
        self.stable_normalization = finite and count >= 64
        self.layers = nn.ModuleList(
            PackedLayer(layer, count + model.n_thinking_rows, split_value=True)
            for layer in model.transformer_encoder
        )

    def encode_features(self, context_x, target_x, preprocessed=False):
        m = self.model
        x = torch.cat((context_x, target_x), dim=1)
        if not preprocessed:
            x = clip(x, self.count, m.clip_sigma, self.finite, self.stable_normalization)
            x, _, _ = normalize(x, self.count, self.finite, self.stable_normalization)
            x = clip(x, self.count, m.clip_sigma, self.finite, self.stable_normalization)
            if not self.finite:
                x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        rows = m.enc_norm(F.linear(x, m.encoder.weight[:, :x.shape[-1]], m.encoder.bias))
        if m.n_thinking_rows:
            rows = torch.cat((m.thinking_embed.unsqueeze(0), rows), dim=1)
        return rows

    def pad_targets(self, targets):
        if self.model.n_thinking_rows:
            targets = F.pad(targets.transpose(1, 2).unsqueeze(2),
                            (self.model.n_thinking_rows, 0)).squeeze(2).transpose(1, 2)
        return targets


class BatchFirstRegressor(BatchFirstBackbone):
    def __init__(self, model, count=16, finite=False):
        super().__init__(model, count, finite)
        edges = torch.linspace(model.regression_bin_min, model.regression_bin_max,
                               model.regression_bin_count + 1)
        self.register_buffer("edges", edges.reshape(1, 1, -1))
        self.register_buffer("centres", ((edges[:-1] + edges[1:]) / 2).reshape(1, 1, -1))

    def forward(self, context_x, context_y, target_x):
        m = self.model
        rows = self.encode_features(context_x, target_x)
        y, mean_y, std_y = normalize(context_y, self.count, self.finite, self.stable_normalization)
        for layer, y_encoder in zip(self.layers, m.reg_y_encoders, strict=True):
            targets = self.pad_targets(y_encoder(y))
            rows = rows + layer(rows, targets)
        logits = m.head(rows[:, self.count + m.n_thinking_rows:]).float()[..., m.n_out:]
        probabilities = logits.softmax(dim=-1)
        predictions = (probabilities * self.centres).sum(-1, keepdim=True) * std_y + mean_y
        borders = F.linear(std_y, self.edges.reshape(-1, 1)) + mean_y
        return predictions, probabilities, borders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--finite-inputs", action="store_true")
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--features", type=int, default=5)
    parser.add_argument("--weights", type=Path,
                        default=Path(__file__).parent / "checkpoint" / "tabdpt1_3.safetensors")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_name(args.output.name + ".data").exists():
        parser.error("Export requires new ONNX and external-data paths")
    if args.references < 2 or args.queries < 2 or args.features < 2:
        parser.error("--references, --queries, and --features must be at least 2")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(47)
    native = TabDPTRegressor(device="cpu", use_flash=False, compile=False,
                            model_weight_path=str(args.weights)).model.eval()
    if args.features > native.num_features:
        parser.error(f"--features must not exceed {native.num_features}")
    reference = TabDPTExport(copy.deepcopy(native), is_cls=False).eval()
    model = BatchFirstRegressor(native, count=args.references, finite=args.finite_inputs).eval()
    print("MODEL", len(model.layers), "LAYERS", native.n_thinking_rows,
          "THINKING ROWS", native.num_features, "MAX FEATURES", flush=True)
    cases = []
    for case in range(5):
        context = torch.randn(1, args.references, args.features)
        targets = torch.randn(1, args.references, 1)
        query = torch.randn(1, args.queries, args.features)
        if case == 1:
            context[:, 1] = context[:, 0]
            context[..., 0] = 1
        elif case == 2:
            if args.finite_inputs:
                context[..., 0] = 2 + context[..., 0] * 1e-5
                targets *= 10000 / targets.abs().max()
            else:
                context[0, 0, 0] = float("nan")
                query[0, 1, 1] = float("nan")
        elif case == 3:
            context[0, 0, 0] = 10000
            query[0, 1, 1] = -10000
        elif case == 4:
            context.zero_()
            targets.fill_(1)
        values = (context, targets, query)
        if args.finite_inputs:
            for value in values:
                if not torch.isfinite(value).all() or value.abs().max() > 10000:
                    raise ValueError("Finite probe inputs must be within [-10000,10000]")
        with torch.no_grad():
            expected = reference(context, targets.squeeze(-1), query)
            actual = model(*values)
        aligned = (expected[0].transpose(0, 1).unsqueeze(-1),
                   expected[1].transpose(0, 1), expected[2].reshape(1, 1, -1))
        for name, value, wanted in zip(("predictions", "probabilities", "borders"),
                                       actual, aligned, strict=True):
            torch.testing.assert_close(value, wanted, rtol=1e-3, atol=1e-4)
            print("NATIVE PARITY", case, name, float((value - wanted).abs().max()), flush=True)
        cases.append(values)
    with torch.no_grad():
        torch.onnx.export(model, cases[0], str(args.output), dynamo=True, verbose=False,
                          opset_version=18, input_names=["context_x", "context_y", "target_x"],
                          output_names=["predictions", "probabilities", "borders"])
    onnx.checker.check_model(str(args.output))
    graph = onnx.load(str(args.output), load_external_data=False).graph
    if args.finite_inputs:
        forbidden = {"IsNaN", "IsInf", "Where", "Not", "And", "GreaterOrEqual"}
        remaining = {node.op_type for node in graph.node} & forbidden
        if remaining:
            raise ValueError(f"Finite specialization still contains masks: {sorted(remaining)}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(args.output), sess_options=options,
                                  providers=["CPUExecutionProvider"])
    for case, values in enumerate(cases):
        with torch.no_grad():
            expected = model(*values)
        actual = session.run(None, dict(zip(("context_x", "context_y", "target_x"),
                                            (value.numpy() for value in values), strict=True)))
        expected_shapes = [(1, args.queries, 1), (1, args.queries, native.regression_bin_count),
                           (1, 1, native.regression_bin_count + 1)]
        if [value.shape for value in actual] != expected_shapes:
            raise ValueError(f"Unexpected complete-regressor outputs: {[value.shape for value in actual]}")
        for name, value, wanted in zip(("predictions", "probabilities", "borders"),
                                       actual, expected, strict=True):
            np.testing.assert_allclose(value, wanted.numpy(), rtol=1e-3, atol=1e-4)
            print("ONNX PARITY", case, name, float(np.max(np.abs(value - wanted.numpy()))), flush=True)


if __name__ == "__main__":
    main()
