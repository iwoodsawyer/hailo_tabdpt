"""Finite-input TabDPT feature preprocessing for host-preprocessed classifiers."""

import argparse
from pathlib import Path

import numpy as np


def preprocess_features(context, target, sigma=8.0):
    context = np.asarray(context)
    target = np.asarray(target)
    if (context.dtype != np.float32 or target.dtype != np.float32
            or context.ndim < 2 or context.ndim != target.ndim
            or context.shape[:-2] != target.shape[:-2]
            or context.shape[-1] != target.shape[-1] or context.shape[-2] < 2
            or not np.isfinite(context).all() or not np.isfinite(target).all()
            or np.max(np.abs(context)) > 10000 or np.max(np.abs(target)) > 10000):
        raise ValueError("Invalid finite float32 context or target features")
    count = context.shape[-2]
    values = np.concatenate((context, target), axis=-2)

    def clip(data):
        ref = data[..., :count, :]
        origin = ref[..., :1, :]
        mean = origin + np.mean(ref - origin, axis=-2, keepdims=True)
        std = np.sqrt(np.sum((ref - mean) ** 2, axis=-2, keepdims=True) / (count - 1))
        if sigma < (count - 1) / count ** 0.5:
            mask = np.abs(ref - mean) <= sigma * std
            retained = np.sum(mask, axis=-2, keepdims=True, dtype=np.float32)
            if np.any(retained < 2):
                raise ValueError("Outlier refit has fewer than two reference rows")
            refit_mean = np.sum(ref * mask, axis=-2, keepdims=True) / retained
            std = np.sqrt(np.sum((ref - refit_mean) ** 2 * mask, axis=-2, keepdims=True)
                          / (retained - 1))
        return np.maximum(np.minimum(data, mean + sigma * std), mean - sigma * std).astype(np.float32)

    values = clip(values)
    ref = values[..., :count, :]
    origin = ref[..., :1, :]
    mean = origin + np.mean(ref - origin, axis=-2, keepdims=True)
    std = np.sqrt(np.sum((ref - mean) ** 2, axis=-2, keepdims=True) / (count - 1)) + 1e-6
    values = clip((values - mean) / std)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite preprocessed features")
    return (np.ascontiguousarray(values[..., :count, :], dtype=np.float32),
            np.ascontiguousarray(values[..., count:, :], dtype=np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("output must be a new .npz file")
    keys = ("attention_probe/input_layer1", "attention_probe/input_layer2",
            "attention_probe/input_layer3")
    with np.load(args.calibration, allow_pickle=False) as archive:
        if set(archive.files) != set(keys):
            raise ValueError("Unexpected calibration input names")
        context, labels, target = (archive[key] for key in keys)
    context, target = preprocess_features(context, target)
    with args.output.open("xb") as file:
        np.savez(file, **dict(zip(keys, (context, labels, target), strict=True)))
    print("SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()
