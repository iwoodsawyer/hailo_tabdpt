import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch
from tabdpt.model import clip_outliers

from export_regressor import clip, normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "classifier"))
from host_preprocess import preprocess_features


class Normalize64(torch.nn.Module):
    def forward(self, x):
        x = clip(x, 64, 8, finite=True, stable=True)
        x = normalize(x, 64, finite=True, stable=True)[0]
        return clip(x, 64, 8, finite=True, stable=True)


class StableNormalizationTests(unittest.TestCase):
    def test_host_preprocessing_matches_airfoil_zero_padded_features(self):
        rng = np.random.default_rng(42)
        values = rng.standard_normal((2, 68, 8)).astype(np.float32)
        values[..., 5:] = 0
        values[:, 64, 0] = 100
        context, target = preprocess_features(values[:, :64], values[:, 64:])
        with torch.inference_mode():
            expected = Normalize64()(torch.from_numpy(values)).numpy()
        np.testing.assert_allclose(np.concatenate((context, target), axis=1),
                                   expected, rtol=1e-4, atol=1e-4)

    def test_128_reference_outlier_refit_matches_native(self):
        rng = np.random.default_rng(42)
        values = rng.standard_normal((1, 132, 16)).astype(np.float32)
        values[0, 0, 0] = 10000
        values[:, :, 1] = 3
        inputs = torch.from_numpy(values)
        actual = clip(inputs, 128, 8, finite=True, stable=True)
        expected = clip_outliers(inputs.transpose(0, 1), 128, n_sigma=8).transpose(0, 1)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        self.assertLess(float(actual[0, 0, 0]), 100)

    def test_nearly_constant_features_match_onnx(self):
        rng = np.random.default_rng(42)
        values = (2 + rng.standard_normal((1, 68, 8)) * 1e-5).astype(np.float32)
        values[:, 64:, :] = rng.standard_normal((1, 4, 8)).astype(np.float32)
        inputs = torch.from_numpy(values)
        model = Normalize64().eval()
        with torch.inference_mode():
            expected = model(inputs).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalize.onnx"
            torch.onnx.export(model, (inputs,), str(path), dynamo=True, opset_version=18,
                              input_names=["x"], output_names=["normalized"], verbose=False)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            actual = session.run(["normalized"], {"x": values})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
