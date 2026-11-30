import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from host_preprocess import preprocess_features

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "regressor"))
from export_regressor import clip, normalize


class HostPreprocessingTests(unittest.TestCase):
    def test_outlier_and_constant_features_match_torch(self):
        rng = np.random.default_rng(42)
        context = rng.normal(size=(2, 1, 128, 16)).astype(np.float32)
        target = rng.normal(size=(2, 1, 4, 16)).astype(np.float32)
        context[:, :, 0, 0] = 10000
        context[..., 1] = 3
        target[..., 1] = 3
        actual = np.concatenate(preprocess_features(context, target), axis=-2)
        expected = []
        for i in range(len(context)):
            values = torch.from_numpy(np.concatenate((context[i], target[i]), axis=1))
            values = clip(values, 128, 8, finite=True, stable=True)
            values = normalize(values, 128, finite=True, stable=True)[0]
            expected.append(clip(values, 128, 8, finite=True, stable=True).numpy())
        np.testing.assert_allclose(actual, np.stack(expected), rtol=1e-4, atol=1e-4)

    def test_rejects_nonfinite_inputs(self):
        context = np.zeros((1, 128, 16), dtype=np.float32)
        target = np.zeros((1, 4, 16), dtype=np.float32)
        context[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            preprocess_features(context, target)


if __name__ == "__main__":
    unittest.main()
