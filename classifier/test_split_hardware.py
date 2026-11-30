import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parent


def load_evaluator():
    platform = SimpleNamespace(Device=object, VDevice=object,
                               FormatType=SimpleNamespace(FLOAT32="FLOAT32"))
    spec = importlib.util.spec_from_file_location("split_hardware_test", ROOT / "evaluate_split_hailo.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"hailo_platform": platform}):
        spec.loader.exec_module(module)
    return module


class FakeStream:
    shape = (1, 2)

    def set_format_type(self, value):
        if value != "FLOAT32":
            raise AssertionError("Expected FLOAT32 host transformations")


class FakeConfigured:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def create_bindings(self, input_buffers, output_buffers):
        return input_buffers, output_buffers

    def run(self, bindings, timeout):
        inputs, outputs = bindings[0]
        outputs["out"][:] = inputs["in"] + 1


class FakeModel:
    input_names = ["in"]
    output_names = ["out"]

    def input(self, name):
        return FakeStream()

    def output(self, name):
        return FakeStream()

    def configure(self):
        return FakeConfigured()


class HardwareRoutingTests(unittest.TestCase):
    def test_requires_matching_host_preprocessing(self):
        evaluator = load_evaluator()
        with tempfile.TemporaryDirectory() as directory:
            mapping = Path(directory) / "mapping.json"
            mapping.write_text(json.dumps({"blocks": [], "host_preprocessing": True}))
            argv = ["evaluate_split_hailo.py", directory, str(mapping),
                    str(Path(directory) / "report.json"), "--device-id", "test"]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    evaluator.main()

    def test_float32_boundary_buffers_follow_semantic_mapping(self):
        evaluator = load_evaluator()
        device = SimpleNamespace(create_infer_model=lambda _: FakeModel())
        mapping = {"inputs": {"rows": {"name": "in", "shape": [1, 2]}},
                   "outputs": {"state": {"name": "out", "shape": [1, 2]}}}
        data = {"rows": np.array([[[1, 2]], [[3, 4]]], dtype=np.float32)}
        result, _ = evaluator.run_block(device, Path("block.hef"), mapping, data, 2)
        np.testing.assert_array_equal(result["state"], data["rows"] + 1)

    def test_rejects_mismatched_hef_stream_names(self):
        evaluator = load_evaluator()
        device = SimpleNamespace(create_infer_model=lambda _: FakeModel())
        mapping = {"inputs": {"rows": {"name": "wrong", "shape": [1, 2]}},
                   "outputs": {"state": {"name": "out", "shape": [1, 2]}}}
        with self.assertRaisesRegex(ValueError, "differ from quantized HAR mappings"):
            evaluator.run_block(device, Path("block.hef"), mapping, {}, 1)

    def test_named_hef_pair_is_verified_before_device_scan(self):
        evaluator = load_evaluator()
        evaluator.Device = SimpleNamespace(scan=lambda: [])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest = hashlib.sha256(b"hef").hexdigest()
            blocks = [
                {"inputs": {"context_x": {"shape": [1, 16, 5]},
                            "context_y": {"shape": [1, 16, 1]},
                            "target_x": {"shape": [1, 3, 5]}},
                 "outputs": {"rows": {}, "indicators": {}}, "hef_sha256": digest},
                {"inputs": {"rows": {}, "indicators": {}},
                 "outputs": {"logits": {}, "probabilities": {"shape": [1, 3, 16]}},
                 "hef_sha256": digest},
            ]
            for index in (1, 2):
                (root / f"model_block_{index}.hef").write_bytes(b"hef")
            mapping = root / "mapping.json"
            mapping.write_text(json.dumps({"blocks": blocks}))
            evaluation = root / "evaluation.npz"
            np.savez(evaluation, context_x=np.zeros((1, 1, 16, 5), np.float32),
                     context_y=np.zeros((1, 1, 16, 1), np.float32),
                     target_x=np.zeros((1, 1, 3, 5), np.float32),
                     target_y=np.zeros((1, 3), np.float32))
            baseline = root / "baseline.npy"
            np.save(baseline, np.zeros((1, 3, 16), np.float32))
            argv = ["evaluate_split_hailo.py", directory, str(mapping),
                    str(root / "report.json"), "--device-id", "missing", "--tasks", "1",
                    "--hef-prefix", "model_block_", "--evaluation", str(evaluation),
                    "--baseline", str(baseline)]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "device was not found"):
                    evaluator.main()


if __name__ == "__main__":
    unittest.main()
