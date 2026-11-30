import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hailo_platform import FormatType

from evaluate_energy_hailo import runtime_mapping


class RuntimeMappingTests(unittest.TestCase):
    def test_accepts_singleton_layout_changes_and_checks_hash(self):
        info_in = SimpleNamespace(name="in", shape=(1, 64, 1),
                                  format=SimpleNamespace(type=FormatType.UINT8))
        info_out = SimpleNamespace(name="out", shape=(1,))
        hef = SimpleNamespace(get_input_vstream_infos=lambda: [info_in],
                              get_output_vstream_infos=lambda: [info_out])
        block = {"inputs": {"normalized_y": {"name": "in", "shape": [1, 64, 1]}},
                 "outputs": {"std_y": {"name": "out", "shape": [1, 1, 1]}},
                 "hef_sha256": hashlib.sha256(b"hef").hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "block.hef"
            path.write_bytes(b"hef")
            with patch("evaluate_energy_hailo.HEF", return_value=hef):
                inputs, outputs = runtime_mapping(block, path, ("normalized_y",), ("std_y",))
                self.assertEqual(inputs["normalized_y"], ("in", (1, 64, 1)))
                self.assertEqual(outputs["std_y"], ("out", (1,)))
                block["outputs"]["std_y"]["shape"] = [1, 2, 1]
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    runtime_mapping(block, path, ("normalized_y",), ("std_y",))
                block["hef_sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "checksum"):
                    runtime_mapping(block, path, ("normalized_y",), ("std_y",))


if __name__ == "__main__":
    unittest.main()
