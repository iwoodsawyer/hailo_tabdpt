"""Focused tests for correspondence between displayed digits and HEF inputs."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.io import loadmat

from prepare_digit_detective import ROOT, main, prepare_visualization, select_hailo_device


class DigitVisualizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.benchmark = ROOT / "calibration-digits-binary"

    def prepare(self, evaluation: Path, tasks: int) -> dict[str, np.ndarray]:
        return prepare_visualization(
            evaluation, self.benchmark / "provenance.json",
            self.benchmark / "split.npz", tasks,
        )

    def test_displayed_pixels_match_actual_inputs(self) -> None:
        evaluation = self.benchmark / "evaluation.npz"
        data = self.prepare(evaluation, 2)
        self.assertEqual(data["context_images"].shape, (2, 16, 8, 8))
        self.assertEqual(data["query_images"].shape, (2, 3, 8, 8))
        with np.load(evaluation, allow_pickle=False) as archive:
            pixels = data["pixel_indices"]
            np.testing.assert_array_equal(
                data["query_images"].reshape(2, 3, 64)[:, :, pixels],
                archive["target_x"][:2, 0],
            )
            np.testing.assert_array_equal(data["query_labels"], archive["target_y"][:2])

    def test_reject_overlapping_context_and_query(self) -> None:
        with np.load(self.benchmark / "evaluation.npz", allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        data["row_ids"] = data["row_ids"].copy()
        data["row_ids"][0, 16] = data["row_ids"][0, 0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "overlapping.npz"
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "19 distinct source rows"):
                self.prepare(path, 1)

    def test_reject_invalid_task_count(self) -> None:
        for tasks in (0, 129):
            with self.subTest(tasks=tasks), self.assertRaisesRegex(ValueError, "between 1 and"):
                self.prepare(self.benchmark / "evaluation.npz", tasks)

    def test_reject_features_unrelated_to_displayed_image(self) -> None:
        with np.load(self.benchmark / "evaluation.npz", allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        data["target_x"] = data["target_x"].copy()
        data["target_x"][0, 0, 0, 0] += 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mismatched.npz"
            np.savez(path, **data)
            with self.assertRaises(AssertionError):
                self.prepare(path, 1)


class DeviceSelectionTests(unittest.TestCase):
    def scan_with(self, architectures: dict[str, str]):
        class FakeDevice:
            @staticmethod
            def scan():
                return list(architectures)

            def __init__(self, device_id):
                self.control = SimpleNamespace(
                    identify=lambda: SimpleNamespace(
                        device_architecture=architectures[device_id]
                    )
                )

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return patch.dict("sys.modules", {"hailo_platform": SimpleNamespace(Device=FakeDevice)})

    def test_no_device_or_other_architecture(self):
        with self.scan_with({"usb/1:1": "HAILO8"}):
            self.assertEqual(select_hailo_device(None), (None, "No Hailo-10H detected"))
            with self.assertRaisesRegex(ValueError, "not a Hailo-10H"):
                select_hailo_device("usb/1:1")

    def test_detect_hailo_and_require_selection_for_multiple(self):
        with self.scan_with({"usb/1:1": "HAILO8", "usb/1:2": "HAILO10H"}):
            self.assertEqual(select_hailo_device(None), ("usb/1:2", ""))
            with self.assertRaisesRegex(ValueError, "not an attached"):
                select_hailo_device("usb/1:9")
        with self.scan_with({"0000:01:00.0": "HAILO10H", "usb/1:2": "HAILO10H"}):
            with self.assertRaisesRegex(ValueError, "Multiple Hailo"):
                select_hailo_device(None)
            self.assertEqual(select_hailo_device("0000:01:00.0"), ("0000:01:00.0", ""))

    def test_scan_failure_is_not_a_cpu_fallback(self):
        class FakeDevice:
            @staticmethod
            def scan():
                raise RuntimeError("driver failure")

        with patch.dict("sys.modules", {"hailo_platform": SimpleNamespace(Device=FakeDevice)}):
            with self.assertRaisesRegex(RuntimeError, "driver failure"):
                select_hailo_device(None)


class BackendRoutingTests(unittest.TestCase):
    def test_auto_routes_detected_device_to_hardware(self):
        baseline = np.load(ROOT / "calibration-digits-binary" / "baseline_probabilities.npy")[:1]
        hardware = Mock(return_value=({"hardware_accuracy": 1.0}, baseline))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.mat"
            args = ["prepare_digit_detective.py", "--tasks", "1", "--output", str(output)]
            with (patch("sys.argv", args),
                  patch("prepare_digit_detective.select_hailo_device", return_value=("usb/1:2", "")),
                  patch("prepare_digit_detective.prepare_visualization", return_value={}),
                  patch.dict("sys.modules", {"demo_digits_hailo10h": SimpleNamespace(run_benchmark=hardware)})):
                main()
            self.assertEqual(hardware.call_args.args[-1], "usb/1:2")
            self.assertIn('"backend": "hailo"', str(loadmat(output)["report_json"].item()))

    def test_hardware_errors_do_not_fall_back(self):
        hardware = Mock(side_effect=RuntimeError("hardware inference failed"))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.mat"
            args = ["prepare_digit_detective.py", "--tasks", "1", "--output", str(output)]
            with (patch("sys.argv", args),
                  patch("prepare_digit_detective.select_hailo_device", return_value=("usb/1:2", "")),
                  patch("prepare_digit_detective.prepare_visualization", return_value={}),
                  patch.dict("sys.modules", {"demo_digits_hailo10h": SimpleNamespace(run_benchmark=hardware)})):
                with self.assertRaisesRegex(RuntimeError, "hardware inference failed"):
                    main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
