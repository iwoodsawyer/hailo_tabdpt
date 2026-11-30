import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from install_release import install_archive
from package_release import GROUPS


class ReleaseInstallationTests(unittest.TestCase):
    def build(self, directory, name="classifier/models/example.onnx"):
        path = directory / "models.zip"
        content = b"model fixture"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(name, content)
        metadata = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "files": {name: {"sha256": hashlib.sha256(content).hexdigest(),
                                                "bytes": len(content)}}}}
        return path, metadata

    def test_install_and_preserve_different_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root)
            install_archive(path, root, metadata)
            target = root / "classifier" / "models" / "example.onnx"
            self.assertEqual(target.read_bytes(), b"model fixture")
            target.write_bytes(b"user model")
            with self.assertRaises(FileExistsError):
                install_archive(path, root, metadata)
            self.assertEqual(target.read_bytes(), b"user model")

    def test_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root, "../outside.onnx")
            with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
                install_archive(path, root, metadata)

    def test_reject_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root)
            metadata[path.name]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Archive checksum mismatch"):
                install_archive(path, root, metadata)

    def test_onnx_archives_partition_models_by_shape(self):
        onnx_archives = {name: members for name, members in GROUPS.items()
                         if name.startswith("tabdpt-onnx-")}
        all_models = []
        for name, members in onnx_archives.items():
            shape = name.removeprefix("tabdpt-onnx-").removesuffix(".zip")
            models = [member for member in members if member.endswith(".onnx")]
            self.assertTrue(models)
            self.assertTrue(all(f"/{shape}/onnx/" in member for member in models))
            for model in models:
                self.assertIn(model + ".data", members)
            all_models.extend(models)
        self.assertEqual(len(all_models), len(set(all_models)))


if __name__ == "__main__":
    unittest.main()
