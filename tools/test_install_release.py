import hashlib
from pathlib import Path
import tempfile
import unittest

from install_release import install_assets
from package_release import RELEASE_FILES


class ReleaseInstallationTests(unittest.TestCase):
    def build(self, directory):
        path = directory / "example.hef"
        content = b"model fixture"
        path.write_bytes(content)
        metadata = {path.name: {"path": "models/classifier/example.hef",
                               "sha256": hashlib.sha256(content).hexdigest(),
                               "bytes": len(content)}}
        return path, metadata

    def test_install_and_preserve_different_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root)
            install_assets([path], root, metadata)
            target = root / "models" / "classifier" / path.name
            self.assertEqual(target.read_bytes(), b"model fixture")
            install_assets([path], root, metadata)
            target.write_bytes(b"user model")
            with self.assertRaises(FileExistsError):
                install_assets([path], root, metadata)
            self.assertEqual(target.read_bytes(), b"user model")

    def test_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root)
            metadata[path.name]["path"] = "models/../../example.hef"
            with self.assertRaisesRegex(ValueError, "Unsafe asset path"):
                install_assets([path], root, metadata)

    def test_reject_checksum_mismatch_before_installing_any_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, metadata = self.build(root)
            other = root / "other.hef"
            other.write_bytes(b"bad")
            metadata[other.name] = {"path": "models/other.hef", "bytes": 3, "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "Asset checksum mismatch"):
                install_assets([path, other], root, metadata)
            self.assertFalse((root / "models").exists())

    def test_release_files_are_unique_hefs_and_mappings(self):
        names = [Path(path).name for path in RELEASE_FILES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(name.endswith((".hef", "_mapping.json")) for name in names))


if __name__ == "__main__":
    unittest.main()
