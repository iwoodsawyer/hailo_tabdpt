"""Verify and install downloaded release archives into the repository."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def digest(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def install_archive(path, root, archives):
    if path.name not in archives:
        raise ValueError(f"Unknown release archive: {path.name}")
    expected = archives[path.name]
    with path.open("rb") as source:
        if digest(source) != expected["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path.name}")
    targets = {}
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) != len(expected["files"]) or {info.filename for info in infos} != set(expected["files"]):
            raise ValueError("Archive members do not match the release manifest")
        # Preflight every file before writing; preserve existing user artifacts.
        for info in infos:
            parts = PurePosixPath(info.filename).parts
            if not parts or PurePosixPath(info.filename).is_absolute() or "\\" in info.filename or ".." in parts:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            target = root.joinpath(*parts).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError(f"Archive path escapes repository: {info.filename}")
            metadata = expected["files"][info.filename]
            if info.file_size != metadata["bytes"]:
                raise ValueError(f"Wrong file size: {info.filename}")
            with archive.open(info) as source:
                if digest(source) != metadata["sha256"]:
                    raise ValueError(f"Model checksum mismatch: {info.filename}")
            if target.exists():
                if not target.is_file():
                    raise FileExistsError(target)
                with target.open("rb") as source:
                    if digest(source) != metadata["sha256"]:
                        raise FileExistsError(f"Existing model differs; refusing to overwrite {target}")
            targets[info.filename] = target
        for info in infos:
            target = targets[info.filename]
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    print(f"Verified and installed {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models-manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unsupported release manifest schema")
    for path in args.archives:
        install_archive(path, ROOT, manifest["archives"])


if __name__ == "__main__":
    main()
