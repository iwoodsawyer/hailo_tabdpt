"""Verify and install downloaded individual release assets into the repository."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parent.parent


def digest(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def install_assets(paths, root, assets):
    targets = []
    seen = set()
    for path in paths:
        if path.name not in assets:
            raise ValueError(f"Unknown release asset: {path.name}")
        if path.name in seen:
            raise ValueError(f"Duplicate release asset: {path.name}")
        seen.add(path.name)
        metadata = assets[path.name]
        relative = PurePosixPath(metadata["path"])
        if (relative.is_absolute() or "\\" in metadata["path"] or ".." in relative.parts
                or not relative.parts or relative.parts[0] != "models" or relative.name != path.name):
            raise ValueError(f"Unsafe asset path: {metadata['path']}")
        target = root.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ValueError(f"Asset path escapes repository: {metadata['path']}")
        if path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Asset size mismatch: {path.name}")
        with path.open("rb") as source:
            if digest(source) != metadata["sha256"]:
                raise ValueError(f"Asset checksum mismatch: {path.name}")
        if target.exists():
            if not target.is_file():
                raise FileExistsError(target)
            with target.open("rb") as existing:
                if digest(existing) != metadata["sha256"]:
                    raise FileExistsError(f"Existing model differs; refusing to overwrite {target}")
        targets.append((path, target))
    for path, target in targets:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
        print(f"Verified and installed {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models-manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 2:
        raise ValueError("Unsupported release manifest schema")
    install_assets(args.assets, ROOT, manifest["assets"])


if __name__ == "__main__":
    main()
