"""Download the pinned upstream Apache-2.0 checkpoint; do not commit it."""

import hashlib
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REVISION = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
SHA256 = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"


def verify(path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")


def main():
    output = ROOT / "regressor" / "checkpoint" / "tabdpt1_3.safetensors"
    if output.exists():
        verify(output)
        print("Existing checkpoint verified.")
        return
    cached = Path(hf_hub_download(repo_id="Layer6/TabDPT", filename="tabdpt1_3.safetensors",
                                 revision=REVISION))
    verify(cached)
    output.parent.mkdir(parents=True, exist_ok=True)
    with cached.open("rb") as source, output.open("xb") as target:
        shutil.copyfileobj(source, target)
    print("Pinned upstream checkpoint installed.", flush=True)


if __name__ == "__main__":
    main()
