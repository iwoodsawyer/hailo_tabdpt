"""Stage individual verified Hailo model files for a GitHub release; never uploads."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
SPLIT_MODELS = [
    ("classifier", "16_3_5", "tabdpt_v1_3_classifier_c16_r16_q3_f5"),
    ("regressor", "16_3_5", "tabdpt_v1_3_regressor_r16_q3_f5"),
    ("classifier", "64_4_8", "tabdpt_v1_3_classifier_c2_r64_q4_f8"),
    ("classifier", "64_4_8", "tabdpt_v1_3_classifier_c16_r64_q4_f8"),
    ("regressor", "64_4_8", "tabdpt_v1_3_regressor_r64_q4_f8"),
    ("classifier", "128_4_16", "tabdpt_v1_3_classifier_c16_r128_q4_f16"),
    ("regressor", "64_4_8", "tabdpt_v1_3_regressor_r64_q4_f8_airfoil"),
]


def model_dir(task, shape):
    return f"models/{task}/{shape}/hailo10h"


RELEASE_FILES = [
    "models/classifier/16_3_5/hailo10h/tabdpt_v1_3_classifier_c2_r16_q3_f5.hef",
    *[
        f"{model_dir(task, shape)}/{name}_block_{block}.hef"
        for task, shape, name in SPLIT_MODELS for block in (1, 2)
    ],
    *[
        f"{model_dir(task, shape)}/{name}_mapping.json"
        for task, shape, name in SPLIT_MODELS
        if (task, shape) != ("regressor", "16_3_5")
    ],
]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release-assets")
    parser.add_argument("--manifest", type=Path, default=ROOT / "models-manifest.json")
    args = parser.parse_args()
    sources = [ROOT / name for name in RELEASE_FILES]
    names = [path.name for path in sources]
    if len(set(names)) != len(names):
        raise ValueError("Release asset filenames must be unique")
    if args.manifest.exists() or any((args.output_dir / name).exists() for name in names):
        raise FileExistsError("Release assets and manifest must be new; preserve existing releases")
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 2, "compiler": "Hailo DFC 5.4.0", "assets": {}}
    for name, source, relative in zip(names, sources, RELEASE_FILES, strict=True):
        target = args.output_dir / name
        with source.open("rb") as input_file, target.open("xb") as output_file:
            shutil.copyfileobj(input_file, output_file)
        manifest["assets"][name] = {
            "path": relative, "sha256": sha256(target), "bytes": target.stat().st_size,
        }
        print(name, target.stat().st_size, "bytes", flush=True)
    with args.manifest.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print("Staged locally. Upload individual assets only after review.", flush=True)


if __name__ == "__main__":
    main()
