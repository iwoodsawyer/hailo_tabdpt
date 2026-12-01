"""Package verified model files for local GitHub release staging; never uploads."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
FULL_MODELS = [
    ("classifier", "16_3_5", "tabdpt_v1_3_classifier_c2_r16_q3_f5"),
    ("classifier", "16_3_5", "tabdpt_v1_3_classifier_c16_r16_q3_f5"),
    ("regressor", "16_3_5", "tabdpt_v1_3_regressor_r16_q3_f5"),
    ("classifier", "64_4_8", "tabdpt_v1_3_classifier_c2_r64_q4_f8"),
    ("classifier", "64_4_8", "tabdpt_v1_3_classifier_c16_r64_q4_f8"),
    ("regressor", "64_4_8", "tabdpt_v1_3_regressor_r64_q4_f8"),
    ("classifier", "128_4_16", "tabdpt_v1_3_classifier_c16_r128_q4_f16"),
]
SPLIT_MODELS = FULL_MODELS[1:]


def model_dir(task, shape, format_name):
    return f"models/{task}/{shape}/{format_name}"


def onnx_files(task, shape, name):
    directory = model_dir(task, shape, "onnx")
    return [f"{directory}/{name}.onnx", f"{directory}/{name}.onnx.data"]


GROUPS = {
    "tabdpt-hailo10h-hefs.zip": [
        "LICENSE",
        "NOTICE",
        "models/classifier/16_3_5/hailo10h/tabdpt_v1_3_classifier_c2_r16_q3_f5.hef",
        *[
            f"{model_dir(task, shape, 'hailo10h')}/{name}_block_{block}.hef"
            for task, shape, name in SPLIT_MODELS for block in (1, 2)
        ],
        *[
            f"{model_dir(task, shape, 'hailo10h')}/{name}_mapping.json"
            for task, shape, name in SPLIT_MODELS
            if (task, shape) != ("regressor", "16_3_5")
        ],
        *[
            f"models/regressor/64_4_8/hailo10h/tabdpt_v1_3_regressor_r64_q4_f8_airfoil_block_{block}.hef"
            for block in (1, 2)
        ],
        "models/regressor/64_4_8/hailo10h/tabdpt_v1_3_regressor_r64_q4_f8_airfoil_mapping.json",
    ],
    **{
        f"tabdpt-onnx-{selected_shape}.zip": [
            "LICENSE",
            "NOTICE",
            *[file for task, shape, name in FULL_MODELS if shape == selected_shape
              for file in onnx_files(task, shape, name)],
            *[file for task, shape, name in SPLIT_MODELS if shape == selected_shape
              for block in (1, 2) for file in onnx_files(task, shape, f"{name}_block_{block}")],
        ]
        for selected_shape in ("16_3_5", "64_4_8", "128_4_16")
    },
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release-assets")
    parser.add_argument("--manifest", type=Path, default=ROOT / "models-manifest.json")
    args = parser.parse_args()
    destination = args.output_dir
    manifest_path = args.manifest
    archives = {name: destination / name for name in GROUPS}
    if manifest_path.exists() or any(path.exists() for path in archives.values()):
        raise FileExistsError("Release archives and manifest must be new; preserve existing releases")
    for files in GROUPS.values():
        for name in files:
            if not (ROOT / name).is_file():
                raise FileNotFoundError(f"Missing model: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "compiler": "Hailo DFC 5.4.0", "archives": {}}
    for name, members in GROUPS.items():
        files = {}
        with zipfile.ZipFile(archives[name], "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for member in members:
                path = ROOT / member
                files[member] = {"sha256": sha256(path), "bytes": path.stat().st_size}
                archive.write(path, member)
        manifest["archives"][name] = {
            "sha256": sha256(archives[name]), "bytes": archives[name].stat().st_size, "files": files,
        }
        print(name, archives[name].stat().st_size, "bytes", flush=True)
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print("Staged locally. Upload the archives to a GitHub release only after review.", flush=True)


if __name__ == "__main__":
    main()
