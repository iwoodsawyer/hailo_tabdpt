# TabDPT on Hailo-10H

Run a pretrained tabular foundation model on a **Hailo-10H accelerator** or
with **CPU ONNX Runtime**. This repository contains compiler-friendly TabDPT
exports, calibration and evaluation scripts, and interactive MATLAB examples.
Hailo HEFs and their stream mappings are distributed as individual GitHub
release assets. ONNX models can be generated locally.

TabDPT predicts from a small table of labeled **reference rows** and an
unlabeled table of **query rows**. No task-specific weight training is required.
These exports specialize [TabDPT v1.3](https://huggingface.co/Layer6/TabDPT) to
a small fixed task; they are not the full original estimator.

## Start with the examples

| Example | What it does | Backends |
| --- | --- | --- |
| **Digit Detective** | Classifies handwritten **0 vs 1** using five pixel features. View the exact reference/query images supplied to the model. | CPU / GPU / Hailo-10H / auto |
| **Building Energy Explorer** | Predicts heating load from five building-design parameters. Shows reference designs and dataset-target-versus-predicted values. | CPU / GPU / Hailo-10H / auto |
| **Airfoil Explorer** | Predicts sound pressure from five inputs using 64 references and four queries. The airfoil-calibrated hardware model is experimental. | CPU / GPU / Hailo-10H / auto |
| **Letter Explorer** | Experimental A–P classification with 16 features and eight references per class. | CPU / GPU / Hailo-10H / auto |

The building dataset contains published **Ecotect simulations**, not measured
utility bills. Its target is labeled in **dataset heating-load units**, not an
unsupported physical unit.

### 1. Obtain models

For Hailo inference, download the individual `.hef` files and matching
`_mapping.json` files from the repository's **Releases** page. Choose the
assets for the example:

| Example | Asset name prefix | Files needed |
| --- | --- | --- |
| Digit Detective | `tabdpt_v1_3_classifier_c2_r16_q3_f5` | `.hef` |
| Building Energy Explorer | `tabdpt_v1_3_regressor_r16_q3_f5` | `_block_1.hef`, `_block_2.hef` |
| Airfoil Explorer | `tabdpt_v1_3_regressor_r64_q4_f8_airfoil` | both blocks and `_mapping.json` |
| Letter Explorer | `tabdpt_v1_3_classifier_c16_r128_q4_f16` | both blocks and `_mapping.json` |

Other released models and their destination paths are listed in the
[SHA-256 manifest](models-manifest.json). The original 16/3/5 regressor uses
the mappings built into its example. Install downloaded files with:

```powershell
python tools\install_release.py .\downloads\tabdpt_v1_3_classifier_c2_r16_q3_f5.hef
$N = "tabdpt_v1_3_regressor_r64_q4_f8_airfoil"
python tools\install_release.py ".\downloads\${N}_block_1.hef" ".\downloads\${N}_block_2.hef" ".\downloads\${N}_mapping.json"
```

The installer verifies sizes and checksums, rejects unsafe paths, and refuses
to overwrite different existing files. Without Python, verify each SHA-256
checksum and copy each file to the `path` shown in the manifest. Use assets
and the manifest from the **same release/tag**. License and attribution
notices are in [LICENSE](LICENSE) and [NOTICE](NOTICE).

ONNX models are **not released**. For CPU or GPU inference, generate the
required full ONNX models and their external `.data` files locally in a
Python export environment. From the repository root:

```powershell
python -m pip install -r requirements-export.txt
python tools\download_checkpoint.py
python classifier\export_classifier.py models\classifier\16_3_5\onnx\tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx --classes 2
python regressor\export_regressor.py models\regressor\16_3_5\onnx\tabdpt_v1_3_regressor_r16_q3_f5.onnx --finite-inputs
python regressor\export_regressor.py models\regressor\64_4_8\onnx\tabdpt_v1_3_regressor_r64_q4_f8.onnx --finite-inputs --references 64 --queries 4 --features 8
python classifier\export_classifier.py models\classifier\128_4_16\onnx\tabdpt_v1_3_classifier_c16_r128_q4_f16.onnx --classes 16 --references 128 --queries 4 --features 16
```

Run only the exports needed; each exporter requires a new output path and
verifies parity. Keep each `.onnx.data` file beside its `.onnx` file. See
[CONVERSION.md](CONVERSION.md) for other shapes and compilation.

The HEF release comprises one full binary HEF and seven split pairs, including
the airfoil-calibrated pair. These models are experimental; 64/4/8 regressor
histogram probabilities are unreliable. Publishing is a separate step.

### 2. Set up and run MATLAB

Once models are installed or generated, the examples do not require Python or
the MATLAB ONNX toolbox. The verified
configuration is Windows x64, MATLAB R2025b, and .NET 8 or later. CPU inference
uses ONNX Runtime .NET. Run the following once with internet access to install
the pinned NuGet DLLs locally under `matlab\onnxruntime`:

```matlab
addpath("matlab");
setup_tabdpt_onnx;
```

Alternatively, put the managed ONNX Runtime 1.31.1 and System.Numerics.Tensors
9.0.0 `net8.0` DLLs and the ONNX Runtime 1.31.1 `win-x64` native DLLs in a
directory and set `TABDPT_ORT_DIR` to that directory. Restart MATLAB if a
different .NET runtime is already loaded.

For GPU ONNX inference, install the CUDA-enabled ONNX Runtime into a separate
directory, and install a compatible NVIDIA driver, CUDA 13 and cuDNN 9 runtime
DLLs on PATH. From the repository root in MATLAB:

```matlab
addpath("matlab");
setup_tabdpt_onnx(fullfile(pwd,"matlab","onnxruntime-cuda"),"gpu");
```

Restart MATLAB after setup. By default the examples prefer this runtime when
installed; it also supports CPU inference. `TABDPT_ORT_DIR`, if set, overrides
that choice. GPU inference uses CUDA device 0 with TF32 disabled, and reports
an error if no model operations execute on the GPU. ONNX Runtime may still run
unsupported individual operations on CPU.

For Hailo or auto selection, install HailoRT 5.4.0 or 5.5.0 with matching
driver, firmware and Windows C++ SDK, connect a Hailo-10H, and select a
supported Microsoft C++ compiler. Rebuild the MEX after changing HailoRT
versions. From the repository root in MATLAB:

```matlab
addpath("matlab");
mex -setup C++
build_tabdpt_mex;  % pass the HailoRT SDK directory if not installed under Program Files
```

Ensure the HailoRT SDK `bin` directory is on the Windows PATH when MATLAB starts.
Run the examples:

```matlab
addpath("matlab");
tabdpt_digit_detective(Backend="cpu");
tabdpt_energy_explorer(Backend="cpu");
tabdpt_airfoil_explorer(Backend="cpu");
tabdpt_letter_explorer(Backend="cpu");
tabdpt_letter_explorer(Backend="gpu");  % with CUDA runtime and NVIDIA GPU
% With the MEX and a connected Hailo-10H:
tabdpt_digit_detective(Backend="auto");
tabdpt_energy_explorer(Backend="hailo");
tabdpt_letter_explorer(Backend="auto");
```

All examples accept `Tasks` and `ShowFigure`. Headless example:

```matlab
[summary, ~] = tabdpt_energy_explorer(Backend="cpu", ShowFigure=false);
disp(summary);
```

For the hardware-capable examples:

- `Backend="cpu"` always runs CPU ONNX.
- `Backend="gpu"` requires the CUDA ONNX Runtime and a compatible NVIDIA GPU.
- `Backend="hailo"` requires a compatible detected device.
- `Backend="auto"` prefers Hailo-10H, then CUDA GPU ONNX, then CPU ONNX.
  If the Hailo MEX is absent, auto continues to ONNX; if CUDA initialization
  fails, it reports a warning before falling back to CPU.
- Scan, driver, device-identification, selection, and inference errors are
  **reported**, not silently converted into CPU success.
- Multiple compatible devices require `DeviceID`; use the ID reported by
  `hailortcli scan`, rather than assuming an example USB ID is yours.

## Verified results and limitations

Held-out results from 128 bundled tasks:

| Task (references / queries / features) | CPU ONNX | Hailo-10H |
| --- | --- | --- |
| Digits 0/1 (16 / 3 / 5) | **97.14% accuracy** (373/384) | **97.14% accuracy** (373/384) |
| Building heating load (16 / 3 / 5) | **R² 0.848**, MAE 2.481, RMSE 3.544 | **R² 0.762**, MAE 3.289, RMSE 4.431 |
| Airfoil sound pressure (64 / 4 / 8) | R² 0.763, MAE 2.486 dB, RMSE 3.323 dB | R² 0.564, MAE 3.518 dB, RMSE 4.508 dB |
| Letters A–P (128 / 4 / 16) | 74.41% accuracy (381/512) | 67.58% accuracy (346/512) |

Each benchmark uses 128 tasks and 384 or 512 query occurrences, with repeated rows;
these are not independent test samples. Digit/letter/airfoil calibration and
evaluation row pools are disjoint. Energy splitting is by identical selected
five-feature design groups, preventing omitted-feature variants from leaking
across training/validation/test pools. Nearest-reference selection was chosen
on validation, not the test set.

All released HEFs, compiled with DFC 5.4.0, were also tested on HailoRT and
Hailo-10H firmware 5.5.0 using 128 held-out tasks per model. The recorded
benchmark metrics matched the earlier results at the precision shown here.

The HEFs are quantized and calibrated for these experimental input domains.
Other datasets require appropriate input mapping and generally representative
calibration. **No production-accuracy or full Hailo-10 utilization claim is made.**
Energy's hardware adapter uses training-only feature bounds and a reversible
training-only target map; estimated input clipping was zero in its verified run.
Airfoil uses five training-pool-standardized features plus three zero columns;
host preprocessing performs the model's per-task feature normalization. Targets
are supplied directly in dB. The airfoil-specific HEFs were calibrated on 1,024
training tasks and do not establish support for nonzero padded features.
Estimated clipping counts are reported in
`summary.block1_input_saturation` and `summary.block2_input_saturation`;
none were observed in the run above. Histogram probability sums differed from
one by up to 0.185, so those probabilities are not reliable.
The letter HEFs require host feature preprocessing and exchange FLOAT32
boundary tensors. The verified hardware run clipped one context feature;
the clipping counts are reported in the summary.

For comparison, the **unmodified original TabDPTRegressor**, with eight
ensembles and its normal preprocessing, reached airfoil test **R² 0.930 with
176 references** and **0.947 with 256 references**. The 176-reference setting
was the smallest tested in a 16-row refinement to pass validation R² ≥ 0.9;
it is not an exact or universal minimum, nor a Hailo result.
See the [context experiment](regressor/evaluate_airfoil_contexts.py) and
[saved reports](regressor/results).

## Model contract

The digits and energy examples use **batch one**, **16 references**, **three
queries**, and **five features**:

| Input | ONNX shape | Host dtype |
| --- | --- | --- |
| `context_x` | `(1, 16, 5)` | float32 |
| `context_y` | `(1, 16, 1)` | float32 |
| `target_x` | `(1, 3, 5)` | float32 |

Values must be finite and within the export's `[-10000, 10000]` contract.
The airfoil example instead uses 64 references, four queries and eight features;
the letter example uses 128 references, four queries and 16 features.
Classifier labels are integer-valued float32 IDs: 0–1 for the binary model,
0–15 for the 16-class model. Classifiers return logits and probabilities;
the regressor returns predictions, histogram probabilities, and bin borders.

These limits are **export choices, not Hailo hardware maxima**. Other shapes
need their own export, validation, calibration, quantization, and compilation.
The native checkpoint supports at most 16 classification outputs.
Dynamic dimensions are not supported by the supplied models; reference
padding is unsafe without masks because it changes statistics and attention.

Other included fixed-shape models are:

| Task | References / queries / features | CPU ONNX | Hailo-10H |
| --- | --- | --- | --- |
| Binary digits | 64 / 4 / 8 | 100% | 99.61% |
| Letters A–P | 64 / 4 / 8 | 55.86% | 50.39% |
| Building heating load | 64 / 4 / 8 | R² 0.9036 | R² 0.8104 |
| Letters A–P | 128 / 4 / 16 | 74.41% | 67.58% |

These are 128-task benchmarks with 512 repeated query occurrences, not
deployment validation. The 128/4/16 split HEFs require host feature
preprocessing; the full ONNX model accepts raw features. The original 64/4/8
regressor pair was calibrated using standardized building-energy inputs; the
separately named airfoil pair requires host preprocessing. Both have unreliable
histogram probabilities. Each shape and domain has distinct calibration and
stream mappings. See [CONVERSION.md](CONVERSION.md) for reproduction.

To try a larger letter model using a newly generated benchmark fixture:

```powershell
$M = "models\classifier\128_4_16"
$N = "tabdpt_v1_3_classifier_c16_r128_q4_f16"
python classifier\build_64_fixtures.py letter16 classifier\rebuild\letter128-example --onnx "$M\onnx\$N.onnx" --references 128 --features 16
python classifier\evaluate_split_hailo.py "$M\hailo10h" "$M\hailo10h\${N}_mapping.json" classifier\rebuild\letter128-example-report.json --evaluation classifier\rebuild\letter128-example\evaluation.npz --baseline classifier\rebuild\letter128-example\baseline.npy --hef-prefix "${N}_block_" --host-preprocessing --device-id <your-scanned-device-id>
```

The fixture builder uses scikit-learn from the inference requirements.
`--host-preprocessing` is required for this HEF pair.

For the 16/3/5 16-class HEFs, use the bundled held-out fixture:

```powershell
$M = "models\classifier\16_3_5\hailo10h"
$N = "tabdpt_v1_3_classifier_c16_r16_q3_f5"
New-Item -ItemType Directory -Force classifier\rebuild | Out-Null
python classifier\evaluate_split_hailo.py $M "$M\${N}_mapping.json" classifier\rebuild\letter16-report.json --hef-prefix "${N}_block_" --device-id <your-scanned-device-id>
```

For example, the 64/4/8 binary and energy models use their own fixtures:

```powershell
$M = "models\classifier\64_4_8"
$N = "tabdpt_v1_3_classifier_c2_r64_q4_f8"
python classifier\build_64_fixtures.py binary classifier\rebuild\binary64-example --onnx "$M\onnx\$N.onnx"
python classifier\evaluate_split_hailo.py "$M\hailo10h" "$M\hailo10h\${N}_mapping.json" classifier\rebuild\binary64-report.json --evaluation classifier\rebuild\binary64-example\evaluation.npz --baseline classifier\rebuild\binary64-example\baseline.npy --hef-prefix "${N}_block_" --device-id <your-scanned-device-id>

$M = "models\regressor\64_4_8"
$N = "tabdpt_v1_3_regressor_r64_q4_f8"
python classifier\build_64_fixtures.py energy classifier\rebuild\energy64-example --onnx "$M\onnx\$N.onnx"
python regressor\evaluate_energy_hailo.py "$M\hailo10h" "$M\hailo10h\${N}_mapping.json" classifier\rebuild\energy64-example classifier\rebuild\energy64-report.json --hef-prefix "${N}_block_" --device-id <your-scanned-device-id>
```

For the 64/4/8 16-class model, use `letter16` instead of `binary` with the
`tabdpt_v1_3_classifier_c16_r64_q4_f8` model and its own fixture.

The regressor HEFs split the 32 transformer layers into **16 + 16**.
The host dequantizes block 1 outputs and requantizes for block 2 using HailoRT
**FLOAT32** transformations. Their boundary quantization scales differ:
**do not forward raw UINT8 buffers**.
The 64/4/8 airfoil fixture uses training-pool standardization for its five
real features on both CPU and hardware; the three remaining features are zero.

## Repository layout

- [classifier/](classifier): classifier export, digit/letter fixtures,
  and Python evaluation scripts.
- [regressor/](regressor): full/split export, quantization/compilation,
  hardware chaining, energy/airfoil fixtures, and verified reports.
- [tools/](tools): upstream checkpoint downloader and release packaging/installation.
- [matlab/](matlab): examples, tests, native ONNX and HailoRT interfaces,
  and saved example fixtures.
- [CONVERSION.md](CONVERSION.md): reproducible conversion workflow and environment separation.
- [NOTICE](NOTICE): upstream and dataset attribution.

Large models, HARs, checkpoints, build directories, logs, virtual environments,
and staged release assets are excluded from Git. Small benchmark arrays and original
public-data subsets are included so the examples do not need a dataset download.

## Rebuild and test

Inference dependencies, PyTorch export dependencies, and the Linux Hailo DFC
environment are **separate**. See [CONVERSION.md](CONVERSION.md); do not install
the export requirements into the licensed DFC environment.

Python tests:

```powershell
python -m unittest discover -s classifier -p "test_*.py"
python -m unittest discover -s tools -p "test_*.py"
```

MATLAB CPU-only tests:

```matlab
results = runtests("matlab/test_tabdpt_onnx_explorers.m");
assertSuccess(results);
```

The hardware MATLAB tests require a connected Hailo-10H; `test_tabdpt_gpu`
requires the CUDA ONNX Runtime and an NVIDIA GPU.

## License

Repository code is [Apache License 2.0](LICENSE). The pinned upstream TabDPT
code/checkpoint is also Apache-2.0; conversion adaptations are acknowledged in
[NOTICE](NOTICE). Dataset licenses are separate: the UCI datasets are
**CC BY 4.0**, with source citations and transformations in each fixture's
`provenance.json`.

Hailo software/firmware and MATLAB remain separately licensed dependencies.
Neither their binaries nor SDK wheels are redistributed here.
