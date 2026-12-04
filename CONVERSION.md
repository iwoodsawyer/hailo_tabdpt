# Conversion and compilation

This is an experimental fixed-shape deployment of TabDPT v1.3, not the
original estimator's complete preprocessing, context selection, or ensemble
pipeline. Preserve the held-out fixtures and input contract when reproducing
the released models.

The exporters also accept `--references 64 --queries 4 --features 8` for
experimental larger-shape models. These dimensions create separate ONNX graphs;
they do not change the supplied 16/3/5 HEFs or make the examples dynamic.
For 64 or more references, finite-input exports center values before computing
statistics to reduce float32 cancellation on nearly constant features. Validate
parity with the original estimator, calibration, and hardware for each variant.
New graphs require their own representative calibration and compilation;
results from one variant do not establish support for another.
The experimental 64/4/8 split binary and 16-class classifiers have since run
on a Hailo-10H with HailoRT 5.4.0. On 128 held-out tasks each, binary digits
accuracy was 99.61% on hardware versus 100% with ONNX, and letter accuracy was
50.39% versus 55.86% with ONNX. The 512 query occurrences per benchmark include
repeated rows; these results are not deployment validation. The 64/4/8 regressor
was also compiled as two blocks and tested on the building-energy fixture:
hardware R² was 0.8104 and MAE was 2.858 dataset units, compared with ONNX
R² 0.9036 and MAE 2.155. Histogram probability sums had a maximum error of
1.0, so those probability outputs are not reliable. This is experimental and
does not validate other datasets or deployment conditions.
`classifier/build_64_fixtures.py` can prepare benchmark-only data for this
shape: eight selected digit pixels, eight letter features, all eight building
energy features, or five airfoil features followed by three zeros. It samples 64 distinct
references and four distinct queries per task, with calibration rows disjoint
from held-out queries, and runs an ONNX baseline. Energy references come from
the training pool; its held-out queries are from separate five-feature design
groups. Its output directory must be new.

For example, after exporting a 64/4/8 ONNX binary classifier:

```powershell
python classifier\build_64_fixtures.py binary classifier\rebuild\binary64-fixtures --onnx classifier\rebuild\binary64.onnx
python classifier\export_split.py classifier\rebuild\binary64-split --prefix binary64_block --classes 2 --references 64 --queries 4 --features 8 --evaluation classifier\rebuild\binary64-fixtures\evaluation.npz --reference classifier\rebuild\binary64.onnx
```

For the 16-class model use `letter16`, `--classes 16` and its own ONNX.
For regression use `energy` or `airfoil` and the regressor ONNX, then
`regressor/export_split.py --references 64 --queries 4 --features 8` with the
corresponding `--evaluation` and `--reference` paths. New split ONNX files
must be prepared and independently parsed, calibrated, quantized, evaluated,
compiled, and tested on the device. Do not reuse force ranges or stream mappings
from a different shape without checking them. The verified 64/4/8 HEF pairs
and their mappings are included in the release.
Airfoil-only calibration leaves the final three feature columns at zero and
cannot establish support for nonzero values in those columns; use representative
eight-feature calibration such as `energy` and verify the intended domains.
For a domain-specific regressor, `regressor/export_split.py` also accepts
`--host-preprocessing`; the resulting first block expects features transformed
with `classifier/host_preprocess.py`. Apply the same flag when verifying the
split HAR, evaluating quantized HARs, and exporting its mapping. The MATLAB
implementation of the equivalent transformation is
`matlab/tabdpt_preprocess_features.m`. This option does not by itself establish
successful quantization, compilation, or hardware accuracy.
The airfoil-specific 64/4/8 pair uses this option, 1,024 training-only tasks,
quantization optimization level 0 and compiler optimization level 1. Its
block-1 range override is `regressor/model-scripts/airfoil64-host-block1.alls`,
derived from the DFC recommendation for that calibration (including zero as
required by the model-script validator). Block 2 calibration must use the
quantized block-1 outputs. On 128 held-out tasks the actual Hailo-10H MAE/RMSE
were 3.518/4.508 dB, versus ONNX 2.486/3.323 dB; no input clipping was
observed. Repeated query rows and imperfect probability sums limit the result;
it is not deployment validation.
When evaluating an energy-calibrated split regressor with
`regressor/evaluate_split_quantized.py`, supply `--target-unit dataset_units`
so the report does not label heating-load errors in dB.
For hardware validation, export a regressor mapping with
`classifier/export_split_mapping.py --model-kind regressor` and the matching
`--hef-suffix`, then use `regressor/evaluate_energy_hailo.py` with the energy
fixture. The fixture contains features standardized using the training pool.

For the experimental 128-reference, 4-query, 16-feature letter classifier,
use `build_64_fixtures.py letter16 --references 128 --features 16`. At this
reference count, TabDPT's outlier clipping can require a masked statistics
refit; DFC 5.4.0 does not parse the comparison used for that refit. The split
exporter supports `--host-preprocessing` to move feature preprocessing to
`classifier/host_preprocess.py` before block 1. This changes the HEF input
contract: pass preprocessed features, not raw features. Run
`host_preprocess.py` on the calibration archive, and use that output for
block 1 quantization and boundary calibration. Pass `--host-preprocessing`
to split HAR verification, quantized evaluation, mapping export, and hardware
evaluation; the mapping records the requirement and hardware evaluation
rejects a mismatch. One split pair was tested on Hailo-10H: on 128 held-out
letter tasks its accuracy was 67.58%, versus 74.41% for ONNX. The 512 query
occurrences include repeated rows. Validate each newly compiled pair independently.

For a successfully quantized and compiled split classifier, export the semantic
stream mapping from its two quantized HARs in the DFC environment:

```bash
python classifier/export_split_mapping.py classifier/rebuild/letter16-split-v1 classifier/rebuild/letter16-split-v1/stream-mapping.json
```

In the HailoRT environment, evaluate the corresponding HEF pair:

```powershell
python classifier\evaluate_split_hailo.py classifier\rebuild\letter16-split-v1 classifier\rebuild\letter16-split-v1\stream-mapping.json classifier\rebuild\letter16-split-v1\hardware-evaluation.json --device-id <your-scanned-device-id>
```

These commands require completed `block1-quantized.har`, `block2-quantized.har`,
`block1.hef`, and `block2.hef`; they do not compile models. The evaluator checks
the HEF hashes, stream names and shapes, and uses FLOAT32 host transformations
between blocks. For another shape provide the matching prefix, held-out fixture,
and CPU baseline. A saved mapping alone is not hardware verification.

## Environments

1. **CPU/export:** use a dedicated Python environment. The export was validated
   with Python 3.14, TabDPT 1.3.1, PyTorch 2.15.0+cpu, NumPy 2.5.4,
   ONNX 1.23.2, ONNX Script 0.7.2, and ONNX Runtime 1.31.1.
2. **Compiler:** Linux with licensed **Hailo DFC 5.4.0**, targeting `hailo10h`.
   The verified compiler environment used Python 3.12. Install/activate it
   according to Hailo's instructions; no proprietary wheels are provided.
3. **Hardware runtime:** HailoRT **5.4.0** was used for the original
   benchmarks; the released HEFs were also tested with HailoRT and firmware
   **5.5.0**. Python hardware evaluation scripts use a matching HailoRT Python
   environment. MATLAB examples instead use a native HailoRT C++ MEX built
   against the installed SDK and ONNX Runtime .NET for CPU; see
   [README.md](README.md) for setup.

Do not merge the export dependency stack into the DFC environment.
Compiler runs can take hours and several GiB of memory. Run stages sequentially
on a shared machine; do not launch duplicate jobs. The scripts' memory limits
are process **data-segment** limits, not strict total-RSS caps.
The verified long runs used a 21 GiB data-segment allowance; this is not a
guarantee of sufficient resources on another machine.

## 1. Obtain upstream weights

In the CPU/export environment, from the repository root:

```powershell
python -m pip install -r requirements-export.txt
python tools\download_checkpoint.py
```

The downloader obtains `tabdpt1_3.safetensors` directly from
[Layer6/TabDPT](https://huggingface.co/Layer6/TabDPT), revision
`a5ca6e01c0fa09ec68c73e958e5199d1932abb3a`, verifies SHA-256
`97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb`,
and writes the ignored `regressor/checkpoint/` directory.
It does not redistribute the checkpoint through this repository's release.

## 2. Export and prepare ONNX

These PowerShell commands use fresh ignored output paths:

```powershell
New-Item -ItemType Directory -Force classifier\rebuild\export, regressor\rebuild\export

python classifier\export_classifier.py classifier\rebuild\export\tabdpt_v1_3_binary_classifier.onnx --classes 2
python regressor\prepare_onnx.py classifier\rebuild\export\tabdpt_v1_3_binary_classifier.onnx

python classifier\export_classifier.py classifier\rebuild\export\tabdpt_v1_3_letter_classifier.onnx --classes 16
python regressor\prepare_onnx.py classifier\rebuild\export\tabdpt_v1_3_letter_classifier.onnx

python regressor\export_regressor.py regressor\rebuild\export\tabdpt_v1_3_regressor.onnx --finite-inputs
python regressor\prepare_onnx.py regressor\rebuild\export\tabdpt_v1_3_regressor.onnx
```

Exporters validate native-reference parity and CPU ONNX parity, including
constant/near-constant inputs and contract extremes. Preparation folds graph
constants and validates CPU parity. ONNX external weights must remain beside
their matching `.onnx` file. New-output guards intentionally reject overwrites.

ONNX models are not released. The expected runtime paths live under
`models/<task>/<references>_<queries>_<features>/onnx/`; see the README for
commands to generate the full models used by the examples. The compilation
commands below assume the corresponding models have been generated and
prepared locally. Substitute prepared paths consistently and regenerate or
check the associated calibration and baselines.

## 3. Calibration data and host normalization

Bundled calibration archives contain **1024 tasks**, with named DFC input keys
`attention_probe/input_layer1`, `input_layer2`, and `input_layer3`.
Evaluation archives contain **128 held-out tasks**, using the semantic ONNX
names and query labels. Calibration/evaluation source pools are disjoint.

Fixture builders in the CPU environment:

```powershell
python classifier\build_calibration.py classifier\rebuild\digits-fixtures --onnx models\classifier\16_3_5\onnx\tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx
python classifier\build_letter_calibration.py classifier\rebuild\letter-fixtures
python regressor\build_calibration.py regressor\rebuild\airfoil-fixtures --onnx models\regressor\16_3_5\onnx\tabdpt_v1_3_regressor_r16_q3_f5.onnx
python regressor\build_energy_demo.py --help
```

The airfoil source download/build excludes rows outside the finite contract.
For regenerated airfoil fixtures:

```powershell
python regressor\standardize_inputs.py regressor\rebuild\airfoil-fixtures\calibration.npz regressor\rebuild\airfoil-fixtures\evaluation.npz regressor\rebuild\airfoil-fixtures\feature_standardization.json regressor\rebuild\airfoil-fixtures\calibration-standardized.npz regressor\rebuild\airfoil-fixtures\evaluation-standardized.npz
python regressor\baseline_standardized.py models\regressor\16_3_5\onnx\tabdpt_v1_3_regressor_r16_q3_f5.onnx regressor\rebuild\airfoil-fixtures\evaluation-standardized.npz regressor\rebuild\airfoil-fixtures\baseline_predictions.npy regressor\rebuild\airfoil-fixtures\baseline_predictions_standardized.npy
```

The fixed feature map derives mean/std from **calibration features only** and
applies `(x - mean) / std` to `context_x` and `target_x`, leaving `context_y`
unchanged. Check standardized-vs-raw baseline parity; do not omit the same map
at hardware inference.

The energy demo reuses the regression HEFs through a separate training-only
affine input/target adapter. It is not an energy-calibrated HEF. See
`classifier/prepare_energy_explorer.py` and the fixture provenance.

## 4. Parse and compile the binary classifier

The remaining commands are **bash**, run from this repository root in the
activated **Linux DFC** environment. Paths are Linux-relative.
The parser uses normal public `ClientRunner.translate_onnx_model` APIs.
The network name `attention_probe` is deliberate: calibration keys,
model scripts, and verified runtime stream names depend on it.
There are no private SDK monkey patches or diagnostic hooks.

```bash
mkdir -p classifier/rebuild
python regressor/parse_onnx.py models/classifier/16_3_5/onnx/tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx --memory-limit-gib 21
python regressor/verify_full.py models/classifier/16_3_5/onnx/tabdpt_v1_3_classifier_c2_r16_q3_f5.har --classification --metadata-only
python regressor/quantize_full.py models/classifier/16_3_5/onnx/tabdpt_v1_3_classifier_c2_r16_q3_f5.har classifier/calibration-digits-binary/calibration.npz classifier/rebuild/binary-quantized.har --classification-classes 2 --memory-limit-gib 21 --extra-model-script classifier/model-scripts/binary-matmul-ranges.alls
python classifier/evaluate_quantized.py classifier/rebuild/binary-quantized.har models/classifier/16_3_5/onnx/tabdpt_v1_3_classifier_c2_r16_q3_f5.onnx classifier/calibration-digits-binary/evaluation.npz classifier/calibration-digits-binary/baseline_probabilities.npy classifier/rebuild/binary-quantized-evaluation.json --classes 2 --memory-limit-gib 21
python regressor/compile_hef.py classifier/rebuild/binary-quantized.har classifier/rebuild/tabdpt_v1_3_binary_classifier_candidate.hef --memory-limit-gib 21 --extra-model-script classifier/model-scripts/binary-compile-level0.alls
```

Quantization uses optimization/compression level 0, calibration batch 1, and
the saved production matmul range commands recommended by DFC for this graph
and fixture. These are **not universal ranges**. Changing shapes, data, graph,
or SDK version requires renewed validation and possibly different recommendations.
The script verifies the saved archive reloads as `QUANTIZED_MODEL`.
Evaluation in `SDK_QUANTIZED` is simulation, not hardware verification.

The released verified binary HEF is named `tabdpt_v1_3_classifier_c2_r16_q3_f5.hef`.
Keep the fresh output separate until validation; runtime examples expect the
released filename.

For 16 classes, substitute the 16-class ONNX/fixture paths, `--classes 16`,
`--classification-classes 16`, and `letter16-discovery.alls`.
That `.alls` file contains normal production force-range commands, not hooks.
The full 16-class pipeline is not included in the HEF release. A
separately compiled 16/3/5 split classifier ran on Hailo-10H: on 128 held-out
letter tasks its accuracy was 17.97%, compared with 20.83% for ONNX. The 384
query occurrences include repeated rows.

## 5. Split-regressor workflow

The full regressor did not compile successfully in the verified environment.
Splitting at transformer layer 16 enabled compilation of both blocks.
To regenerate splits in the CPU/export environment:

```powershell
python regressor\export_split.py regressor\rebuild\split-fresh --reference models\regressor\16_3_5\onnx\tabdpt_v1_3_regressor_r16_q3_f5.onnx
python regressor\prepare_onnx.py regressor\rebuild\split-fresh\tabdpt_v1_3_regressor_block_1.onnx
python regressor\prepare_onnx.py regressor\rebuild\split-fresh\tabdpt_v1_3_regressor_block_2.onnx
```

The split exporter validates state/output shapes, PyTorch parity, and chained
ONNX parity against the unsplit ONNX reference on held-out tasks.
For DFC compilation, the following uses the newly prepared split ONNX pair.

```bash
S=regressor/rebuild/split-fresh
python regressor/parse_onnx.py "$S/tabdpt_v1_3_regressor_block_1_prepared.onnx" --memory-limit-gib 21
python regressor/parse_onnx.py "$S/tabdpt_v1_3_regressor_block_2_prepared.onnx" --memory-limit-gib 21
python regressor/verify_split_har.py "$S" --memory-limit-gib 21

python regressor/quantize_full.py "$S/tabdpt_v1_3_regressor_block_1_prepared.har" regressor/calibration-airfoil/calibration-standardized.npz "$S/block1-quantized.har" --memory-limit-gib 21 --extra-model-script regressor/model-scripts/block1-discovery.alls
python regressor/calibrate_split_boundary.py "$S" "$S/block2-calibration.npz" --memory-limit-gib 21
python regressor/quantize_full.py "$S/tabdpt_v1_3_regressor_block_2_prepared.har" "$S/block2-calibration.npz" "$S/block2-quantized.har" --memory-limit-gib 21 --extra-model-script regressor/model-scripts/block2-discovery.alls
python regressor/evaluate_split_quantized.py "$S" "$S/new-quantized-evaluation.json" --memory-limit-gib 21

python regressor/compile_hef.py "$S/block1-quantized.har" "$S/tabdpt_v1_3_regressor_block_1_candidate.hef" --memory-limit-gib 21 --extra-model-script regressor/model-scripts/regressor-compile-level0.alls
python regressor/compile_hef.py "$S/block2-quantized.har" "$S/tabdpt_v1_3_regressor_block_2_candidate.hef" --memory-limit-gib 21 --extra-model-script regressor/model-scripts/regressor-compile-level0.alls
```

**Important:** block 2 calibration comes from **SDK_QUANTIZED block 1 outputs
on calibration tasks**, not raw/native block 1 and not held-out evaluation.
`calibrate_split_boundary.py` verifies semantic mappings and saves provenance.
The empty `block2-discovery.alls` intentionally adds no force-range commands.

Verified HEFs: block 1 **33,857,536 bytes / 45 contexts**; block 2
**42,921,984 bytes / 41 contexts**. Fresh outputs use `_candidate` to prevent
accidental replacement.

Boundary tensors:

| Semantic tensor | Block 1 output | Block 2 host input |
| --- | --- | --- |
| `rows` | `(1,83,512)` | `(1,83,512)` |
| `normalized_y` | `(1,16,1)` | `(1,16,1)` |
| `mean_y` | `(1,)` | `(1,1,1)` |
| `std_y` | `(1,)` | `(1,1,1)` |

Use the verified mappings and HailoRT FLOAT32 transformations in
`regressor/evaluate_split_hailo.py`; reshape mean/std before forwarding.
Direct raw UINT8 forwarding is wrong because boundary scales differ.

## 6. Validate on hardware and package

Use the **HailoRT** environment, not DFC:

```powershell
hailortcli scan
python regressor\evaluate_split_hailo.py --device-id <your-scanned-device-id> --tasks 128 --output regressor\rebuild\new-hardware-evaluation.json
```

The evaluator uses the runtime paths
`tabdpt_v1_3_regressor_r16_q3_f5_block_1.hef` and
`tabdpt_v1_3_regressor_r16_q3_f5_block_2.hef` in `models/regressor/16_3_5/hailo10h/`.
Do not replace those with freshly compiled outputs until intentionally testing
the new pair with matching mappings/normalization. MATLAB hardware tests also
exercise the installed verified models; a successful SDK simulation alone does
not establish device readiness.

To stage individual HEFs and mappings without overwriting existing files:

```powershell
python tools\package_release.py --output-dir release-assets\next --manifest release-assets\next\models-manifest.json
```

This writes ignored individual release assets and a candidate manifest. It
**does not upload or publish**. The manifest and asset outputs must be new.
After validation, intentionally update the repository manifest for the new tag.
The package allowlist excludes ONNX models, HARs, checkpoints, logs, SDK
software, and unverified HEFs. Keep `LICENSE` and `NOTICE` in the repository.

Before publication, review attribution, run tests, review Git's tracked files,
and attach the individual HEFs and mapping files to the matching GitHub release.
