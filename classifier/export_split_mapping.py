"""Export semantic split-model stream mappings from quantized HARs."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys

import onnxruntime as ort
from hailo_sdk_client import ClientRunner
from hailo_sdk_client.exposed_definitions import States

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "regressor"))
from verify_split_har import io_mapping, STATE as REGRESSOR_STATE, OUTPUTS as REGRESSOR_OUTPUTS

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", default="letter16_block")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--host-preprocessing", action="store_true")
    parser.add_argument("--model-kind", choices=("classifier", "regressor"), default="classifier")
    parser.add_argument("--hef-suffix", default="")
    args = parser.parse_args()
    if args.output.exists() or args.memory_limit_gib < 1:
        parser.error("output must be new and memory limit must be positive")
    if args.hef_suffix and (Path(args.hef_suffix).name != args.hef_suffix
                            or not args.hef_suffix.startswith("-")):
        parser.error("--hef-suffix must be a filename suffix starting with '-'")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    mappings = []
    state = STATE if args.model_kind == "classifier" else REGRESSOR_STATE
    outputs_names = OUTPUTS if args.model_kind == "classifier" else REGRESSOR_OUTPUTS
    for index, names_in, names_out in zip((1, 2), (INPUTS, state), (state, outputs_names), strict=True):
        onnx = args.directory / f"{args.prefix}_{index}_prepared.onnx"
        har = args.directory / f"block{index}-quantized.har"
        runner = ClientRunner(har=str(har))
        if runner.state != States.QUANTIZED_MODEL:
            raise ValueError(f"Expected quantized block {index}, got {runner.state}")
        mapped_inputs, mapped_outputs = io_mapping(runner, onnx, names_in, names_out)
        hn = runner.get_hn_dict()
        session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        shapes = {value.name: value.shape for value in (*session.get_inputs(), *session.get_outputs())}
        inputs = {alias: {"name": name, "shape": shapes[alias]}
                  for alias, (name, _) in mapped_inputs.items()}
        outputs = {alias: {"name": name, "shape": shapes[alias]}
                   for alias, name in zip(mapped_outputs, hn["net_params"]["output_layers_order"], strict=True)}
        with har.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        with (args.directory / f"block{index}{args.hef_suffix}.hef").open("rb") as file:
            hef_checksum = hashlib.file_digest(file, "sha256").hexdigest()
        mappings.append({"inputs": inputs, "outputs": outputs,
                         "quantized_har_sha256": checksum, "hef_sha256": hef_checksum})
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"blocks": mappings, "host_preprocessing": args.host_preprocessing,
                   "model_kind": args.model_kind, "hef_suffix": args.hef_suffix,
                   "source": "Quantized HAR metadata and prepared ONNX aliases"},
                  file, indent=2, allow_nan=False)
        file.write("\n")
    print("SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()
