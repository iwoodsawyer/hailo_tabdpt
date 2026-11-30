"""Verify chained native classifier HARs against their ONNX counterparts."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import resource
import sys

import numpy as np
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext

from host_preprocess import preprocess_features

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "regressor"))
from verify_split_har import compare, infer, io_mapping

INPUTS = ("context_x", "context_y", "target_x")
STATE = ("rows", "indicators")
OUTPUTS = ("logits", "probabilities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "calibration-letter16" / "evaluation.npz")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--prefix", default="letter16_block")
    parser.add_argument("--host-preprocessing", action="store_true")
    args = parser.parse_args()
    if args.tasks < 1 or args.memory_limit_gib < 1:
        parser.error("--tasks and --memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {key: archive[key] for key in INPUTS}
    paths = [args.directory / f"{args.prefix}_{index}_prepared.onnx" for index in (1, 2)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for path in paths]
    input_shapes = {value.name: tuple(value.shape) for value in sessions[0].get_inputs()}
    if set(input_shapes) != set(INPUTS):
        raise ValueError("Unexpected ONNX input names")
    for key, shape in input_shapes.items():
        value = data[key]
        if (value.ndim != len(shape) + 1 or value.shape[1:] != shape
                or value.dtype != np.float32 or len(value) < args.tasks
                or not np.isfinite(value).all() or np.max(np.abs(value)) > 10000):
            raise ValueError(f"Invalid evaluation input {key}: {value.shape}")
    if args.host_preprocessing:
        data["context_x"], data["target_x"] = preprocess_features(data["context_x"], data["target_x"])
    runners = [ClientRunner(har=str(path.with_suffix(".har"))) for path in paths]
    mappings = [io_mapping(runner, path, names_in, names_out)
                for runner, path, names_in, names_out in
                zip(runners, paths, (INPUTS, STATE), (STATE, OUTPUTS), strict=True)]
    maxima = {}
    with ExitStack() as stack:
        contexts = [stack.enter_context(runner.infer_context(InferenceContext.SDK_NATIVE))
                    for runner in runners]
        for index in range(args.tasks):
            inputs = {key: data[key][index] for key in INPUTS}
            reference_state = dict(zip(STATE, sessions[0].run(list(STATE), inputs), strict=True))
            reference_output = dict(zip(OUTPUTS, sessions[1].run(list(OUTPUTS), reference_state), strict=True))
            state = infer(runners[0], contexts[0], mappings[0], inputs)
            compare(state, reference_state, "boundary", maxima)
            result = infer(runners[1], contexts[1], mappings[1], state)
            compare(result, reference_output, "output", maxima)
            print(f"VALIDATED task={index}", flush=True)
    print("MAX ABS ERROR", maxima, flush=True)


if __name__ == "__main__":
    main()
