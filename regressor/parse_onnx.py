"""Parse a prepared ONNX graph with the normal Hailo DFC parser."""

import argparse
from pathlib import Path
import resource

from hailo_sdk_client import ClientRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--memory-limit-gib", type=int, default=4)
    args = parser.parse_args()
    output = args.model.with_suffix(".har")
    if output.exists():
        parser.error("HAR output must be a new file")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    resource.setrlimit(resource.RLIMIT_DATA, (args.memory_limit_gib * 1024**3,) * 2)
    runner = ClientRunner(hw_arch="hailo10h")
    runner.translate_onnx_model(str(args.model), "attention_probe")
    runner.save_har(str(output))
    print("HAR SAVED", output, flush=True)


if __name__ == "__main__":
    main()
