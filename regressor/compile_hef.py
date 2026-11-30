import argparse
from pathlib import Path
import resource

from hailo_sdk_client import ClientRunner
from hailo_sdk_client.exposed_definitions import States


def main():
    parser = argparse.ArgumentParser(description="Compile a quantized TabDPT HAR to HEF.")
    parser.add_argument("har", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory-limit-gib", type=int, default=7)
    parser.add_argument(
        "--extra-model-script",
        type=Path,
        help="Compile-stage model-script commands, for example "
        "performance_param(compiler_optimization_level=0)",
    )
    args = parser.parse_args()
    if args.output.resolve() == args.har.resolve() or args.output.exists():
        raise ValueError("HEF output must be a new file distinct from the source HAR")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    runner = ClientRunner(har=str(args.har))
    if runner.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Compilation requires a quantized HAR, got {runner.state}")
    if args.extra_model_script is not None:
        script = args.extra_model_script.read_text(encoding="utf-8")
        runner.load_model_script(script)
        if runner.state != States.QUANTIZED_MODEL:
            raise RuntimeError(f"Model script changed the state to {runner.state}")
        print("COMPILE MODEL SCRIPT", repr(script), flush=True)
    hef = runner.compile()
    if runner.state != States.COMPILED_MODEL or not isinstance(hef, bytes) or not hef:
        raise RuntimeError(f"Compilation did not produce a nonempty HEF: {runner.state}")
    with args.output.open("xb") as output:
        output.write(hef)
    if args.output.stat().st_size != len(hef):
        raise RuntimeError("Saved HEF size does not match compiler output")
    print("HEF SAVED", args.output, "BYTES", len(hef), flush=True)


if __name__ == "__main__":
    main()
