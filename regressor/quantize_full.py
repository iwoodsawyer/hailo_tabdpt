import argparse
import resource
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner
from hailo_sdk_client.exposed_definitions import States


parser = argparse.ArgumentParser()
parser.add_argument("har", type=Path)
parser.add_argument("calibration", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--batch-size", type=int, default=1)
parser.add_argument("--optimization-level", type=int, choices=(0, 1, 2), default=0,
                    help="Quantization optimization level (default 0)")
parser.add_argument("--memory-limit-gib", type=int, default=7)
parser.add_argument("--classification-classes", type=int,
                    help="Validate integer context labels for a classifier with this class count")
parser.add_argument("--classification-context-classes", type=int,
                    help="Validate context labels for a split classifier block without a class output")
parser.add_argument("--extra-model-script", type=Path,
                    help="Model-script commands appended verbatim, e.g. DFC-recommended matmul force ranges")
args = parser.parse_args()
if args.output.resolve() == args.har.resolve() or args.output.exists():
    raise ValueError("Quantized output must be a new file distinct from the source HAR")
if args.batch_size < 1:
    parser.error("--batch-size must be positive")
if args.memory_limit_gib < 1:
    parser.error("--memory-limit-gib must be positive")
if args.classification_classes is not None and args.classification_context_classes is not None:
    parser.error("Choose only one classification label validation option")
label_classes = (args.classification_classes if args.classification_classes is not None
                 else args.classification_context_classes)
if label_classes is not None and not 2 <= label_classes <= 16:
    parser.error("Classification class count must be between 2 and 16")
memory_limit = args.memory_limit_gib * 1024**3
resource.setrlimit(resource.RLIMIT_DATA, (memory_limit, memory_limit))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
runner = ClientRunner(har=str(args.har))
inputs = {name: layer for name, layer in runner.get_hn_dict()["layers"].items()
          if layer["type"] == "input_layer"}
with np.load(args.calibration, allow_pickle=False) as archive:
    calibration = {name: archive[name] for name in archive.files}
if set(calibration) != set(inputs):
    raise ValueError("Calibration input names do not match the HAR")
for name, layer in inputs.items():
    values = calibration[name]
    expected = (1024, *layer["output_shapes"][0][1:])
    if values.shape != expected or values.dtype != np.float32:
        raise ValueError(f"Invalid calibration tensor {name}: {values.shape}, {values.dtype}")
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 10000:
        raise ValueError(f"Out-of-contract calibration values: {name}")
if label_classes is not None:
    label_inputs = [name for name, layer in inputs.items()
                    if "context_y" in layer["original_names"]]
    if len(label_inputs) != 1:
        raise ValueError(f"Cannot identify classifier context_y input: {label_inputs}")
    if args.classification_classes is not None:
        class_outputs = [layer for layer in runner.get_hn_dict()["layers"].values()
                         if layer["type"] == "output_layer"
                         and "probabilities" in layer["original_names"]]
        if (len(class_outputs) != 1
                or class_outputs[0]["output_shapes"][0][-1] != label_classes):
            raise ValueError("Classifier class count does not match HAR probability output")
    labels = calibration[label_inputs[0]]
    if (not np.equal(labels, np.rint(labels)).all() or np.any(labels < 0)
            or np.any(labels >= label_classes)):
        raise ValueError("Classifier calibration labels must be integral and within class range")
script = f"""
model_optimization_config(calibration, batch_size={args.batch_size}, calibset_size=1024)
model_optimization_flavor(optimization_level={args.optimization_level}, compression_level=0, batch_size={args.batch_size})
pre_quantization_optimization(ew_add_fusing, policy=disabled)
"""
if args.extra_model_script is not None:
    script += args.extra_model_script.read_text()
runner.load_model_script(script)
print("OPTIMIZING", args.har, "1024 real benchmark tasks",
      "optimization level", args.optimization_level, "batch size", args.batch_size, flush=True)
runner.optimize(calibration)
if runner.state != States.QUANTIZED_MODEL:
    raise RuntimeError(f"Optimization did not produce a quantized model: {runner.state}")
runner.save_har(str(args.output))
verified = ClientRunner(har=str(args.output))
if verified.state != States.QUANTIZED_MODEL:
    raise RuntimeError(f"Saved HAR is not quantized: {verified.state}")
print("QUANTIZED HAR", args.output, "STATE", verified.state, flush=True)
