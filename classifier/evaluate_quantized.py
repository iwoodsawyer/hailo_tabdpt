import argparse
from collections import Counter
import json
from pathlib import Path
import resource

import numpy as np
import onnx
import onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_client.exposed_definitions import States


def main():
    parser = argparse.ArgumentParser(description="Evaluate quantized TabDPT on held-out classification tasks.")
    parser.add_argument("har", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory-limit-gib", type=int, default=7)
    parser.add_argument("--classes", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() in {
        args.har.resolve(), args.onnx.resolve(), args.evaluation.resolve(), args.baseline.resolve(),
    }:
        raise ValueError("Evaluation report must be a new file distinct from its inputs")
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be positive")
    if not 2 <= args.classes <= 16:
        parser.error("--classes must be in [2,16]")
    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    runner = ClientRunner(har=str(args.har))
    if runner.state != States.QUANTIZED_MODEL:
        raise ValueError(f"Expected quantized HAR, got {runner.state}")
    hn = runner.get_hn_dict()
    inputs = {name: layer for name, layer in hn["layers"].items()
              if layer["type"] == "input_layer"}
    with np.load(args.evaluation, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    expected_shapes = {"context_x": (128, 1, 16, 5), "context_y": (128, 1, 16, 1),
                       "target_x": (128, 1, 3, 5)}
    supplied = {}
    for name, layer in inputs.items():
        aliases = layer["original_names"]
        if len(aliases) != 1 or aliases[0] not in expected_shapes:
            raise ValueError(f"Unexpected input aliases: {name}: {aliases}")
        values = data[aliases[0]]
        if (values.shape != expected_shapes[aliases[0]] or values.dtype != np.float32
                or not np.isfinite(values).all() or np.max(np.abs(values)) > 10000):
            raise ValueError(f"Invalid evaluation input {aliases[0]}")
        if list(values.shape[1:]) != layer["output_shapes"][0][1:]:
            raise ValueError(f"Evaluation layout does not match HAR: {name}")
        supplied[name] = values
    if set(layer["original_names"][0] for layer in inputs.values()) != set(expected_shapes):
        raise ValueError("HAR inputs do not match evaluation inputs")
    context_labels = data["context_y"]
    if (not np.equal(context_labels, np.rint(context_labels)).all()
            or np.any(context_labels < 0) or np.any(context_labels >= args.classes)):
        raise ValueError("Evaluation context labels must be valid integer class IDs")
    targets = data["target_y"]
    expected = np.load(args.baseline, allow_pickle=False)
    if (targets.shape != (128, 3) or not np.isfinite(targets).all()
            or not np.equal(targets, np.rint(targets)).all()
            or np.any(targets < 0) or np.any(targets >= args.classes)):
        raise ValueError("Invalid held-out query labels")
    if (expected.shape != (128, 3, args.classes) or not np.isfinite(expected).all()
            or np.any(expected < 0) or np.any(expected > 1)):
        raise ValueError("Invalid baseline probabilities")
    np.testing.assert_allclose(expected.sum(-1), 1, rtol=1e-4, atol=1e-4)

    graph = onnx.load(str(args.onnx), load_external_data=False).graph
    producers = {name: node.name for node in graph.node for name in node.output}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.onnx), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    outputs = [value.name for value in session.get_outputs()]
    if outputs != ["logits", "probabilities"]:
        raise ValueError(f"Unexpected ONNX outputs: {outputs}")
    if any(value.shape != [1, 3, args.classes] for value in session.get_outputs()):
        raise ValueError("ONNX output shapes do not match the class count")
    for index in range(128):
        onnx_inputs = {name: data[name][index] for name in expected_shapes}
        baseline = session.run(["probabilities"], onnx_inputs)[0]
        np.testing.assert_allclose(baseline[0], expected[index], rtol=1e-4, atol=1e-5)
    indices = []
    for name in hn["net_params"]["output_layers_order"]:
        aliases = hn["layers"][name]["original_names"]
        matches = [i for i, value in enumerate(outputs)
                   if producers[value] in aliases or value in aliases]
        if len(matches) != 1:
            raise ValueError(f"Cannot map output {name}: {aliases}")
        indices.append(matches[0])
    if sorted(indices) != [0, 1]:
        raise ValueError(f"Unexpected output mapping: {indices}")
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        actual = runner.infer(context, supplied, batch_size=1)
    if len(actual) != 2:
        raise ValueError(f"Unexpected number of outputs: {len(actual)}")
    mapped = {outputs[index]: np.asarray(value).reshape(128, 3, args.classes)
              for value, index in zip(actual, indices, strict=True)}
    if not all(np.isfinite(value).all() for value in mapped.values()):
        raise ValueError("Non-finite quantized outputs")
    probs = mapped["probabilities"]
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Quantized probabilities are outside [0,1]")
    error = probs.astype(np.float64) - expected
    precision = Counter(
        layer["quantization_params"]["precision_mode"]
        for layer in hn["layers"].values()
        if "precision_mode" in layer.get("quantization_params", {})
    )
    report = {
        "har": str(args.har),
        "context": "SDK_QUANTIZED",
        "held_out_tasks": 128,
        "baseline_accuracy": float(np.mean(expected.argmax(-1) == targets)),
        "quantized_accuracy": float(np.mean(probs.argmax(-1) == targets)),
        "prediction_agreement": float(np.mean(probs.argmax(-1) == expected.argmax(-1))),
        "probability_mae": float(np.mean(np.abs(error))),
        "probability_max_abs_error": float(np.max(np.abs(error))),
        "maximum_probability_sum_error": float(np.max(np.abs(probs.sum(-1) - 1))),
        "hn_precision_mode_counts": dict(precision),
        "limitation": "Repeated held-out benchmark rows; not hardware or deployment validation.",
    }
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
