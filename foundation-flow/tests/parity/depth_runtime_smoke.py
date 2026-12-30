#!/usr/bin/env python3
"""Smoke-test runtime-switchable depth backends using tiny synthetic ONNX models.

Requires Python packages numpy, opencv-python (cv2), and onnx. It does not download weights or
make any network requests. The synthetic models output a known constant depth/disparity, so the
test can verify runtime backend selection, preprocessing geometry, focal/disparity scaling, and
the integration with ff_demo / ff_batch without gated model weights.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_constant_depth_model(path: Path, input_names: list[str], input_shape: list[int],
                              output_name: str, output_shape: list[int], value: float) -> None:
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, input_shape) for name in input_names]
    output = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, output_shape)
    nodes = []
    scalars = []
    for index, name in enumerate(input_names):
        mean_name = f"mean_{index}"
        nodes.append(helper.make_node("ReduceMean", [name], [mean_name], axes=[0, 1, 2, 3], keepdims=0))
        scalars.append(mean_name)
    if len(scalars) == 1:
        total = scalars[0]
    else:
        total = "sum_inputs"
        nodes.append(helper.make_node("Add", scalars[:2], [total]))
    nodes.append(helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(
        np.array(0.0, dtype=np.float32))))
    nodes.append(helper.make_node("Mul", [total, "zero"], ["zeroed"]))
    nodes.append(helper.make_node("Constant", [], ["value"], value=numpy_helper.from_array(
        np.array(value, dtype=np.float32))))
    nodes.append(helper.make_node("Add", ["zeroed", "value"], ["shifted"]))
    nodes.append(helper.make_node("Constant", [], ["out_shape"], value=numpy_helper.from_array(
        np.array(output_shape, dtype=np.int64))))
    nodes.append(helper.make_node("Expand", ["shifted", "out_shape"], [output_name]))
    graph = helper.make_graph(nodes, "constant_depth", inputs, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def run(command: list[str], log_path: Path | None = None) -> str:
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError as error:
        raise RuntimeError(f"command could not start: {' '.join(command)}: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n"
                           f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    if log_path is not None:
        log_path.write_text(result.stdout + result.stderr)
    return result.stdout


def check_scene_flow_outputs(out_dir: Path, height: int, width: int) -> None:
    expected = {
        "flow2d": (height, width, 2),
        "inverse_depth_change": (height, width),
        "flow3d": (height, width, 3),
        "depth2": (height, width),
    }
    for name, shape in expected.items():
        array = np.load(out_dir / f"{name}.npy")
        if array.shape != shape:
            raise AssertionError(f"{out_dir}/{name}: shape {array.shape} != {shape}")
        if not np.isfinite(array).all():
            raise AssertionError(f"{out_dir}/{name}: non-finite values")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ff-demo", type=Path, required=True)
    parser.add_argument("--ff-batch", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--depth-device", default="cpu")
    args = parser.parse_args()

    args.ff_demo = args.ff_demo.resolve()
    args.ff_batch = args.ff_batch.resolve()
    args.weights = args.weights.resolve()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    height, width = 64, 96
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            image[y, x] = (int(x * 2 % 256), int(y * 4 % 256), int((x + y) % 256))
    for name in ["image1.png", "image2.png", "right1.png", "right2.png"]:
        cv2.imwrite(str(workdir / name), image)
    intrinsics = np.array([[100.0, 0.0, width / 2.0], [0.0, 100.0, height / 2.0],
                           [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(workdir / "intrinsics.txt", intrinsics, fmt="%.8f")

    make_constant_depth_model(workdir / "da2.onnx", ["pixel_values"], [1, 3, 112, 112],
                              "predicted_depth", [1, 7, 7], 2.5)
    make_constant_depth_model(workdir / "da3.onnx", ["image"], [1, 3, 112, 112],
                              "depth", [1, 7, 7], 3.0)
    make_constant_depth_model(workdir / "fs.onnx", ["left", "right"], [1, 3, 112, 112],
                              "disp", [1, 7, 7], 10.0)

    common = [
        str(args.ff_demo), "--weights", str(args.weights),
        "--image1", str(workdir / "image1.png"), "--image2", str(workdir / "image2.png"),
        "--intrinsics", str(workdir / "intrinsics.txt"), "--device", "cpu", "--repeats", "1",
        "--depth-device", args.depth_device,
    ]
    expectations = {
        "da2": (str(workdir / "da2.onnx"), []),
        "da3": (str(workdir / "da3.onnx"), []),
        "foundationstereo": (str(workdir / "fs.onnx"), [
            "--right1", str(workdir / "right1.png"), "--right2", str(workdir / "right2.png"),
            "--baseline-m", "0.12",
        ]),
    }
    expected_depth = {
        "da2": 2.5,
        "da3": (0.5 * (100.0 * 112.0 / width + 100.0 * 112.0 / height) / 300.0) * 3.0,
        "foundationstereo": (100.0 * 112.0 / width) * 0.12 / 10.0,
    }
    for backend, (model_path, extra) in expectations.items():
        out_dir = workdir / f"out_{backend}"
        depth_dir = workdir / f"depth_{backend}"
        run(common + [
            "--depth-backend", backend, "--depth-model", model_path,
            "--out-dir", str(out_dir), "--save-depth-out", str(depth_dir),
        ] + extra)
        check_scene_flow_outputs(out_dir, height, width)
        depth1 = np.load(depth_dir / "depth1.npy")
        depth2 = np.load(depth_dir / "depth2.npy")
        if depth1.shape != (height, width) or depth2.shape != (height, width):
            raise AssertionError(f"{backend}: unexpected depth shape {depth1.shape}")
        mean_depth = float(depth1.mean())
        if abs(mean_depth - expected_depth[backend]) > 1.0e-3:
            raise AssertionError(f"{backend}: mean depth {mean_depth} != {expected_depth[backend]}")

    # Batch runtime switching: DA3 ignores depth columns, FoundationStereo uses right1/right2.
    jobs_da3 = workdir / "jobs_da3.tsv"
    jobs_da3.write_text(
        f"da3/pair_0000 {workdir}/image1.png {workdir}/image2.png - - {workdir}/intrinsics.txt 2.0\n")
    batch_da3 = workdir / "batch_da3"
    stdout = run([
        str(args.ff_batch), "--weights", str(args.weights), "--jobs", str(jobs_da3),
        "--out-root", str(batch_da3), "--device", "cpu",
        "--depth-backend", "da3", "--depth-model", str(workdir / "da3.onnx"),
        "--depth-device", args.depth_device,
        "--log", str(workdir / "batch_da3.log"),
    ])
    if "JOB da3/pair_0000 inference_ms" not in stdout or "DEPTH da3/pair_0000 depth_ms" not in stdout:
        raise AssertionError("ff_batch DA3 output missing timing lines")
    check_scene_flow_outputs(batch_da3 / "da3" / "pair_0000", height, width)

    jobs_fs = workdir / "jobs_fs.tsv"
    jobs_fs.write_text(
        f"fs/pair_0000 {workdir}/image1.png {workdir}/image2.png - - {workdir}/intrinsics.txt 2.0 "
        f"{workdir}/right1.png {workdir}/right2.png\n")
    batch_fs = workdir / "batch_fs"
    run([
        str(args.ff_batch), "--weights", str(args.weights), "--jobs", str(jobs_fs),
        "--out-root", str(batch_fs), "--device", "cpu",
        "--depth-backend", "foundationstereo", "--depth-model", str(workdir / "fs.onnx"),
        "--depth-device", args.depth_device, "--baseline-m", "0.12",
    ])
    check_scene_flow_outputs(batch_fs / "fs" / "pair_0000", height, width)

    print("PASS: runtime depth backends switched across da2, da3, foundationstereo (ff_demo/ff_batch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
