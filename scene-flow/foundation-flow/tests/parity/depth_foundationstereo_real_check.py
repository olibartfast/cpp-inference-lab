#!/usr/bin/env python3
"""Optional real-model check for the runtime FoundationStereo backend.

Compares a C++ stereo depth map (written by ff_demo --depth-backend foundationstereo
--save-depth-out) against an ONNX Runtime Python reference using the same fixed input resize,
disparity-to-depth conversion, and linear resize-back contract. Requires numpy, opencv-python,
and onnxruntime (onnxruntime-gpu for --provider cuda). Does not download models or use the
network.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def make_input(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--cpp-depth", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--baseline-m", type=float, required=True)
    parser.add_argument("--min-disparity", type=float, default=0.5)
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-abs-diff", type=float, default=0.01)
    args = parser.parse_args()

    left = cv2.imread(str(args.left), cv2.IMREAD_COLOR)
    right = cv2.imread(str(args.right), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise SystemExit("failed to read left/right stereo images")
    if left.shape != right.shape:
        raise SystemExit(f"left/right size mismatch: {left.shape} vs {right.shape}")
    height, width = left.shape[:2]

    providers = ["CPUExecutionProvider"]
    if args.provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(str(args.model), providers=providers)
    inputs = session.get_inputs()
    if len(inputs) < 2:
        raise SystemExit(f"expected two stereo inputs, got {len(inputs)}")
    input_shape = inputs[0].shape
    if not all(isinstance(v, int) and v > 0 for v in input_shape[1:4]):
        raise SystemExit(f"model input must have fixed channel/spatial dimensions: {input_shape}")
    input_height, input_width = int(input_shape[2]), int(input_shape[3])
    if tuple(inputs[1].shape[1:4]) != (3, input_height, input_width):
        raise SystemExit(f"right input shape mismatch: {inputs[1].shape}")

    left_tensor = make_input(left, input_width, input_height)
    right_tensor = make_input(right, input_width, input_height)
    names = [item.name for item in inputs]
    feeds = {}
    for name in names:
        lowered = name.lower()
        if "left" in lowered:
            feeds[name] = left_tensor
        elif "right" in lowered:
            feeds[name] = right_tensor
    if len(feeds) != 2:
        feeds = {names[0]: left_tensor, names[1]: right_tensor}

    disp = session.run(None, feeds)[0].squeeze().astype(np.float32)
    if disp.shape != (input_height, input_width):
        raise SystemExit(f"unexpected disparity shape {disp.shape}")
    intrinsic_matrix = np.loadtxt(args.intrinsics).reshape(3, 3)
    fx_model = float(intrinsic_matrix[0, 0]) * input_width / width
    depth_model = np.zeros_like(disp, dtype=np.float32)
    valid = np.isfinite(disp) & (disp > args.min_disparity)
    depth_model[valid] = (fx_model * args.baseline_m / disp[valid]).astype(np.float32)
    depth_model[~np.isfinite(depth_model) | (depth_model <= 0.0)] = 0.0
    reference = cv2.resize(depth_model, (width, height), interpolation=cv2.INTER_LINEAR)
    reference = np.where(np.isfinite(reference) & (reference > 0.0), reference, 0.0).astype(np.float32)

    cpp = np.load(args.cpp_depth).astype(np.float32)
    if cpp.shape != reference.shape:
        raise SystemExit(f"C++ depth shape {cpp.shape} != reference shape {reference.shape}")
    diff = np.abs(cpp - reference)
    ref_nonzero = reference > 0.0
    cpp_nonzero = cpp > 0.0
    summary = {
        "backend": "foundationstereo",
        "model": args.model.name,
        "providers": session.get_providers(),
        "cuda_requested": args.provider == "cuda",
        "input_size": [input_width, input_height],
        "image_size": [width, height],
        "baseline_m": args.baseline_m,
        "min_disparity_px": args.min_disparity,
        "fx_model_px": fx_model,
        "disparity_range_px": [float(disp.min()), float(disp.max())],
        "reference_range_m": [float(reference.min()), float(reference.max())],
        "cpp_range_m": [float(cpp.min()), float(cpp.max())],
        "depth_nonzero_mismatch_pixels": int(np.count_nonzero(ref_nonzero != cpp_nonzero)),
        "max_abs_diff_m": float(diff.max()),
        "mean_abs_diff_m": float(diff.mean()),
        "max_abs_diff_limit_m": args.max_abs_diff,
    }
    print(json.dumps(summary, indent=2))
    if not (np.isfinite(cpp).all() and np.isfinite(reference).all()):
        raise SystemExit("non-finite depth values")
    if float(diff.max()) > args.max_abs_diff:
        raise SystemExit(f"max abs diff {float(diff.max())} exceeds {args.max_abs_diff}")
    print("PASS: real FoundationStereo C++ runtime depth matches Python ONNX Runtime reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
