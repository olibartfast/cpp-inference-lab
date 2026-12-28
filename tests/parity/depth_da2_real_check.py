#!/usr/bin/env python3
"""Optional real-model check for the runtime Depth Anything V2 metric backend.

Compares a C++ depth map (written by ff_demo --depth-backend da2 --save-depth-out) against an
ONNX Runtime Python reference using the same direct-resize preprocessing, ImageNet
normalization, and cubic resize-back contract. Requires numpy, opencv-python, and onnxruntime.
Does not download models or use the network.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cpp-depth", type=Path, required=True)
    parser.add_argument("--max-abs-diff", type=float, default=1.0e-3)
    args = parser.parse_args()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise SystemExit(f"failed to read image {args.image}")
    height, width = image.shape[:2]

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape
    input_height = input_shape[2] if isinstance(input_shape[2], int) and input_shape[2] > 0 else 518
    input_width = input_shape[3] if isinstance(input_shape[3], int) and input_shape[3] > 0 else 518

    resized = cv2.resize(image, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)

    raw = session.run(None, {input_name: tensor})[0].squeeze()
    if raw.shape != (input_height, input_width):
        raise SystemExit(f"unexpected model output shape {raw.shape}")
    reference = cv2.resize(raw.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    reference = np.where(np.isfinite(reference) & (reference > 0.0), reference, 0.0).astype(np.float32)

    cpp = np.load(args.cpp_depth).astype(np.float32)
    if cpp.shape != reference.shape:
        raise SystemExit(f"C++ depth shape {cpp.shape} != reference shape {reference.shape}")
    diff = np.abs(cpp - reference)
    summary = {
        "backend": "da2",
        "model": args.model.name,
        "input_name": input_name,
        "input_size": [input_width, input_height],
        "image_size": [width, height],
        "cuda": False,
        "reference_range_m": [float(reference.min()), float(reference.max())],
        "cpp_range_m": [float(cpp.min()), float(cpp.max())],
        "max_abs_diff_m": float(diff.max()),
        "mean_abs_diff_m": float(diff.mean()),
        "max_abs_diff_limit_m": args.max_abs_diff,
    }
    print(json.dumps(summary, indent=2))
    if not (np.isfinite(cpp).all() and np.isfinite(reference).all()):
        raise SystemExit("non-finite depth values")
    if float(diff.max()) > args.max_abs_diff:
        raise SystemExit(f"max abs diff {float(diff.max())} exceeds {args.max_abs_diff}")
    print("PASS: real Depth Anything V2 Metric C++ runtime depth matches Python ONNX Runtime reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
