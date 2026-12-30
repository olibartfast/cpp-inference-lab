#!/usr/bin/env python3
"""Optional real-model check for the runtime DA3Metric dense-depth backend.

Compares a C++ depth map (written by ff_demo --depth-backend da3 --save-depth-out) against an
ONNX Runtime Python reference using the same fixed-shape 504x504 preprocessing, DA3 metric
scaling, and linear resize-back contract. Requires numpy, opencv-python, and onnxruntime.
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
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--max-abs-diff", type=float, default=1.0e-3)
    args = parser.parse_args()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise SystemExit(f"failed to read image {args.image}")
    height, width = image.shape[:2]
    input_size = args.process_res
    resized = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: tensor})[0].squeeze()
    k = np.loadtxt(args.intrinsics)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    focal_model = 0.5 * (fx * input_size / width + fy * input_size / height)
    metric = raw.astype(np.float32) * (focal_model / 300.0)
    reference = cv2.resize(metric, (width, height), interpolation=cv2.INTER_LINEAR)
    reference = np.where(np.isfinite(reference) & (reference > 0.0), reference, 0.0).astype(np.float32)

    cpp = np.load(args.cpp_depth).astype(np.float32)
    if cpp.shape != reference.shape:
        raise SystemExit(f"C++ depth shape {cpp.shape} != reference shape {reference.shape}")
    diff = np.abs(cpp - reference)
    summary = {
        "backend": "da3",
        "model": args.model.name,
        "image_size": [width, height],
        "process_res": input_size,
        "focal_px_at_model_input": focal_model,
        "metric_scale": focal_model / 300.0,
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
    print("PASS: real DA3Metric C++ runtime depth matches Python ONNX Runtime reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
