#!/usr/bin/env python3
"""Export a Depth Anything V2 metric Hugging Face checkpoint to ONNX.

Produces the input `pixel_values` [batch,3,H,W] -> output `predicted_depth` [batch,H,W]
contract used by the C++ runtime. Spatial dimensions are fixed to --image-height/--image-width
(default 518x518); batch is dynamic. Model weights are downloaded by Hugging Face unless a
local path is supplied via --model-id/--model-dir; nothing is downloaded by this repository
at C++ runtime.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        help="Hugging Face model id or local model directory",
    )
    parser.add_argument("--output", type=Path, default=Path("depth_anything_v2.onnx"))
    parser.add_argument("--image-height", type=int, default=518)
    parser.add_argument("--image-width", type=int, default=518)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--test", action="store_true", help="Validate with onnxruntime if available")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForDepthEstimation

    print(f"Loading {args.model_id}")
    model = AutoModelForDepthEstimation.from_pretrained(args.model_id)
    model.eval()
    dummy = torch.randn(1, 3, args.image_height, args.image_width, dtype=torch.float32)
    with torch.no_grad():
        output = model(dummy).predicted_depth
    print(f"PyTorch output shape: {list(output.shape)}")
    if output.shape[-2:] != (args.image_height, args.image_width):
        print(f"error: output spatial shape {list(output.shape)} is resized; export a direct-output model")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(args.output),
            export_params=True,
            dynamo=False,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "predicted_depth": {0: "batch_size"},
            },
        )
    print(f"exported {args.output} ({args.output.stat().st_size} bytes)")
    print(f"sha256: {sha256_file(args.output)}")

    try:
        import onnx

        onnx.checker.check_model(onnx.load(str(args.output)))
        print("ONNX checker passed")
    except ImportError:
        print("onnx package not installed; skipped checker")
    if args.test:
        try:
            import numpy as np
            import onnxruntime as ort

            session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
            names = [item.name for item in session.get_inputs()]
            outputs = session.run(None, {names[0]: dummy.numpy()})
            depth = outputs[0]
            print(f"onnxruntime test OK: input {names[0]} output shape {depth.shape} range "
                  f"[{float(np.min(depth)):.6f}, {float(np.max(depth)):.6f}]")
        except ImportError:
            print("onnxruntime package not installed; skipped --test run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
