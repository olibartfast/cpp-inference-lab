#!/usr/bin/env python3
"""Export the NVlabs/FoundationStereo 23-51-11 checkpoint to fixed-shape ONNX.

Requires an upstream FoundationStereo checkout with its dependencies installed, plus a local
checkpoint. Weights are not downloaded by this script. The official checkpoint SHA-256 is
verified before loading with ``weights_only=False``.

The defaults mirror the upstream README ONNX export command (448x672, valid_iters=20, opset 16,
XFORMERS_DISABLED=1, single fixed-shape forward pass with test_mode=True and hiera=0). Upstream
wraps the traced forward pass in ``torch.amp.autocast`` so the default graph is mixed FP16/FP32;
pass ``--fp32`` to export a pure FP32 graph (needed by the native TensorRT 11 backend, whose
strongly typed builder has no kernel for the autocast graph's FP16 Conv3D on Ampere).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import sys
from pathlib import Path

EXPECTED_CHECKPOINT_SHA256 = "60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundationstereo", type=Path, required=True, help="NVlabs/FoundationStereo checkout")
    parser.add_argument(
        "--ckpt-dir",
        "--ckpt_dir",
        dest="ckpt_dir",
        type=Path,
        help="Directory with cfg.yaml and model_best_bp2.pth, or path to model_best_bp2.pth",
    )
    parser.add_argument(
        "--output",
        "--save-path",
        "--save_path",
        dest="output",
        type=Path,
        default=Path("foundation_stereo.onnx"),
    )
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument(
        "--valid-iters",
        "--valid_iters",
        dest="valid_iters",
        type=int,
        default=20,
        help="Flow-field update iterations baked into the graph (upstream README ONNX command uses 20)",
    )
    parser.add_argument("--opset", type=int, default=16)
    parser.add_argument("--device", default="cuda", choices=["cuda"])
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Disable upstream autocast during tracing and export a pure FP32 graph "
        "(required for the native TensorRT 11 backend)",
    )
    parser.add_argument("--skip-sha-check", action="store_true")
    args = parser.parse_args()

    repo = args.foundationstereo.resolve()
    ckpt_arg = args.ckpt_dir or repo / "pretrained_models" / "23-51-11"
    if ckpt_arg.is_file():
        ckpt_path = ckpt_arg
        ckpt_dir = ckpt_arg.parent
    else:
        ckpt_dir = ckpt_arg
        ckpt_path = ckpt_dir / "model_best_bp2.pth"
    cfg_path = ckpt_dir / "cfg.yaml"
    if not (repo / "core" / "foundation_stereo.py").is_file():
        print(f"error: not a FoundationStereo checkout: {repo}", file=sys.stderr)
        return 1
    if not ckpt_path.is_file() or not cfg_path.is_file():
        print(f"error: checkpoint files not found in {ckpt_dir}", file=sys.stderr)
        return 1
    actual_sha = sha256_file(ckpt_path)
    print(f"checkpoint sha256: {actual_sha}")
    if not args.skip_sha_check and actual_sha != EXPECTED_CHECKPOINT_SHA256:
        print(f"error: expected checkpoint SHA-256 {EXPECTED_CHECKPOINT_SHA256}", file=sys.stderr)
        return 1

    # Match the upstream README ONNX command: XFORMERS_DISABLED=1 is required.
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(repo))

    import torch
    from omegaconf import OmegaConf

    # Allow torch.hub.load from a fresh cache without interactive trust prompts on PyTorch 2.x.
    real_hub_load = torch.hub.load

    def hub_load(repository, model, *hub_args, **hub_kwargs):
        hub_kwargs.setdefault("trust_repo", True)
        return real_hub_load(repository, model, *hub_args, **hub_kwargs)

    torch.hub.load = hub_load
    from core.foundation_stereo import FoundationStereo

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA is required for the upstream FoundationStereo export", file=sys.stderr)
        return 1

    cfg = OmegaConf.load(cfg_path)
    cfg["vit_size"] = cfg.get("vit_size", "vitl")
    cfg["valid_iters"] = args.valid_iters
    cfg["hiera"] = 0
    if args.fp32:
        # Both the outer export wrapper and FoundationStereo.forward's internal autocast
        # contexts would otherwise record FP16 casts and Conv3D nodes.
        cfg["mixed_precision"] = False

    use_autocast = not args.fp32

    class FoundationStereoOnnx(FoundationStereo):
        @torch.no_grad()
        def forward(self, left, right):
            with torch.amp.autocast("cuda", enabled=use_autocast):
                return FoundationStereo.forward(self, left, right, iters=self.args.valid_iters, test_mode=True)

    model = FoundationStereoOnnx(cfg)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device).eval()

    left = torch.randn(1, 3, args.height, args.width, device=device, dtype=torch.float32)
    right = torch.randn(1, 3, args.height, args.width, device=device, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.autograd.set_grad_enabled(False)
    export_kwargs = {
        "opset_version": args.opset,
        "input_names": ["left", "right"],
        "output_names": ["disp"],
        "dynamic_axes": {"left": {0: "batch_size"}, "right": {0: "batch_size"}, "disp": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, (left, right), str(args.output), **export_kwargs)
    print(f"exported {args.output} ({args.output.stat().st_size} bytes)")
    print(f"exporter sha256: {sha256_file(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
