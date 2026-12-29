#!/usr/bin/env python3
"""Export the FoundationFlow neural subgraphs to ONNX for the ONNX Runtime hybrid prototype.

Offline diagnostic/export tool only. Produces:
  - encoder ONNX: DINOv3 backbone + context pyramid + matching pyramid (fixed input size);
  - update-block ONNX: ConvGRU update block with dynamic spatial dimensions;
  - mask-head ONNX: convex-upsample mask head with dynamic spatial dimensions.

The decoder loop, correlation lookup, depth sampling, rigid-prior solver, convex upsampling,
and camera-motion fusion stay in C++ (see apps/ff_hybrid_demo.cpp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, image1, image2):
        with torch.inference_mode():
            feats = self.net.backbone.forward_pair(image1, image2)
            frame1 = {layer: pair[0] for layer, pair in feats.backbone_features.items()}
            ctx = self.net.motion_head.context_encoder(frame1)
        outputs = list(ctx)
        for f1, f2 in feats.matching_pyramid:
            outputs.extend([f1, f2])
        return tuple(outputs)


class UpdateBlock(torch.nn.Module):
    def __init__(self, update_block):
        super().__init__()
        self.ub = update_block

    def forward(self, net, inp, correlation, flow, depth_residual, rigid_prior):
        with torch.inference_mode():
            net2, delta = self.ub(net, inp, correlation, flow, depth_residual, rigid_prior)
        return net2, delta


class MaskHead(torch.nn.Module):
    def __init__(self, update_block):
        super().__init__()
        self.mask = update_block.mask

    def forward(self, net):
        with torch.inference_mode():
            return self.mask(net)


ENCODER_OUTPUT_NAMES = ["context_scale0", "context_scale1", "context_scale2", "context_scale3"]
for _scale in range(4):
    ENCODER_OUTPUT_NAMES.extend([f"matching_scale{_scale}_f1", f"matching_scale{_scale}_f2"])


def export_encoder(model, out_path: Path, height: int, width: int, opset: int) -> None:
    image1 = torch.zeros(1, 3, height, width)
    image2 = torch.zeros(1, 3, height, width)
    torch.onnx.export(
        Encoder(model).eval(),
        (image1, image2),
        str(out_path),
        opset_version=opset,
        input_names=["image1", "image2"],
        output_names=ENCODER_OUTPUT_NAMES,
        do_constant_folding=True,
    )


def export_update_and_mask(model, update_path: Path, mask_path: Path, opset: int) -> None:
    update_block = model.motion_head.update_block.eval()
    # Dynamic spatial dimensions; values chosen at an actual scale shape.
    height, width = 44, 80
    net = torch.zeros(1, 256, height, width)
    inp = torch.zeros(1, 768, height, width)
    correlation = torch.zeros(1, 162, height, width)
    flow = torch.zeros(1, height, width, 3)
    depth_residual = torch.zeros(1, height, width, 1)
    rigid_prior = torch.zeros(1, height, width, 9)
    torch.onnx.export(
        UpdateBlock(update_block).eval(),
        (net, inp, correlation, flow, depth_residual, rigid_prior),
        str(update_path),
        opset_version=opset,
        input_names=["net", "inp", "correlation", "flow", "depth_residual", "rigid_prior"],
        output_names=["next_net", "delta"],
        dynamic_axes={
            "net": {2: "height", 3: "width"},
            "inp": {2: "height", 3: "width"},
            "correlation": {2: "height", 3: "width"},
            "flow": {1: "height", 2: "width"},
            "depth_residual": {1: "height", 2: "width"},
            "rigid_prior": {1: "height", 2: "width"},
            "next_net": {2: "height", 3: "width"},
            "delta": {1: "height", 2: "width"},
        },
        do_constant_folding=True,
    )
    torch.onnx.export(
        MaskHead(update_block).eval(),
        (net,),
        str(mask_path),
        opset_version=opset,
        input_names=["net"],
        output_names=["mask"],
        dynamic_axes={"net": {2: "height", 3: "width"}, "mask": {2: "height", 3: "width"}},
        do_constant_folding=True,
    )


def verify_encoder(encoder_path: Path, fixture_dir: Path, available_providers: list[str] | None = None) -> dict:
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if available_providers:
        providers = [p for p in available_providers if p in ort.get_available_providers()] or providers
    session = ort.InferenceSession(str(encoder_path), providers=providers)
    image1 = np.load(fixture_dir / "prepared_image1.npy")
    image2 = np.load(fixture_dir / "prepared_image2.npy")
    outputs = session.run(ENCODER_OUTPUT_NAMES, {"image1": image1, "image2": image2})
    report = {"providers": session.get_providers(), "outputs": {}}
    for name, array in zip(ENCODER_OUTPUT_NAMES, outputs):
        ref_path = fixture_dir / f"{name}.npy"
        if not ref_path.exists():
            continue
        reference = np.load(ref_path)
        diff = np.abs(array - reference)
        report["outputs"][name] = {
            "shape": list(array.shape),
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
        }
    return report


def main() -> int:
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-dir", type=Path, default=repo_root.parent / "FoundationFlow")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root.parent / "FoundationFlow" / "checkpoints" / "foundationflow" / "foundationflow_v1.pth",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the three ONNX files")
    parser.add_argument("--height", type=int, default=352, help="demo input height (multiple of 16)")
    parser.add_argument("--width", type=int, default=640, help="demo input width (multiple of 16)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify-fixture", type=Path, default=None, help="optional fixture dir for encoder parity")
    parser.add_argument("--manifest", type=Path, default=None, help="optional JSON manifest path")
    args = parser.parse_args()

    if args.height <= 0 or args.width <= 0 or args.height % 16 or args.width % 16:
        parser.error("--height and --width must be positive multiples of 16")
    upstream = args.upstream_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    if not (upstream / "foundationflow" / "model" / "factory.py").is_file():
        parser.error(f"--upstream-dir does not look like FoundationFlow: {upstream}")
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(upstream))
    from foundationflow.model.factory import load_foundationflow_model  # type: ignore[import-not-found]

    t0 = time.time()
    model, config = load_foundationflow_model(checkpoint, device="cpu", precision="fp32", compile=False)
    print(f"loaded model in {time.time() - t0:.2f}s iterations={config['iterations']}", flush=True)

    encoder_path = args.out_dir / "ff_encoder.onnx"
    update_path = args.out_dir / "ff_update_block.onnx"
    mask_path = args.out_dir / "ff_mask_head.onnx"
    t0 = time.time()
    export_encoder(model, encoder_path, args.height, args.width, args.opset)
    print(f"wrote {encoder_path} ({time.time() - t0:.2f}s, {encoder_path.stat().st_size} bytes)", flush=True)
    t0 = time.time()
    export_update_and_mask(model, update_path, mask_path, args.opset)
    print(
        f"wrote {update_path} ({update_path.stat().st_size} bytes) and {mask_path} "
        f"({mask_path.stat().st_size} bytes) in {time.time() - t0:.2f}s",
        flush=True,
    )
    manifest = {
        "format": "foundationflow.hybrid_onnx.v1",
        "upstream": {"commit": _git_head(upstream)},
        "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "input": {"height": args.height, "width": args.width, "opset": args.opset},
        "files": {
            "encoder": {"path": str(encoder_path), "size": encoder_path.stat().st_size,
                        "sha256": sha256_file(encoder_path), "outputs": ENCODER_OUTPUT_NAMES},
            "update_block": {"path": str(update_path), "size": update_path.stat().st_size,
                             "sha256": sha256_file(update_path),
                             "inputs": ["net", "inp", "correlation", "flow", "depth_residual", "rigid_prior"],
                             "outputs": ["next_net", "delta"]},
            "mask_head": {"path": str(mask_path), "size": mask_path.stat().st_size,
                          "sha256": sha256_file(mask_path), "inputs": ["net"], "outputs": ["mask"]},
        },
    }
    if args.verify_fixture is not None:
        manifest["encoder_fixture_parity"] = verify_encoder(encoder_path, args.verify_fixture)
        print(json.dumps(manifest["encoder_fixture_parity"], indent=2), flush=True)
    manifest_path = args.manifest if args.manifest is not None else args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)
    return 0


def _git_head(repo: Path) -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, text=True, capture_output=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
