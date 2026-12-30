#!/usr/bin/env python3
"""Generate pinned upstream FoundationFlow reference outputs for C++ parity checks.

This script is an OFFLINE tool. It imports a local checkout of upstream
nvidia-isaac/FoundationFlow and runs PyTorch to record:

  - prepared model inputs (normalized images, model-unit depths);
  - selected DINOv3 backbone features, matching pyramid, and context pyramid;
  - raw projective flow with camera-motion fusion disabled;
  - decoded final outputs (flow2d, inverse_depth_change, flow3d, depth2);
  - a manifest with upstream/checkpoint hashes, shapes, and settings.

The C++ verifier owns tolerances; this script only records reference values.
Requires the upstream environment (torch, numpy, opencv, upstream package) and
the gated foundationflow_v1.pth checkpoint. See reference/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info(repo: Path) -> dict[str, object]:
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                text=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "describe": run("describe", "--always", "--dirty"),
        "status_short": run("status", "--short"),
    }


def read_rgb(path: Path) -> np.ndarray:
    """Read BGR with OpenCV and return RGB, matching upstream scripts/run_demo.py."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image[..., ::-1].copy()


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_depth(path: Path, png_scale: float) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(path)
    return depth.astype(np.float32) / png_scale


def save_array(out_dir: Path, name: str, array: np.ndarray, manifest: dict[str, object]) -> None:
    value = np.ascontiguousarray(array, dtype=np.float32)
    np.save(out_dir / f"{name}.npy", value)
    manifest["arrays"][name] = {
        "file": f"{name}.npy",
        "shape": list(value.shape),
        "dtype": "float32",
        "min": float(np.nanmin(value)) if value.size else None,
        "max": float(np.nanmax(value)) if value.size else None,
        "mean": float(np.nanmean(value)) if value.size else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    upstream_default = repo_root.parent / "FoundationFlow"
    parser.add_argument("--upstream-dir", type=Path, default=upstream_default, help="local nvidia-isaac/FoundationFlow checkout")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root / "checkpoints" / "foundationflow" / "foundationflow_v1.pth",
    )
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--image2", type=Path, required=True)
    parser.add_argument("--depth1", type=Path, required=True)
    parser.add_argument("--depth2", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True, help="3x3 K text file or .npy")
    parser.add_argument("--depth-png-scale", type=float, default=1000.0, help="PNG depth units per metre")
    parser.add_argument("--depth-scale", type=float, default=2.0, help="model depth units per metre")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--skip-stages", action="store_true", help="save only final and raw model outputs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    upstream_dir = args.upstream_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    if not (upstream_dir / "foundationflow" / "api.py").is_file():
        parser.error(f"--upstream-dir does not look like FoundationFlow: {upstream_dir}")
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        parser.error(f"--out-dir is not empty (use --overwrite): {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Import the pinned upstream package, not any other installed foundationflow.
    sys.path.insert(0, str(upstream_dir))
    from foundationflow import FoundationFlow  # type: ignore[import-not-found]
    from foundationflow.api import _as_depth_batch, _as_image_batch, _as_intrinsics_batch  # type: ignore[import-not-found]
    from foundationflow.model.motion.direct_head import inference_autocast  # type: ignore[import-not-found]
    from foundationflow.utils.image_ops import prepare_images_and_depths  # type: ignore[import-not-found]

    rgb1 = read_rgb(args.image1)
    rgb2 = read_rgb(args.image2)
    bgr1 = read_bgr(args.image1)
    bgr2 = read_bgr(args.image2)
    depth1_m = read_depth(args.depth1, args.depth_png_scale)
    depth2_m = read_depth(args.depth2, args.depth_png_scale)
    if args.intrinsics.suffix.lower() == ".npy":
        intrinsics_3x3 = np.load(args.intrinsics).astype(np.float32).reshape(3, 3)
    else:
        intrinsics_3x3 = np.loadtxt(args.intrinsics).astype(np.float32).reshape(3, 3)
    height, width = depth1_m.shape

    model = FoundationFlow.from_pretrained(str(checkpoint), device=args.device, precision=args.precision, compile=False)
    net = model.model
    config = model.config
    device = model.device

    manifest: dict[str, object] = {
        "format": "foundationflow.reference.v1",
        "upstream": git_info(upstream_dir),
        "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "inputs": {
            "image1": str(args.image1.resolve()),
            "image2": str(args.image2.resolve()),
            "depth1": str(args.depth1.resolve()),
            "depth2": str(args.depth2.resolve()),
            "intrinsics": str(args.intrinsics.resolve()),
            "height": int(height),
            "width": int(width),
            "intrinsics_3x3": intrinsics_3x3.tolist(),
        },
        "settings": {
            "depth_scale": args.depth_scale,
            "depth_png_scale": args.depth_png_scale,
            "precision": args.precision,
            "device": str(device),
            "config": config,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "arrays": {},
    }

    # Final public outputs (upstream predict(), fusion enabled per config).
    with torch.inference_mode():
        public_result = model.predict(
            rgb1,
            rgb2,
            depth1_m,
            depth2_m,
            intrinsics_3x3,
            depth_scale=args.depth_scale,
        ).numpy()
    save_array(args.out_dir, "flow2d", public_result.flow2d, manifest)
    save_array(args.out_dir, "inverse_depth_change", public_result.inverse_depth_change, manifest)
    save_array(args.out_dir, "flow3d", public_result.flow3d, manifest)
    save_array(args.out_dir, "depth2", public_result.depth2, manifest)

    # Raw network input(s) and raw model prediction with fusion disabled.
    with torch.inference_mode():
        image1_batch = _as_image_batch(rgb1, device)
        image2_batch = _as_image_batch(rgb2, device)
        depth1_batch = _as_depth_batch(depth1_m, device)
        depth2_batch = _as_depth_batch(depth2_m, device)
        intrinsics_batch = _as_intrinsics_batch(intrinsics_3x3, 1, device)
        prep_image1, prep_image2, model_depth1, model_depth2, padding = prepare_images_and_depths(
            image1_batch, image2_batch, depth1_batch, depth2_batch, depth_scale=args.depth_scale
        )
        save_array(args.out_dir, "prepared_image1", prep_image1.cpu().numpy(), manifest)
        save_array(args.out_dir, "prepared_image2", prep_image2.cpu().numpy(), manifest)
        save_array(args.out_dir, "prepared_depth1", model_depth1.unsqueeze(1).cpu().numpy(), manifest)
        save_array(args.out_dir, "prepared_depth2", model_depth2.unsqueeze(1).cpu().numpy(), manifest)
        manifest["preprocessing"] = {
            "pad_w": int(padding[0]),
            "pad_h": int(padding[1]),
            "padded_height": int(prep_image1.shape[-2]),
            "padded_width": int(prep_image1.shape[-1]),
        }

        with inference_autocast(config):
            features = net.backbone.forward_pair(prep_image1, prep_image2)
            frame1_features = {layer: pair[0] for layer, pair in features.backbone_features.items()}
            context_pyramid = net.motion_head.context_encoder(frame1_features)

        if not args.skip_stages:
            for layer in sorted(features.backbone_features):
                fmap1, fmap2 = features.backbone_features[layer]
                save_array(args.out_dir, f"backbone_layer{layer}_f1", fmap1.cpu().numpy(), manifest)
                save_array(args.out_dir, f"backbone_layer{layer}_f2", fmap2.cpu().numpy(), manifest)
            for index, (fmap1, fmap2) in enumerate(features.matching_pyramid):
                save_array(args.out_dir, f"matching_scale{index}_f1", fmap1.cpu().numpy(), manifest)
                save_array(args.out_dir, f"matching_scale{index}_f2", fmap2.cpu().numpy(), manifest)
            for index, context in enumerate(context_pyramid):
                save_array(args.out_dir, f"context_scale{index}", context.cpu().numpy(), manifest)

        raw_without_fusion = net.motion_head(
            prep_image1,
            prep_image2,
            model_depth1,
            model_depth2,
            intrinsics_batch,
            config["iterations"],
            features=features,
            camera_motion_fusion=False,
        ).flow
        save_array(args.out_dir, "raw_flow_padded_no_fusion", raw_without_fusion.cpu().numpy(), manifest)
        pad_h, pad_w = int(padding[1]), int(padding[0])
        raw_cropped = raw_without_fusion[:, : height, : width] if pad_h or pad_w else raw_without_fusion
        save_array(args.out_dir, "raw_flow_no_fusion", raw_cropped.cpu().numpy(), manifest)

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote reference to {args.out_dir}")
    print(f"manifest: {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
