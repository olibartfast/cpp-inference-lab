#!/usr/bin/env python3
"""Deterministic random-weight parity check between upstream PyTorch and C++ (no gated weights).

Builds the pinned upstream model with a fixed random initialization, converts it with
deploy/convert_checkpoint.py, runs both engines on a synthetic RGB-D pair (including missing/NaN
depth), and fails if outputs differ beyond the threshold or NaN patterns differ.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def make_inputs(work: Path, height: int = 96, width: int = 80, seed: int = 7):
    rng = np.random.default_rng(seed)
    image1 = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    image2 = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    yy = np.linspace(1.0, 4.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 0.4, width, dtype=np.float32)[None, :]
    depth1 = np.broadcast_to(yy + xx, (height, width)).copy()
    depth2 = depth1 + 0.05
    depth1[4, 5] = 0.0
    depth1[7, 9] = np.nan
    depth2[2, 3] = -1.0
    np.save(work / "depth1.npy", depth1)
    np.save(work / "depth2.npy", depth2)
    cv2.imwrite(str(work / "image1.png"), image1[..., ::-1])
    cv2.imwrite(str(work / "image2.png"), image2[..., ::-1])
    k = np.array([[70.0, 0.0, width / 2.0], [0.0, 75.0, height / 2.0], [0.0, 0.0, 1.0]])
    np.savetxt(work / "intrinsics.txt", k, fmt="%.8f")
    return image1, image2, depth1, depth2, k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-dir", required=True, type=Path)
    ap.add_argument("--ff-demo", required=True, type=Path)
    ap.add_argument("--converter", required=True, type=Path)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    work = args.workdir
    work.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.upstream_dir.resolve()))
    from foundationflow import FoundationFlow  # type: ignore[import-not-found]
    from foundationflow.model.factory import build_foundationflow_model, load_config  # type: ignore[import-not-found]

    config = load_config(args.upstream_dir / "foundationflow" / "configs" / "foundationflow.yaml")
    torch.manual_seed(args.seed)
    model = build_foundationflow_model({**config, "dinov3_ckpt": False})
    # The fresh DINOv3 module initializes qkv.bias_mask to NaN until a checkpoint restores
    # the real key-bias mask. Set it to zero (matching released checkpoints) so the random
    # model produces finite, non-trivial outputs instead of NaNs.
    for name, buffer in model.named_buffers():
        if name.endswith("attn.qkv.bias_mask"):
            buffer.zero_()
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    checkpoint = work / "random_weights.pth"
    torch.save({"format": "foundationflow.model.v1", "state": state, "config": config}, checkpoint)

    image1_rgb, image2_rgb, depth1, depth2, k = make_inputs(work)
    ffweights = work / "random_weights.ffweights"
    subprocess.run([sys.executable, str(args.converter), "--checkpoint", str(checkpoint),
                    "--out", str(ffweights), "--overwrite"], check=True)

    upstream = FoundationFlow.from_pretrained(str(checkpoint), device="cpu", precision="fp32", compile=False)
    ref_full = upstream.predict(image1_rgb, image2_rgb, depth1, depth2, k, depth_scale=2.0).numpy()
    ref_raw = upstream.predict(image1_rgb, image2_rgb, depth1, depth2, k, depth_scale=2.0,
                               camera_motion_fusion=False).numpy()

    failures = []
    checks = {}
    for name, refs in (("fusion", ref_full), ("no_fusion", ref_raw)):
        for key in ("flow2d", "inverse_depth_change", "flow3d", "depth2"):
            values = getattr(refs, key).astype(np.float32)
            finite_fraction = float(np.isfinite(values).mean())
            finite_values = values[np.isfinite(values)]
            if finite_fraction < 0.99:
                failures.append(f"reference {name}/{key}: only {finite_fraction:.1%} finite")
            if finite_values.size == 0 or float(np.max(np.abs(finite_values))) == 0.0:
                failures.append(f"reference {name}/{key}: outputs are trivially zero")
    for mode, refs, extra_flags in (("fusion", ref_full, []), ("no_fusion", ref_raw, ["--no-fusion"])):
        out_dir = work / f"cpp_{mode}"
        cmd = [str(args.ff_demo), "--weights", str(ffweights),
               "--image1", str(work / "image1.png"), "--image2", str(work / "image2.png"),
               "--depth1", str(work / "depth1.npy"), "--depth2", str(work / "depth2.npy"),
               "--intrinsics", str(work / "intrinsics.txt"), "--depth-scale", "2.0",
               "--device", "cpu", "--out-dir", str(out_dir), *extra_flags]
        subprocess.run(cmd, check=True)
        for key in ("flow2d", "inverse_depth_change", "flow3d", "depth2"):
            a = np.load(out_dir / f"{key}.npy").astype(np.float32)
            b = getattr(refs, key).astype(np.float32)
            if a.shape != b.shape:
                failures.append(f"{mode}/{key}: shape {a.shape} vs {b.shape}")
                continue
            nan_mismatch = int(np.count_nonzero(np.isnan(a) != np.isnan(b)))
            finite = np.isfinite(a) & np.isfinite(b)
            max_diff = float(np.max(np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64)))) if finite.any() else 0.0
            checks[f"{mode}/{key}"] = {
                "nan_mismatch": nan_mismatch,
                "max_abs_diff": max_diff,
                "finite_fraction_cpp": float(np.isfinite(a).mean()),
                "finite_fraction_ref": float(np.isfinite(b).mean()),
            }
            print(f"{mode}/{key}: nan_mismatch={nan_mismatch} max_abs_diff={max_diff:.3e}", flush=True)
            if nan_mismatch != 0:
                failures.append(f"{mode}/{key}: NaN mask mismatch ({nan_mismatch} pixels)")
            if max_diff > args.threshold:
                failures.append(f"{mode}/{key}: max_abs_diff {max_diff:.6g} > {args.threshold}")
    result = {"passed": not failures, "failures": failures, "threshold": args.threshold,
              "seed": args.seed, "checks": checks}
    (work / "random_weights_parity.json").write_text(json.dumps(result, indent=2) + "\n")
    if failures:
        print("RANDOM WEIGHT PARITY FAIL:", "; ".join(failures), flush=True)
        return 1
    print("RANDOM WEIGHT PARITY PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
