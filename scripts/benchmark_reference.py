#!/usr/bin/env python3
"""Benchmark the pinned upstream FoundationFlow PyTorch model on CPU or CUDA.

Offline benchmark tool. Reads a JSON job list with image/depth/intrinsics paths, runs the
upstream PyTorch implementation, records latency and (for CUDA) peak GPU memory, and can save
predictions for C++ parity checks.
"""
import argparse, json, statistics, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.upstream_dir).resolve()))
    from foundationflow import FoundationFlow

    model = FoundationFlow.from_pretrained(
        args.checkpoint, device=args.device, precision=args.precision, compile=False
    )
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    jobs = json.loads(Path(args.jobs).read_text())
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "device": args.device,
        "precision": args.precision,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
        "jobs": {},
    }
    for job in jobs:
        name = job["name"]
        bgr1 = cv2.imread(job["image1"], cv2.IMREAD_COLOR)
        bgr2 = cv2.imread(job["image2"], cv2.IMREAD_COLOR)
        if bgr1 is None or bgr2 is None:
            raise RuntimeError(f"failed to read images for {name}")
        rgb1 = bgr1[..., ::-1].copy()
        rgb2 = bgr2[..., ::-1].copy()
        depth1 = np.load(job["depth1"]).astype(np.float32)
        depth2 = np.load(job["depth2"]).astype(np.float32)
        K = np.loadtxt(job["intrinsics"]).astype(np.float32).reshape(3, 3)
        depth_scale = float(job.get("depth_scale", 2.0))
        with torch.inference_mode():
            # warmup
            _ = model.predict(rgb1, rgb2, depth1, depth2, K, depth_scale=depth_scale).numpy()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            times = []
            out = None
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                out = model.predict(rgb1, rgb2, depth1, depth2, K, depth_scale=depth_scale).numpy()
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
            peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024) if args.device.startswith("cuda") else None
            peak_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024) if args.device.startswith("cuda") else None
        if save_dir:
            save_path = save_dir / f"{name}.npz"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_path, flow2d=out.flow2d, inverse_depth_change=out.inverse_depth_change,
                                flow3d=out.flow3d, depth2=out.depth2)
        rec = {
            "times_ms": [round(t, 3) for t in times],
            "median_ms": round(statistics.median(times), 3),
            "mean_ms": round(statistics.mean(times), 3),
            "peak_gpu_alloc_mb": peak_alloc,
            "peak_gpu_reserved_mb": peak_reserved,
        }
        results["jobs"][name] = rec
        print(name, rec, flush=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")

if __name__ == "__main__":
    main()
