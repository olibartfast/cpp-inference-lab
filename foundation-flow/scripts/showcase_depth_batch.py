#!/usr/bin/env python3
"""Depth Anything V2 metric depth prep for one or more frame directories (offline, GPU host)."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="frame directories containing frame_XXXX.(png|jpg)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"loading {args.model_id} on {device}", flush=True)
    proc = AutoImageProcessor.from_pretrained(args.model_id)
    model = AutoModelForDepthEstimation.from_pretrained(args.model_id).to(device).eval()
    for directory in args.dirs:
        root = Path(directory)
        frames = sorted(list(root.glob("frame_*.png")) + list(root.glob("frame_*.jpg")))
        if not frames:
            raise RuntimeError(f"no frames in {root}")
        t0 = time.time()
        done = 0
        for start in range(0, len(frames), args.batch_size):
            batch_paths = frames[start:start + args.batch_size]
            todo = []
            for path in batch_paths:
                out = root / (path.stem.replace("frame_", "depth_") + ".npy")
                if args.overwrite or not out.exists():
                    todo.append((path, out))
            if not todo:
                continue
            images = [Image.open(p).convert("RGB") for p, _ in todo]
            inputs = proc(images=images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            depth = outputs.predicted_depth
            for (path, out), image, pred in zip(todo, images, depth):
                arr = torch.nn.functional.interpolate(
                    pred.unsqueeze(0).unsqueeze(0), size=image.size[::-1],
                    mode="bicubic", align_corners=False).squeeze().cpu().numpy().astype(np.float32)
                np.save(out, arr)
                done += 1
            if (start // args.batch_size) % 10 == 0:
                print(f"{root.name}: {min(start + args.batch_size, len(frames))}/{len(frames)} frames "
                      f"({time.time() - t0:.1f}s)", flush=True)
        print(f"{root.name}: wrote {done} depth maps in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
