#!/usr/bin/env python3
"""Run Depth Anything V2 metric depth on a directory of images (offline demo input prep)."""
import argparse, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

def load_model(model_id):
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
    return proc, model

@torch.no_grad()
def infer(proc, model, image_path, out_path):
    image = Image.open(image_path).convert("RGB")
    inputs = proc(images=image, return_tensors="pt")
    outputs = model(**inputs)
    depth = outputs.predicted_depth
    depth = torch.nn.functional.interpolate(
        depth.unsqueeze(1), size=image.size[::-1], mode="bicubic", align_corners=False
    ).squeeze()
    arr = depth.cpu().numpy().astype(np.float32)
    np.save(out_path, arr)
    print(f"{image_path} -> {out_path} shape={arr.shape} min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="IMG1 IMG2 OUT1 OUT2 [IMG1 IMG2 OUT1 OUT2 ...]")
    args = ap.parse_args()
    if len(args.pairs) % 4 != 0:
        raise SystemExit("--pairs must be groups of 4")
    proc, model = load_model(args.model_id)
    for i in range(0, len(args.pairs), 4):
        im1, im2, o1, o2 = args.pairs[i:i+4]
        infer(proc, model, im1, o1)
        infer(proc, model, im2, o2)

if __name__ == "__main__":
    main()
