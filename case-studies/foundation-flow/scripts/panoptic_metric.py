#!/usr/bin/env python3
"""Compute EPE2D/EPE3D on Panoptic Studio sample pairs using TAPVid-3D rc5 tracks.

Uses predicted C++ outputs under <out-dir>/panoptic/pair_XX/ and frames 44,47,50,53 /
basketball_1 annotations npz. Not a substitute for the full 1,590-pair benchmark split.
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np

def sample_bilinear(arr, xs, ys):
    """Sample HxW or HxWxC array at float pixel coordinates (x,y)."""
    h, w = arr.shape[:2]
    x0 = np.floor(xs).astype(np.int32); y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1); y0 = np.clip(y0, 0, h - 1)
    fx = (xs - x0)[..., None] if arr.ndim == 3 else (xs - x0)
    fy = (ys - y0)[..., None] if arr.ndim == 3 else (ys - y0)
    v00 = arr[y0, x0]; v10 = arr[y0, x1]; v01 = arr[y1, x0]; v11 = arr[y1, x1]
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", default="44,47,50,53")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    tracks = z["tracks_XYZ"].astype(np.float64)      # (T, P, 3) camera-frame metres
    vis = z["visibility"].astype(bool)               # (T, P)
    fx, fy, cx, cy = [float(v) for v in z["fx_fy_cx_cy"]]
    frames = [int(x) for x in args.frames.split(",")]
    out_dir = Path(args.out_dir)
    rows = []
    for k in range(len(frames) - 1):
        a, b = frames[k], frames[k + 1]
        pdir = out_dir / "panoptic" / f"pair_{k:02d}"
        flow2d = np.load(pdir / "flow2d.npy").astype(np.float32)
        flow3d = np.load(pdir / "flow3d.npy").astype(np.float32)
        h, w = flow2d.shape[:2]
        pa = tracks[a]; pb = tracks[b]
        valid = vis[a] & vis[b] & (pa[:, 2] > 1e-3) & (pb[:, 2] > 1e-3)
        ua = fx * pa[:, 0] / pa[:, 2] + cx; va = fy * pa[:, 1] / pa[:, 2] + cy
        ub = fx * pb[:, 0] / pb[:, 2] + cx; vb = fy * pb[:, 1] / pb[:, 2] + cy
        valid &= (ua >= 0) & (ua <= w - 1) & (va >= 0) & (va <= h - 1)
        valid &= (ub >= 0) & (ub <= w - 1) & (vb >= 0) & (vb <= h - 1)
        idx = np.where(valid)[0]
        if idx.size == 0:
            print(f"pair {k} ({a}->{b}): no valid points")
            continue
        gt2d = np.stack([ub[idx] - ua[idx], vb[idx] - va[idx]], -1)
        pred2d = sample_bilinear(flow2d, ua[idx], va[idx])
        err2d = np.linalg.norm(pred2d - gt2d, axis=-1)
        gt3d = pb[idx] - pa[idx]
        pred3d = sample_bilinear(flow3d, ua[idx], va[idx])
        err3d = np.linalg.norm(pred3d - gt3d, axis=-1)
        rec = dict(pair=k, frames=[a, b], points=int(idx.size),
                   epe2d_mean=float(np.mean(err2d)), epe2d_median=float(np.median(err2d)),
                   epe2d_px1=float(np.mean(err2d < 1.0)),
                   epe3d_mean_m=float(np.mean(err3d)), epe3d_median_m=float(np.median(err3d)),
                   epe3d_cm5=float(np.mean(err3d < 0.05)))
        rows.append(rec)
        print(rec, flush=True)
    if rows:
        agg = dict(points=int(sum(r["points"] for r in rows)),
                   epe2d_mean=float(np.average([r["epe2d_mean"] for r in rows], weights=[r["points"] for r in rows])),
                   epe2d_px1=float(np.average([r["epe2d_px1"] for r in rows], weights=[r["points"] for r in rows])),
                   epe3d_mean_m=float(np.average([r["epe3d_mean_m"] for r in rows], weights=[r["points"] for r in rows])),
                   epe3d_cm5=float(np.average([r["epe3d_cm5"] for r in rows], weights=[r["points"] for r in rows])))
        print("AGG", agg)
    else:
        agg = {}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"pairs": rows, "aggregate": agg}, indent=2) + "\n")

if __name__ == "__main__":
    main()
