#!/usr/bin/env python3
"""Compare C++ sequence outputs against upstream PyTorch reference outputs."""
import argparse, json
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp-out-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    rows = []
    for job in jobs:
        name = job["name"]
        cdir = Path(args.cpp_out_dir) / name
        rpath = Path(args.ref_dir) / f"{name}.npz"
        if not rpath.exists():
            continue
        ref = np.load(rpath)
        rec = {"name": name, "domain": job.get("domain", name.split("/")[0])}
        for key in ["flow2d", "inverse_depth_change", "flow3d", "depth2"]:
            a = np.load(cdir / f"{key}.npy").astype(np.float32)
            b = ref[key].astype(np.float32)
            if a.shape != b.shape:
                raise RuntimeError(f"shape mismatch {name} {key}: {a.shape} vs {b.shape}")
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            rec[key] = {
                "mae": float(d.mean()), "median": float(np.median(d)),
                "p99": float(np.quantile(d, 0.99)), "max": float(d.max()),
                "finite": bool(np.isfinite(a).all()),
            }
            if key == "flow2d":
                epe = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=-1)
                rec["epe2d_mean_px"] = float(epe.mean())
                rec["epe2d_median_px"] = float(np.median(epe))
            if key == "flow3d":
                epe = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=-1)
                rec["epe3d_mean_m"] = float(epe.mean())
        rows.append(rec)
        print(name, "flow2d MAE", round(rec["flow2d"]["mae"], 5), "EPE2D", round(rec["epe2d_mean_px"], 5),
              "inv MAE", round(rec["inverse_depth_change"]["mae"], 5), "flow3d MAE", round(rec["flow3d"]["mae"], 5),
              "depth2 MAE", round(rec["depth2"]["mae"], 5), flush=True)
    if rows:
        summary = {
            "pairs": len(rows),
            "flow2d_mae_mean": float(np.mean([r["flow2d"]["mae"] for r in rows])),
            "flow2d_mae_median": float(np.median([r["flow2d"]["mae"] for r in rows])),
            "epe2d_mean_px": float(np.mean([r["epe2d_mean_px"] for r in rows])),
            "inverse_depth_change_mae_mean": float(np.mean([r["inverse_depth_change"]["mae"] for r in rows])),
            "flow3d_mae_mean": float(np.mean([r["flow3d"]["mae"] for r in rows])),
            "depth2_mae_mean": float(np.mean([r["depth2"]["mae"] for r in rows])),
        }
    else:
        summary = {}
    out = {"summary": summary, "pairs": rows}
    Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY", summary)

if __name__ == "__main__":
    main()
