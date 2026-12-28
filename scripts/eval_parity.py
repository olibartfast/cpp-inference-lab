#!/usr/bin/env python3
"""Compare C++ outputs against upstream PyTorch references with enforced thresholds."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp-out-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--allow-missing", action="store_true",
                    help="skip jobs without a reference file instead of failing")
    ap.add_argument("--max-flow2d-mae", type=float, default=0.05)
    ap.add_argument("--max-epe2d", type=float, default=0.05)
    ap.add_argument("--max-inverse-depth-mae", type=float, default=0.005)
    ap.add_argument("--max-flow3d-mae", type=float, default=0.001)
    ap.add_argument("--max-depth2-mae", type=float, default=0.01)
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    rows = []
    missing = []
    for job in jobs:
        name = job["name"]
        cdir = Path(args.cpp_out_dir) / name
        rpath = Path(args.ref_dir) / f"{name}.npz"
        if not rpath.exists():
            if args.allow_missing:
                print(f"SKIP missing reference {name}", flush=True)
                continue
            missing.append(name)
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

    if missing:
        out = {"summary": {}, "pairs": rows, "missing": missing,
               "thresholds": vars(args), "passed": False,
               "failure": f"missing reference files for {len(missing)} job(s)"}
        Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
        print("FAIL missing references:", ", ".join(missing), flush=True)
        return 1
    if not rows:
        out = {"summary": {}, "pairs": rows, "missing": [], "thresholds": vars(args), "passed": False,
               "failure": "no jobs compared"}
        Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
        print("FAIL no jobs compared", flush=True)
        return 1

    summary = {
        "pairs": len(rows),
        "flow2d_mae_mean": float(np.mean([r["flow2d"]["mae"] for r in rows])),
        "flow2d_mae_median": float(np.median([r["flow2d"]["mae"] for r in rows])),
        "epe2d_mean_px": float(np.mean([r["epe2d_mean_px"] for r in rows])),
        "inverse_depth_change_mae_mean": float(np.mean([r["inverse_depth_change"]["mae"] for r in rows])),
        "flow3d_mae_mean": float(np.mean([r["flow3d"]["mae"] for r in rows])),
        "depth2_mae_mean": float(np.mean([r["depth2"]["mae"] for r in rows])),
    }
    failures = []
    if summary["flow2d_mae_mean"] > args.max_flow2d_mae:
        failures.append(f"flow2d_mae_mean {summary['flow2d_mae_mean']:.6g} > {args.max_flow2d_mae}")
    if summary["epe2d_mean_px"] > args.max_epe2d:
        failures.append(f"epe2d_mean_px {summary['epe2d_mean_px']:.6g} > {args.max_epe2d}")
    if summary["inverse_depth_change_mae_mean"] > args.max_inverse_depth_mae:
        failures.append(f"inverse_depth_change_mae_mean {summary['inverse_depth_change_mae_mean']:.6g} > "
                        f"{args.max_inverse_depth_mae}")
    if summary["flow3d_mae_mean"] > args.max_flow3d_mae:
        failures.append(f"flow3d_mae_mean {summary['flow3d_mae_mean']:.6g} > {args.max_flow3d_mae}")
    if summary["depth2_mae_mean"] > args.max_depth2_mae:
        failures.append(f"depth2_mae_mean {summary['depth2_mae_mean']:.6g} > {args.max_depth2_mae}")
    if any(not r[key]["finite"] for r in rows for key in ["flow2d", "inverse_depth_change", "flow3d", "depth2"]):
        failures.append("non-finite C++ output")
    out = {"summary": summary, "pairs": rows, "missing": [], "thresholds": vars(args),
           "passed": not failures, "failures": failures}
    Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY", summary)
    if failures:
        print("PARITY FAIL:", "; ".join(failures), flush=True)
        return 1
    print("PARITY PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
