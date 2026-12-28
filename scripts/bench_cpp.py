#!/usr/bin/env python3
"""Benchmark the C++ ff_demo binary on jobs (CUDA and/or CPU)."""
import argparse, json, re, statistics, subprocess, sys, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-demo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--out-dir", default="$WORK/bench_out")
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    results = {}
    for job in jobs:
        name = job["name"]
        outdir = Path(args.out_dir) / (name.replace("/", "_") + ("_nofusion" if args.no_fusion else "_fusion"))
        outdir.mkdir(parents=True, exist_ok=True)
        cmd = ["/usr/bin/time", "-f", "maxrss_kb=%M", args.ff_demo,
               "--weights", args.weights,
               "--image1", job["image1"], "--image2", job["image2"],
               "--depth1", job["depth1"], "--depth2", job["depth2"],
               "--intrinsics", job["intrinsics"],
               "--depth-scale", str(job.get("depth_scale", 2.0)),
               "--device", args.device, "--repeats", str(args.repeats),
               "--out-dir", str(outdir)]
        if args.no_fusion:
            cmd.append("--no-fusion")
        t0 = time.perf_counter()
        # single run includes warmup + repeats inside the process
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            print("FAILED", name, proc.stderr[-2000:], flush=True)
            raise SystemExit(1)
        med = re.search(r"inference_ms\s+(\d+)", proc.stdout)
        runs = re.search(r"inference_runs_ms\s+([0-9. ]+)", proc.stdout)
        rss = re.search(r"maxrss_kb=(\d+)", proc.stderr)
        rec = {
            "median_ms": int(med.group(1)) if med else None,
            "runs_ms": [int(x) for x in runs.group(1).split()] if runs else [],
            "wall_s": round(wall, 3),
            "maxrss_mb": round(int(rss.group(1)) / 1024.0, 1) if rss else None,
            "device": args.device,
            "repeats": args.repeats,
            "fusion": not args.no_fusion,
        }
        results[name] = rec
        print(name, rec, flush=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")

if __name__ == "__main__":
    main()
