#!/usr/bin/env python3
"""Create per-domain TSV job lists for ff_batch from prepared long sequences."""
import argparse
import json
from pathlib import Path

KEYS = ["kitti", "spring", "adt", "dynrep", "panoptic", "droid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stereo-columns", action="store_true",
                    help="append right1/right2 columns from right_XXXX.(png|jpg) for FoundationStereo")
    args = ap.parse_args()
    root = Path(args.inputs_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key in KEYS:
        d = root / key
        frames = sorted(list(d.glob("frame_*.png")) + list(d.glob("frame_*.jpg")))
        meta = json.loads((d / "meta.json").read_text())
        if len(frames) != int(meta["frames"]):
            raise RuntimeError(f"{key}: expected {meta['frames']} frames, found {len(frames)}")
        scale = meta.get("depth_scale", 2.0)
        lines = []
        for k in range(len(frames) - 1):
            intr = d / f"intrinsics_{k:04d}.txt"
            if not intr.exists():
                intr = d / "intrinsics.txt"
            depth1 = d / f"depth_{k:04d}.npy"
            depth2 = d / f"depth_{k+1:04d}.npy"
            if not depth1.exists() or not depth2.exists():
                raise RuntimeError(f"{key}: missing depth for pair {k}")
            fields = [
                f"{key}/pair_{k:04d}", str(frames[k]), str(frames[k + 1]),
                str(depth1), str(depth2), str(intr), str(scale),
            ]
            if args.stereo_columns:
                right1 = next((d / f"right_{k:04d}{suffix}" for suffix in (".png", ".jpg")
                               if (d / f"right_{k:04d}{suffix}").exists()), None)
                right2 = next((d / f"right_{k + 1:04d}{suffix}" for suffix in (".png", ".jpg")
                               if (d / f"right_{k + 1:04d}{suffix}").exists()), None)
                if right1 is None or right2 is None:
                    raise RuntimeError(f"{key}: missing right stereo image for pair {k}")
                fields.extend([str(right1), str(right2)])
            # Use the last frame path if needed; indices are zero padded so lexical order matches.
            lines.append(" ".join(fields))
        jobs_path = out / f"jobs_{key}.tsv"
        jobs_path.write_text("\n".join(lines) + "\n")
        summary[key] = {"frames": len(frames), "pairs": len(lines), "jobs": str(jobs_path),
                        "stereo_columns": bool(args.stereo_columns)}
        print(f"{key}: {len(lines)} jobs -> {jobs_path}", flush=True)
    (out / "jobs_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
