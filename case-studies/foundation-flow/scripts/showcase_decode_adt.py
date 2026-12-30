#!/usr/bin/env python3
"""Decode Project Aria VRS test-data RGB frames for the ADT-Flow showcase sample."""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

def decode(vrs_path, out_dir, stream="214-1", cam_label="camera-rgb"):
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.stream_id import StreamId
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    prov = data_provider.create_vrs_data_provider(str(vrs_path))
    if prov is None:
        raise RuntimeError("failed to create provider")
    sid = StreamId(stream)
    n = prov.get_num_data(sid)
    print(f"{vrs_path}: stream {stream} has {n} records", flush=True)
    calib = prov.get_device_calibration().get_camera_calib(cam_label)
    try:
        size = calib.get_image_size()
    except Exception:
        size = None
    try:
        focal = calib.get_focal_lengths()
        principal = calib.get_principal_point()
    except Exception:
        focal = None; principal = None
    print("calibration", cam_label, size, focal, principal, flush=True)
    meta = {"vrs": str(vrs_path), "stream": stream, "camera": cam_label, "num_records": int(n), "frames": []}
    for idx in range(n):
        img_data, rec = prov.get_image_data_by_index(sid, idx)
        arr = img_data.to_numpy_array()
        path = out / f"frame_{idx:04d}.png"
        Image.fromarray(arr).save(path)
        stamp = int(rec.capture_timestamp_ns)
        meta["frames"].append({"index": idx, "path": str(path), "shape": list(arr.shape),
                               "capture_timestamp_ns": stamp})
        print("frame", idx, arr.shape, arr.dtype, rec.capture_timestamp_ns, flush=True)
    meta["image_size"] = [int(x) for x in size] if size is not None else None
    meta["focal_lengths"] = [float(x) for x in focal] if focal is not None else None
    meta["principal_point"] = [float(x) for x in principal] if principal is not None else None
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=int))

if __name__ == "__main__":
    decode(sys.argv[1], sys.argv[2])
