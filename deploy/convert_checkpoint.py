#!/usr/bin/env python3
"""Convert the gated upstream FoundationFlow .pth checkpoint to the C++ FFW1 format.

Offline tool only. The C++ engine does not depend on Python or LibTorch pickle loading.
All tensors are converted to contiguous float32 (matching upstream's fp32 model load,
including casting the bf16 RoPE periods buffer into float32).

FFW1 layout (little-endian):
  char[4]  magic = "FFW1"
  uint32   version = 2
  uint32   num_tensors
  uint32   reserved = 0
  uint32   config_len
  byte     config_bin[config_len]   # fixed-layout model config (see encode_config)
  repeated num_tensors times:
    uint16 name_len
    char   name[name_len]
    uint8  dtype (0 = float32)
    uint8  reserved
    uint32 ndim
    uint64 dims[ndim]
    uint64 offset_bytes (relative to data_start)
    uint64 nbytes
  zero padding to a 64-byte boundary -> data_start
  raw tensor bytes in the order listed above
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b"FFW1"
VERSION = 2
DTYPE_F32 = 0
ALIGN = 64


def encode_config(config: dict) -> bytes:
    """Encode the checkpoint config in the fixed FFW1 v2 layout read by the C++ loader."""
    dinov3 = str(config.get("dinov3_size", "vitl16")).encode("utf-8")
    if len(dinov3) > 0xFFFF:
        raise ValueError("dinov3_size too long")
    blob = bytearray(struct.pack("<H", len(dinov3)) + dinov3)
    defaults = {
        "decoder_dim": 256,
        "direct_head_dim": 256,
        "hidden_dim": 256,
        "context_dim": 768,
        "correlation_levels": 2,
        "correlation_radius": 4,
        "rigid_prior_iterations": 4,
    }
    for key in ("decoder_dim", "direct_head_dim", "hidden_dim", "context_dim"):
        blob += struct.pack("<i", int(config.get(key, defaults[key])))
    iterations = config.get("iterations", [4, 5, 5, 6])
    if len(iterations) != 4:
        raise ValueError("config iterations must have four entries")
    blob += struct.pack("<4i", *(int(v) for v in iterations))
    for key in ("correlation_levels", "correlation_radius", "rigid_prior_iterations"):
        blob += struct.pack("<i", int(config.get(key, defaults[key])))
    context_layers = config.get("context_feature_layers", [23, 17, 11, 4])
    matching_layers = config.get("matching_feature_layers", [17, 11])
    if len(context_layers) != 4 or len(matching_layers) != 2:
        raise ValueError("config feature layer lists must have lengths 4 and 2")
    blob += struct.pack("<4i", *(int(v) for v in context_layers))
    blob += struct.pack("<2i", *(int(v) for v in matching_layers))
    fusion = config.get("camera_motion_fusion_postprocess")
    enabled = fusion is not None
    iterations_fusion = int(fusion.get("iterations", 25)) if isinstance(fusion, dict) else 25
    blob += struct.pack("<Bi", 1 if enabled else 0, iterations_fusion)
    return bytes(blob)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="upstream foundationflow_v1.pth")
    parser.add_argument("--out", type=Path, required=True, help="output .ffweights path")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.out.exists() and not args.overwrite:
        parser.error(f"output exists (use --overwrite): {args.out}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "foundationflow.model.v1":
        parser.error("not a foundationflow.model.v1 checkpoint")
    state = payload["state"]
    config = payload.get("config", {})

    names = sorted(state.keys())
    entries = bytearray()
    chunks: list[bytes] = []
    offset = 0
    manifest: dict[str, object] = {
        "format": "FFW1",
        "source_format": payload["format"],
        "source_checkpoint": str(args.checkpoint),
        "config": config,
        "tensors": {},
    }
    for name in names:
        tensor = state[name].detach().to("cpu", dtype=torch.float32).contiguous()
        array = tensor.numpy()
        raw = array.tobytes(order="C")
        encoded = name.encode("utf-8")
        if len(encoded) > 0xFFFF:
            raise ValueError(f"name too long: {name}")
        dims = list(array.shape)
        if len(dims) > 0xFFFFFFFF:
            raise ValueError(f"too many dims: {name}")
        entries += struct.pack("<H", len(encoded)) + encoded
        entries += struct.pack("<BBI", DTYPE_F32, 0, len(dims))
        for dim in dims:
            entries += struct.pack("<Q", int(dim))
        entries += struct.pack("<QQ", offset, len(raw))
        chunks.append(raw)
        manifest["tensors"][name] = {  # type: ignore[index]
            "shape": dims,
            "source_dtype": str(state[name].dtype),
            "offset": offset,
            "nbytes": len(raw),
        }
        offset += len(raw)
        if offset % ALIGN:
            pad = ALIGN - (offset % ALIGN)
            chunks.append(b"\x00" * pad)
            offset += pad

    config_blob = encode_config(config)
    header_prefix = MAGIC + struct.pack("<III", VERSION, len(names), 0) + struct.pack("<I", len(config_blob)) + config_blob
    header_body = header_prefix + bytes(entries)
    data_start = len(header_body)
    if data_start % ALIGN:
        data_start += ALIGN - (data_start % ALIGN)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        stream.write(header_body)
        stream.write(b"\x00" * (data_start - len(header_body)))
        for chunk in chunks:
            stream.write(chunk)

    manifest["data_start"] = data_start
    manifest["file_size"] = args.out.stat().st_size
    manifest_path = args.out.with_suffix(args.out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / (1024 * 1024):.1f} MiB), {len(names)} tensors")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
