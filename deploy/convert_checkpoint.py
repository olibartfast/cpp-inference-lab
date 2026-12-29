#!/usr/bin/env python3
"""Convert the gated upstream FoundationFlow .pth checkpoint to safetensors for the C++ engine.

Offline tool only: inference needs neither Python nor pickle loading. Tensor names are kept as in
the checkpoint and every tensor is stored as float32, matching upstream's fp32 model load
(including the bf16 RoPE periods buffer). The model config is stored as a JSON string under the
"config" key of the safetensors metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

CHECKPOINT_FORMAT = "foundationflow.model.v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="upstream foundationflow_v1.pth")
    parser.add_argument("--out", type=Path, required=True, help="output .safetensors path")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.out.exists() and not args.overwrite:
        parser.error(f"output exists (use --overwrite): {args.out}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        parser.error(f"not a {CHECKPOINT_FORMAT} checkpoint")

    # copy=True because safetensors refuses tensors that share storage.
    tensors = {
        name: tensor.detach().to(torch.float32, copy=True).contiguous() for name, tensor in payload["state"].items()
    }
    metadata = {"format": "pt", "source_format": CHECKPOINT_FORMAT, "config": json.dumps(payload["config"])}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out, metadata=metadata)
    print(f"wrote {args.out} ({args.out.stat().st_size / (1024 * 1024):.1f} MiB), {len(tensors)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
