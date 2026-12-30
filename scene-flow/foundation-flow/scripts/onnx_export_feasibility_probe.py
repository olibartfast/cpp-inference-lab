#!/usr/bin/env python3
"""Bounded feasibility probe: is full-model ONNX export of FoundationFlow feasible?

This is an OFFLINE diagnostic tool; it is not used at inference time. It loads the
upstream model and access-restricted checkpoint, checks whether ``torch.linalg.solve_ex`` is
exportable, attempts full-model export with and without camera-motion fusion, and
optionally attempts the isolated DINOv3 backbone+matching-pyramid subgraph export.
The output is intentionally concise; verbose Torch IR dumps are captured and omitted.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch


def git_head(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, text=True, capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(label: str, fn) -> bool:
    print(f"=== {label} ===", flush=True)
    t0 = time.time()
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        # Torch's failed ONNX export dumps a huge IR to stdout/stderr; discard that chatter
        # at the fd level so the probe log stays concise without buffering it in memory.
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        try:
            result = fn()
        finally:
            # Flush Python and C stdio while the fds still point at /dev/null; otherwise
            # buffered Torch exporter output can leak after the fds are restored below.
            sys.stdout.flush()
            sys.stderr.flush()
            ctypes.CDLL(None).fflush(None)
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
        elapsed = time.time() - t0
        if result:
            print(f"SUCCESS {label} in {elapsed:.2f}s: {result}", flush=True)
        else:
            print(f"SUCCESS {label} in {elapsed:.2f}s", flush=True)
        return True
    except Exception as error:  # noqa: BLE001
        elapsed = time.time() - t0
        print(f"FAILED {label} in {elapsed:.2f}s: {type(error).__name__}: {error}", flush=True)
        if "--verbose" in sys.argv:
            traceback.print_exc(limit=3)
        return False
    finally:
        os.close(devnull)
        os.close(saved_stdout)
        os.close(saved_stderr)


def main() -> int:
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-dir", type=Path, default=repo_root.parent / "FoundationFlow")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root.parent / "FoundationFlow" / "checkpoints" / "foundationflow" / "foundationflow_v1.pth",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="directory for probe .onnx files (default: temp)")
    parser.add_argument("--size", type=int, default=64, help="square probe input size (default 64; multiple of 16)")
    parser.add_argument("--skip-subgraph", action="store_true", help="skip isolated backbone subgraph export")
    parser.add_argument("--verbose", action="store_true", help="print tracebacks on failures")
    args = parser.parse_args()

    upstream = args.upstream_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    if not (upstream / "foundationflow" / "model" / "factory.py").is_file():
        parser.error(f"--upstream-dir does not look like FoundationFlow: {upstream}")
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="ff_onnx_probe_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"probe_date_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    print(f"upstream_commit={git_head(upstream)}")
    print(f"checkpoint={checkpoint} sha256={sha256_file(checkpoint)}")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    try:
        import onnx
        print(f"onnx={onnx.__version__}")
    except Exception as error:  # noqa: BLE001
        print(f"onnx unavailable: {type(error).__name__}: {error}")
    try:
        import onnxruntime as ort
        print(f"onnxruntime={ort.__version__} providers={ort.get_available_providers()}")
    except Exception as error:  # noqa: BLE001
        print(f"onnxruntime unavailable: {type(error).__name__}: {error}")
    try:
        import tensorrt
        print(f"tensorrt={tensorrt.__version__}")
    except Exception as error:  # noqa: BLE001
        print(f"tensorrt unavailable: {type(error).__name__}: {error}")

    class Solve(torch.nn.Module):
        def forward(self, a, b):
            return torch.linalg.solve_ex(a, b)[0]

    a = torch.eye(6).unsqueeze(0) + 0.01 * torch.randn(1, 6, 6)
    b = torch.randn(1, 6, 1)
    for opset in (17, 18, 20):
        probe(
            f"tiny linalg.solve_ex export opset {opset}",
            lambda opset=opset: torch.onnx.export(
                Solve().eval(), (a, b), str(out_dir / f"solve_{opset}.onnx"),
                opset_version=opset, input_names=["a", "b"], output_names=["x"],
            ),
        )

    sys.path.insert(0, str(upstream))
    from foundationflow.model.factory import load_foundationflow_model  # type: ignore[import-not-found]

    t0 = time.time()
    model, cfg = load_foundationflow_model(checkpoint, device="cpu", precision="fp32", compile=False)
    print(f"loaded model in {time.time() - t0:.2f}s iterations={cfg['iterations']}")

    size = args.size
    image1 = torch.randn(1, 3, size, size)
    image2 = torch.randn(1, 3, size, size)
    depth1 = torch.ones(1, size, size)
    depth2 = torch.ones(1, size, size)
    intrinsics = torch.tensor([[size * 0.78, size * 0.78, size / 2, size / 2]])

    class NoFusion(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image1, image2, depth1, depth2, intrinsics):
            with torch.inference_mode():
                return self.net(image1, image2, depth1, depth2, intrinsics, cfg["iterations"],
                                camera_motion_fusion=False).flow

    class Fusion(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image1, image2, depth1, depth2, intrinsics):
            with torch.inference_mode():
                return self.net(image1, image2, depth1, depth2, intrinsics, cfg["iterations"],
                                camera_motion_fusion=True).flow

    for opset in (17, 20):
        probe(
            f"full model no-fusion export opset {opset}",
            lambda opset=opset: torch.onnx.export(
                NoFusion(model).eval(), (image1, image2, depth1, depth2, intrinsics),
                str(out_dir / f"ff_no_fusion_{opset}.onnx"), opset_version=opset,
                input_names=["image1", "image2", "depth1", "depth2", "intrinsics"],
                output_names=["flow"], do_constant_folding=True,
            ),
        )
    probe(
        "full model fusion-enabled export opset 20",
        lambda: torch.onnx.export(
            Fusion(model).eval(), (image1, image2, depth1, depth2, intrinsics),
            str(out_dir / "ff_fusion_20.onnx"), opset_version=20,
            input_names=["image1", "image2", "depth1", "depth2", "intrinsics"],
            output_names=["flow"], do_constant_folding=True,
        ),
    )

    if not args.skip_subgraph:
        class Backbone(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, image1, image2):
                with torch.inference_mode():
                    feats = self.net.backbone.forward_pair(image1, image2)
                outputs = []
                for layer in sorted(feats.backbone_features):
                    f1, f2 = feats.backbone_features[layer]
                    outputs.extend([f1, f2])
                for f1, f2 in feats.matching_pyramid:
                    outputs.extend([f1, f2])
                return tuple(outputs)

        def export_backbone():
            path = out_dir / "ff_backbone_20.onnx"
            torch.onnx.export(
                Backbone(model).eval(), (image1, image2), str(path), opset_version=20,
                input_names=["image1", "image2"], output_names=["backbone_out"],
                do_constant_folding=True,
            )
            return f"{path.name} size_bytes={path.stat().st_size}"

        probe("isolated backbone+pyramids subgraph export opset 20", export_backbone)

    print("probe files:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
