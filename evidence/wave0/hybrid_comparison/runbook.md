# Wave 0 bounded ONNX Runtime hybrid comparison runbook/evidence (2026-12-29)

Objective: satisfy Wave 0 R-6 by comparing the LibTorch C++ FP32 baseline with an ONNX
Runtime hybrid (exported neural subgraphs + C++/CUDA decoder loops/solvers) on the same
demo-pair golden output, recording latency, memory, and parity from one bounded ephemeral
NVIDIA Brev run.

## Environment

- Ephemeral Brev instance: `<ephemeral-instance>`, id `<ephemeral-instance-id>`, type `massedcompute_A6000_plus`,
  NVIDIA RTX A6000 48 GB, driver 595.91.07, CUDA 12.8, 12 vCPU, 62 GiB host RAM.
- C++ build: Release, `-Werror`, LibTorch/PyTorch `2.8.0+cu128`, ONNX Runtime `1.28.0`
  CUDA 12 package with `CUDAExecutionProvider` (TensorRT provider libraries were not installed;
  the ONNX Runtime CUDA provider represents the ONNX Runtime/TensorRT hybrid candidate).
- Upstream FoundationFlow checkout at `62f8dfbddf5872aba05513385640edcb49d37aca`. The copy
  uploaded to the ephemeral host was unpacked from a source archive without `.git`, so the
  generated manifest's `upstream.commit` field is `unknown`; the pinned commit is recorded
  here.
- Checkpoint: `foundationflow_v1.pth`, SHA-256
  `6e07176e01a659e5598d3b6a465dab65d247c2810aee8187c4d238a3d73f6389`.
- Inputs: `$WORK/assets/inputs/{image1.png,image2.png,depth1.npy,depth2.npy,intrinsics.txt}`
  (640×352 demo pair, depth scale 2.0); golden reference arrays from
  `tests/fixtures/demo_640_fp32/{flow2d,inverse_depth_change,flow3d,depth2}.npy`.
- Hybrid split: exported ONNX subgraphs `ff_encoder.onnx` (DINOv3 backbone, context pyramid,
  matching pyramid), `ff_update_block.onnx` (dynamic-shape ConvGRU update block), and
  `ff_mask_head.onnx`; C++/CUDA decoder loops and solvers (correlation lookup, depth sampling,
  robust rigid fit, convex upsampling, camera-motion fusion) use the existing `ff_inference_lib`
  implementation via LibTorch/ATen. The prototype transfers ORT inputs/outputs through host
  memory; that round-trip overhead is included in the hybrid latency.

## Commands

`$WORK` below denotes the working directory on the ephemeral host (the repository was
checked out at `$WORK/ff`, inputs at `$WORK/assets/inputs`, checkpoint under
`$WORK/checkpoints/foundationflow`). Captured raw logs and JSON use the same `$WORK`
placeholder for that ephemeral path. Setup built the Torch+ORT C++ target (`ff_demo`, `ff_hybrid_demo`, unit tests), converted the
checkpoint to FFW1 v2, and exported the three ONNX subgraphs with
`scripts/export_hybrid_onnx.py --height 352 --width 640`. The bounded comparison then ran:

```bash
# Unit tests (Torch + ONNX Runtime build)
ctest --test-dir $WORK/ff/build-hybrid --output-on-failure

# Baseline: LibTorch C++ CUDA (one internal warmup + 3 timed repeats)
/usr/bin/time -v $WORK/ff/build-hybrid/ff_demo \
  --weights $WORK/checkpoints/foundationflow/foundationflow_v1.ffweights \
  --image1 $WORK/assets/inputs/image1.png --image2 $WORK/assets/inputs/image2.png \
  --depth1 $WORK/assets/inputs/depth1.npy --depth2 $WORK/assets/inputs/depth2.npy \
  --intrinsics $WORK/assets/inputs/intrinsics.txt --depth-scale 2.0 --device cuda \
  --repeats 3 --out-dir $WORK/out/baseline_out

# Hybrid: ONNX Runtime CUDA + C++/CUDA loops (one internal warmup + 3 timed repeats)
/usr/bin/time -v $WORK/ff/build-hybrid/ff_hybrid_demo \
  --encoder-onnx $WORK/hybrid_assets/ff_encoder.onnx \
  --update-onnx $WORK/hybrid_assets/ff_update_block.onnx \
  --mask-onnx $WORK/hybrid_assets/ff_mask_head.onnx \
  --image1 $WORK/assets/inputs/image1.png --image2 $WORK/assets/inputs/image2.png \
  --depth1 $WORK/assets/inputs/depth1.npy --depth2 $WORK/assets/inputs/depth2.npy \
  --intrinsics $WORK/assets/inputs/intrinsics.txt --depth-scale 2.0 \
  --provider cuda --device cuda --repeats 3 --out-dir $WORK/out/hybrid_out
```

GPU memory was sampled with `nvidia-smi --query-gpu=memory.used` during each process; host peak
RSS came from `/usr/bin/time -v`. Raw logs/timing/memory/parity JSON are in this directory.

## Results

| Engine | Median latency (3 runs, ms) | Host max RSS (MiB) | Peak GPU memory used (MiB) | `flow2d` MAE vs CPU golden (px) | Finite |
|---|---:|---:|---:|---:|---|
| LibTorch C++ CUDA FP32 | 927 (919 / 927 / 934) | 1720.0 | 4194 | 1.7326e-4 | yes |
| ONNX Runtime hybrid CUDA | 3829 (3788 / 3829 / 3837) | 3018.7 | 6842 | 2.2733e-4 | yes |

- Baseline vs hybrid `flow2d` MAE: **1.9147e-4 px** (both match the golden fixture at GPU FP32
  tolerance; `parity.json` has all four outputs).
- Hybrid is **4.13× slower** than the LibTorch C++ baseline on this run, with +1.26 GiB host
  RSS and +2648 MiB peak GPU memory; the LibTorch C++ baseline remains the Wave 0 runtime
  choice.

## Teardown

All evidence was copied locally before deletion. The `<ephemeral-instance>` instance was deleted
immediately after copy-back on 2026-12-29; `brev ls` was verified to show no active instances.
No model weights or ONNX binaries are stored in Git.
