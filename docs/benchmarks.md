# Benchmarks, parity, and speedups

This page records what was measured on the C++ engine, what upstream reference numbers mean,
and the exact commands/artifacts. All timing runs were executed on an ephemeral NVIDIA Brev
host (`massedcompute_A6000_plus`: RTX A6000 48 GB, 12 vCPU, 62 GiB host RAM, driver 595.91.07,
CUDA 12.8, PyTorch/LibTorch 2.8.0, g++ 11.4, Release build). The instance was deleted after
copying evidence; raw logs and JSON are in `evidence/sequence_showcase/`.

## 1. Upstream benchmark reference metrics (published, not re-run)

Full benchmark rebuilds are not included here: they require large/external resources
(KITTI FoundationStereo, Spring 95 GB + FoundationStereo, ADT-Flow gated 64.5 GB, Dynamic
Replica 26 GB, Panoptic Studio MegaSaM/TAPIP3D, DROID-Flow FoundationStereo/SAM2/MuJoCo).
The upstream FoundationFlow published zero-shot reference numbers for the six benchmarks are
listed here for comparison context (source: upstream `README.md` / `eval/benchmarks/`):

| Benchmark | Domain | Metric | Upstream reference |
|---|---|---|---:|
| KITTI 2015 (frames 157–199, n=43) | Driving | D2 / Fl / SF outliers (%) | **3.87 / 4.23 / 5.51** |
| Spring (9 scenes, n=90) | Animation | 1 px D2 / Fl / SF outliers (%) | **9.97 / 7.28 / 13.71** |
| ADT-Flow (n=536) | Egocentric | EPE2D px / EPE3D mm / <1 px % | **0.760 / 5.77 / 83.54** |
| Dynamic Replica (n=600) | Indoor dynamic | dynamic EPE2D px / EPE3D mm / <1 px % | **0.347 / 1.48 / 95.27** |
| Panoptic Studio (n=1,590) | Human motion | video-macro EPE2D px / EPE3D mm / <1 px % | **1.148 / 24.36 / 71.75** |
| DROID-Flow (n=355) | Robotics | robot_moving EPE2D px / EPE3D mm / <1 px % | **2.611 / 3.264 / 42.04** |

## 2. Measured C++ parity vs PyTorch (same inputs, FP32, A6000)

All 17 consecutive sequence pairs (23 video frames across the six domains) were run through
both the C++ CUDA engine and the upstream PyTorch model on CUDA (FP32) using identical images,
depths, intrinsics, and `depth_scale`. Evidence: `parity_sequence.json`, `eval_parity.py`.

| Domain | Pairs | `flow2d` MAE px | EPE2D px | `inverse_depth_change` MAE (1/m) | `flow3d` MAE m | `depth2` MAE m |
|---|---:|---:|---:|---:|---:|---:|
| KITTI 2015 (drive 0001) | 3 | 0.00073 | 0.00121 | 6.5e-7 | 6.06e-5 | 8.84e-5 |
| Spring (scene 0012) | 3 | 0.00005 | 0.00007 | 2.0e-8 | 1.1e-6 | 1.8e-6 |
| ADT-Flow (Aria test clip) | 2 | 0.00219 | 0.00349 | 1.32e-5 | 3.91e-5 | 4.06e-5 |
| Dynamic Replica (preview clip) | 3 | 0.00029 | 0.00046 | 2.7e-7 | 1.8e-6 | 2.1e-6 |
| Panoptic Studio (`basketball_1`) | 3 | 0.00019 | 0.00029 | 4.1e-7 | 3.19e-6 | 5.12e-6 |
| DROID-Flow (episode IRIS+7dfa2da3) | 3 | 0.00204 | 0.00318 | 3.33e-5 | 3.40e-5 | 4.30e-5 |
| **All 17 pairs (mean)** | **17** | **0.00084** | **0.00133** | **7.66e-6** | **2.24e-5** | **2.96e-5** |

Median `flow2d` MAE across the 17 pairs is **0.00036 px**. Earlier CPU parity against the
pinned upstream oracle on the DROID demo fixture (`demo_640_fp32`, 640×352) is in
`evidence/showcase/parity_report.txt` (`flow2d` MAE 0.0379 px, median 0.0101 px).

## 3. Measured real-data metric on Panoptic Studio sample pairs

Using TAPVid-3D rc5 `basketball_1.npz` tracks + visibility and C++ outputs on frames
44→47→50→53 (3 pairs, 505 valid tracked points):

| Metric | Value |
|---|---:|
| EPE2D mean / per-pair | **0.818 px** (pairs: 0.802 / 0.893 / 0.760 px) |
| EPE2D < 1 px | **77.8 %** |
| EPE3D mean (DA V2 metric depth) | **60.8 mm** |

`scripts/panoptic_metric.py` implements this check. EPE3D here uses Depth Anything V2 metric
depth without MegaSaM's per-video track-depth scale calibration, so it is only indicative;
EPE2D is scale-independent. This is a sample sequence check, not the 1,590-pair benchmark split.

## 4. Measured speedups and memory (pair_00 per domain, 5 warmed runs, A6000)

Timing methodology: C++ uses `ff_demo --repeats 5` after one in-process warmup (median reported);
PyTorch uses `scripts/benchmark_reference.py` with the same input pairs, one warmup then 5
timed runs. Both use the PyTorch-level correlation fallback (upstream's optional compiled
`foundationflow_correlation` CUDA extension is not built on this host; the C++ port likewise
uses the grid_sample correlation fallback). Active GPU allocation for C++ was sampled with
`nvidia-smi` during a warmed run (max observed 4306 MiB total device used for DROID pair_00).

| Domain (pair_00) | C++ CUDA FP32 (ms) | C++ no-fusion (ms) | PyTorch GPU FP32 (ms) | PyTorch GPU BF16 (ms) | Speedup vs PyTorch FP32 | Speedup vs PyTorch BF16 | PyTorch peak alloc / reserved (MiB) | C++ host RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KITTI 2015 (640×152) | 734 | 580 | 981.5 | 986.7 | **1.34×** | 1.34× | 1955 / 2042 | 2749 |
| Spring (640×360) | 935 | 779 | 1122.9 | 973.3 | **1.20×** | 1.04× | 2422 / 2802 | 2696 |
| ADT-Flow (512×512) | 938 | 848 | 1227.9 | 1016.0 | **1.31×** | 1.08× | 2555 / 2922 | 2702 |
| Dynamic Replica (640×360) | 947 | 796 | 1186.6 | 1024.7 | **1.25×** | 1.08× | 2418 / 2922 | 2699 |
| Panoptic Studio (640×360) | 904 | 838 | 1190.5 | 1001.1 | **1.32×** | 1.11× | 2418 / 2922 | 2695 |
| DROID-Flow (640×360) | 895 | 842 | 1148.2 | 1007.4 | **1.28×** | 1.13× | 2418 / 2922 | 2699 |

- **Geometric-mean GPU speedup vs PyTorch CUDA FP32:** **1.28×** (range 1.20–1.34×).
- **Geometric-mean GPU speedup vs PyTorch CUDA BF16:** **1.13×** (range 1.04–1.34×).
- Camera-motion fusion accounts for ~105–194 ms of the C++ pair latency (compare fusion vs
  no-fusion columns; larger relative cost on 640×360 scenes).
- Peak GPU memory: PyTorch `torch.cuda.max_memory_allocated` 1.95–2.56 GiB, reserved
  2.04–2.92 GiB; C++ max device memory observed ~4.3 GiB (including CUDA context/allocator
  reservations; see `validation_log.txt`).
- C++ host RSS is ~2.7 GiB (weights loaded through FFW1 plus CUDA copies).

### CPU baseline (pair_00, single timed run)

| Input | C++ CPU FP32 (ms) | PyTorch CPU FP32 (ms) | C++ speedup | C++ RSS (MiB) |
|---|---:|---:|---:|---:|
| KITTI pair_00 (640×152) | 28,496 | 21,039 | 0.74× | 3114 |
| DROID pair_00 (640×360) | 51,738 | 44,450 | 0.86× | 3811 |

The CUDA path is **~32–58× faster than the C++ CPU path**; on CPU alone the functional
LibTorch C++ port is currently slightly slower than PyTorch eager (no custom kernels/threading
tuning yet). This is an important result: the speedup comes from running the C++ engine on
CUDA (avoiding Python dispatch overhead and using the same ATen kernels), not from CPU kernels.

## 5. Reproduce

Scripts: `scripts/bench_cpp.py`, `scripts/benchmark_reference.py`, `scripts/eval_parity.py`,
`scripts/panoptic_metric.py`, `scripts/render_sequence_showcase.py`.
Evidence files under `evidence/sequence_showcase/`:
`foundationflow_cpp_sequence_showcase.mp4` (long-form 3:16 cut, 31+ s per task),
`preview_sequence_contact_sheet.jpg`, `sequence_showcase_manifest.json`, `validation_log.txt`,
`unit_tests.log`, `panels/`, and `sequence_evidence_pack.tar.gz` (17 raw output directories + all
benchmark JSON/logs).

Example C++ GPU benchmark command:

```bash
source ~/env.sh
~/ff/build-torch/ff_demo --weights ~/checkpoints/foundationflow/foundationflow_v1.ffweights \
  --image1 D/frame_00.png --image2 D/frame_01.png \
  --depth1 D/depth_00.npy --depth2 D/depth_01.npy --intrinsics D/intrinsics.txt \
  --depth-scale 2.0 --device cuda --repeats 5 --out-dir out
```

Limitations: GPU timing includes one warmup but not weight loading (outside `inference_ms`);
PyTorch timing excludes model construction; benchmark data splits are representative sample
sequences, not the official benchmark test sets; optional upstream CUDA correlation extension
was not compiled.
