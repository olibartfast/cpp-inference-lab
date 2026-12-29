# Benchmarks, parity, and speedups

This page records what was measured on the C++ engine, what upstream reference numbers mean,
and the exact commands/artifacts. The long-sequence parity, GPU, and fair CPU timing runs below
were executed on an ephemeral NVIDIA Brev host (`<ephemeral-instance>`, `massedcompute_A6000_plus`:
RTX A6000 48 GB, 12 vCPU, 62 GiB host RAM, driver 595.91.07, CUDA 12.8, PyTorch/LibTorch
2.8.0, g++ 11.4, Release build with `-Werror`). The instance was deleted after copying evidence;
raw logs and JSON are in `evidence/sequence_showcase/`. Earlier 17-pair sequence evidence was
purged from Git history and published as
[`sequence_evidence_pack_legacy_17pairs.tar.gz`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/sequence_evidence_pack_legacy_17pairs.tar.gz)
in the [`showcase-2026-12-28` release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28).
Generated showcase media and raw archives are kept outside Git and distributed through that
release.

For how these engineering parity/latency benchmarks differ from the paper's Appendix C
accuracy evaluation benchmarks (and from a classical CV pipeline), see
[`docs/foundationflow-vs-classic-cv.md`](foundationflow-vs-classic-cv.md).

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

## 2. Measured C++ parity vs PyTorch (new 30 s sequence pairs, FP32, A6000)

Pair `pair_0000` from each new 30.0 s task sequence (6 pairs total; identical images, depth
maps, intrinsics, and `depth_scale`) was run through both the C++ CUDA engine and the pinned
upstream PyTorch model on CUDA (FP32). `scripts/eval_parity.py` enforces thresholds, fails on
missing representations, empty comparisons, non-finite outputs, or threshold breaches, and
writes `passed`, `thresholds`, and `failures` into `parity_long_sequences.json`
(`passed=True`, failures=[]). Evidence:
`parity_long_sequences.json`, `parity_long_sequences.log`; upstream references were collected
for the validation archive
[`long_sequence_evidence_pack.tar.gz`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/long_sequence_evidence_pack.tar.gz)
(not committed to Git; published in the
[`showcase-2026-12-28` release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28)).

| Domain | Pairs | `flow2d` MAE px | EPE2D px | `inverse_depth_change` MAE (1/m) | `flow3d` MAE m | `depth2` MAE m |
|---|---:|---:|---:|---:|---:|---:|
| KITTI 2015 | 1 | 0.00071 | 0.00125 | 4.37e-07 | 6.12e-05 | 9.87e-05 |
| Spring | 1 | 0.00003 | 0.00005 | 4.54e-08 | 1.18e-06 | 2.06e-06 |
| ADT-Flow (Aria) | 1 | 0.00007 | 0.00011 | 6.36e-07 | 3.38e-06 | 4.54e-06 |
| Dynamic Replica | 1 | 0.00004 | 0.00006 | 1.65e-07 | 7.98e-07 | 1.16e-06 |
| Panoptic Studio | 1 | 0.00009 | 0.00015 | 1.79e-07 | 1.72e-06 | 2.64e-06 |
| DROID-Flow | 1 | 0.00008 | 0.00013 | 5.84e-07 | 7.24e-07 | 7.85e-07 |
| **All 6 pairs (mean)** | **6** | **0.00017** | **0.00029** | **3.41e-07** | **1.15e-05** | **1.83e-05** |

- **Regenerated DROID demo fixture (CPU FP32, 640×352, pinned upstream 62f8dfb/checkpoint
  6e07176e…6389):** `evidence/showcase/parity_report.txt` records `flow2d` MAE **1.97e-6 px**
  (median 1.02e-6, p99 1.34e-5, max 1.45e-3), `inverse_depth_change` MAE 6.5e-8 1/m, `flow3d`
  MAE 6.6e-9 m, `depth2` MAE 7.4e-9 m. The previous 0.0379 px value came from a stale fixture
  that did not reproduce against the pinned upstream; after regeneration the C++ engine matches
  to floating-point precision.
- **Gated-weight-free upstream parity (`tests/parity/random_weights_parity.py`, CI):** fixed
  random initialization + FFW1 v2 conversion; fusion and no-fusion outputs, missing/NaN depth.
  Seed `1234`, `passed=True`, max absolute difference
  **1.07e-04**, minimum finite fraction 0.9999, identical NaN masks across all 8
  comparisons (`evidence/showcase/random_weights_parity.json`).

## 3. Earlier Panoptic Studio sample metric (legacy, not the 30 s sequence)

An earlier 3-pair TAPVid-3D rc5 `basketball_1` check on frames 44→47→50→53 (505 valid tracked
points, stored in `evidence/showcase/panoptic_metric.json`) measured EPE2D mean **0.818 px**
(77.8% < 1 px) and EPE3D 60.8 mm using Depth Anything V2 metric depth without MegaSaM scale
calibration. It is a sample sequence check, not the 1,590-pair benchmark split and not part of
the new 30.0 s Panoptic sequence above.

## 4. Measured GPU speedups and memory (pair_0000, 5 warmed runs, A6000)

Timing methodology: C++ uses `ff_demo --repeats 5` after one in-process warmup (median reported);
PyTorch uses `scripts/benchmark_reference.py` with the same input pair, one warmup then 5 timed
runs. Both use the PyTorch-level correlation fallback (upstream's optional compiled
`foundationflow_correlation` CUDA extension is not built on this host; the C++ port likewise
uses the grid_sample correlation fallback). Active GPU allocation for PyTorch is
`torch.cuda.max_memory_allocated` / `max_memory_reserved`; C++ host RSS is from `/usr/bin/time`. C++ device memory was measured on an earlier warmed run
on the same GPU model at ~4.3 GiB total device used via `nvidia-smi` (including CUDA
context/allocator reservations); this run's C++ host RSS is in the table.

| Domain (pair_0000) | C++ CUDA FP32 (ms) | C++ no-fusion (ms) | PyTorch GPU FP32 (ms) | PyTorch GPU BF16 (ms) | Speedup vs PyTorch FP32 | Speedup vs PyTorch BF16 | PyTorch peak alloc / reserved (MiB) | C++ host RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KITTI 2015 (640×152) | 720 | 615 | 849.1 | 1310.2 | **1.18×** | 1.82× | 1955 / 2042 | 1716 |
| Spring (640×360) | 979 | 804 | 1044.8 | 1339.2 | **1.07×** | 1.37× | 2422 / 2802 | 1718 |
| ADT-Flow (Aria) (512×512) | 942 | 812 | 1052.6 | 1277.9 | **1.12×** | 1.36× | 2555 / 2922 | 1718 |
| Dynamic Replica (640×360) | 860 | 754 | 1143.0 | 970.8 | **1.33×** | 1.13× | 2422 / 2984 | 1718 |
| Panoptic Studio (640×360) | 867 | 912 | 1009.3 | 1107.7 | **1.16×** | 1.28× | 2418 / 2922 | 1718 |
| DROID-Flow (640×360) | 855 | 805 | 1008.3 | 1081.2 | **1.18×** | 1.26× | 2418 / 2922 | 1718 |

- **Geometric-mean GPU speedup vs PyTorch CUDA FP32:** **1.17×** (range 1.07–1.33×).
- **Geometric-mean GPU speedup vs PyTorch CUDA BF16:** **1.35×** (range 1.13–1.82×).
- Camera-motion fusion vs no-fusion median differences ranged from -45 to 175 ms across
  the six domains (one negative value reflects process/clock noise; typical fusion cost was +50–175 ms).
- Peak GPU allocation: PyTorch `max_memory_allocated` 1955–2555 MiB
  (1.91–2.50 GiB), reserved 2042–2984 MiB
  (1.99–2.91 GiB); C++ host RSS 1716–1718 MiB.

### Fair CPU baseline (one warmup + 3 timed runs, same host)

Both engines now use one warmup inference before timing and `--repeats 3` (individual timed
runs shown in parentheses). Jobs are `pair_0000` for KITTI and DROID from the new sequences.
The `PyTorch/C++` column is PyTorch CPU time divided by C++ CPU time; the next column is C++
CPU / C++ CUDA latency from the GPU table.

| Input | C++ CPU FP32 median ms (runs) | PyTorch CPU FP32 median ms (runs) | PyTorch/C++ | C++ CPU/CUDA | C++ RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| KITTI 2015 pair_0000 (640×152) | 21222 (20936, 21222, 21348) | 19104 (19104, 18430, 19251) | 0.90× | 29.5× | 3180 |
| DROID-Flow pair_0000 (640×360) | 45188 (45040, 45188, 46507) | 42031 (42031, 41800, 44086) | 0.93× | 52.9× | 3776 |

On CPU alone the functional LibTorch C++ port is close to PyTorch eager (no custom
kernels/threading tuning yet); the CUDA path is **~29–53× faster than the C++ CPU path**.
This is an important result: the speedup comes from running the C++ engine on CUDA (avoiding
Python dispatch overhead and using the same ATen kernels), not from CPU kernels.

## 5. Reproduce

Scripts: `scripts/prepare_long_showcase.py`, `scripts/showcase_depth_batch.py`,
`scripts/build_long_jobs.py`, `scripts/render_long_sequence_showcase.py`,
`scripts/make_long_contact_sheet.py`, `scripts/bench_cpp.py`, `scripts/benchmark_reference.py`,
`scripts/eval_parity.py`, `tests/parity/random_weights_parity.py`.

Tracked evidence under `evidence/sequence_showcase/`: `sequence_showcase_manifest.json`,
`validation_log.txt`, `unit_tests.log`, `long_infer.log`, `long_output_sanity.json`,
`parity_long_sequences.json`, and benchmark JSONs/logs.

Generated media and raw archives are kept outside Git and published in the
[`showcase-2026-12-28` release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28):
the [showcase video](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/foundationflow_cpp_long_sequence_showcase.mp4),
[contact sheet](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/preview_sequence_contact_sheet.jpg),
[panels](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/long_sequence_panels.tar.gz),
and the
[validation archive](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/long_sequence_evidence_pack.tar.gz)
(raw outputs for representative pairs, upstream parity references, logs/JSONs). The archive's
SHA-256 is in `validation_log.txt`.

Example C++ GPU benchmark command:

```bash
source ~/env.sh
~/ff/build-torch/ff_demo --weights ~/checkpoints/foundationflow/foundationflow_v1.ffweights \
  --image1 D/frame_0000.png --image2 D/frame_0001.png \
  --depth1 D/depth_0000.npy --depth2 D/depth_0001.npy --intrinsics D/intrinsics_0000.txt \
  --depth-scale 2.0 --device cuda --repeats 5 --out-dir out
```

Limitations: GPU timing includes one warmup but excludes weight loading (outside
`inference_ms`); PyTorch timing excludes model construction; benchmark sequences are
representative 30 s sample sequences, not the official benchmark test sets; optional upstream
CUDA correlation extension was not compiled. The long showcase processes 1,650 pairs; the
time/memory table uses one warmed pair per domain, and the manifest records all 1,650 per-pair
C++ timings. The measured showcase used offline Depth Anything V2 depth maps. Runtime depth
switching (`da2`, `da3`, `foundationstereo`) is implemented in `ff_demo`/`ff_batch` and
documented in `docs/depth-frontends.md`; `ff_batch` reports depth time separately as
`DEPTH <job> depth_ms <ms>`, and no re-benchmark of the runtime depth backends has been run yet.
