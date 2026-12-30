# FoundationFlow vs a classic CV scene-flow pipeline

Both approaches take two RGB frames, two depth maps, and shared camera intrinsics `K`, and can
produce the same dense output contract: `flow2d` (pixels), `inverse_depth_change` (1/m),
`flow3d` (metres, frame-1 camera), and `depth2` (metres). This page compares the classical CV
route with the FoundationFlow model ported in this repository, then explains how the
performance/parity measurements here differ from the accuracy benchmarks in Appendix C of the
[FoundationFlow paper](https://arxiv.org/html/2612.02196) (and its Table 2).

## Classic CV scene-flow pipeline

A typical classical RGB-D scene-flow pipeline is explicit geometry plus optimization:

1. **Depth preparation** — hole filling, bilateral/edge-preserving filtering, temporal
   consistency, and rejection of invalid depth (zero, negative, NaN).
2. **2D motion** — dense variational or block-matching optical flow (e.g. Farnebäck, DIS,
   Lucas–Kanade), or sparse SIFT/ORB feature tracks with forward-backward checks.
3. **3D correspondences** — back-project frame-1 pixels with
   `X1 = Z1 K⁻¹ [u, v, 1]ᵀ`; obtain frame-2 points by warping/sampling `Z2` at the flow endpoint
   or by matching 3D point clouds.
4. **Rigid/camera motion** — fit the dominant rigid transform with Kabsch/Umeyama, PnP, ICP, or
   essential-matrix RANSAC; separate static background from moving objects by residual to the
   rigid model, with piecewise-rigid clustering or motion segmentation for non-rigid motion.
5. **Scene-flow decode and refinement** — estimate inverse-depth change
   `Δρ = 1/Z2 − 1/Z1` (from warped depth or a disparity change), compute
   `flow3d = X2 − X1` and `depth2`, then refine with robust costs, edge-aware filtering, or
   temporal tracking (Kalman/particle filters, optical-flow propagation).

Properties:

- No learned weights; every threshold, feature, residual, and optimizer is inspectable.
- Can be fast and low-memory on CPU at modest resolution; deterministic given fixed parameters.
- Accurate on textured scenes with clean, calibrated depth and mostly rigid motion.
- Fragile when texture is weak, depth has holes/noise or is mis-scaled, motion is large or
  non-rigid, objects are occluded/deforming, or moving foreground corrupts the global rigid fit.
- Lifting 2D optical flow to 3D with depth is especially sensitive to occlusion boundaries and
  depth discontinuities.

## FoundationFlow in this repo

FoundationFlow is a **learned recurrent scene-flow model with geometric components inside the
loop**. The C++ LibTorch port implements the released `foundationflow_v1.pth` inference graph
(see the [pipeline contract](pipeline-contract.md) for tensor-level details):

- **Frozen DINOv3 ViT-L/16 backbone** produces features at layers 4/11/17/23; a matching CNN +
  DINOv3 pyramid and a frame-1 context pyramid feed a recurrent decoder.
- **Recurrent projective-flow decoder** runs strides 16/8/4/2 with `[4, 5, 5, 6]` iterations,
  local correlation (`2` levels, radius `4`), depth-consistency residuals, a robust rigid-motion
  prior (`4` Gauss–Newton steps, used as input evidence rather than a hard constraint), and
  convex upsampling.
- **Training-free camera-motion fusion** (25 iterations, 1024 hypotheses, 20,000 samples,
  seed 0) replaces inverse-depth change on pixels explained by a global rigid motion with an
  empirical-Bayes estimate; this is a geometric postprocess, not a separate network.
- **Outputs:** dense `flow2d`, `inverse_depth_change`, `flow3d`, `depth2` through
  `FoundationFlow::predict`, `ff_demo`, and `ff_batch`.
- **Assets and deployment:** `foundationflow_v1.safetensors` (converted checkpoint, 466 tensors, 1209.8 MiB,
  config embedded and validated at load), CPU/CUDA LibTorch backend, no Python runtime at
  inference. Weights are not bundled and retain the upstream NVIDIA and DINOv3 licenses.

The rigid-fit and fusion stages look classical in isolation, but they do not replace the
network: FoundationFlow predicts dense flow and inverse-depth change jointly, using rigid motion
as a strong inductive bias. The core still consumes depth as an input; optional runtime depth
frontends (`da2`, `da3`, `foundationstereo`) can estimate it from RGB/stereo before the core,
but `precomputed` depth remains the default path used for reference comparisons.

## Practical differences

| Aspect | Classic CV | FoundationFlow (this repo) |
|---|---|---|
| Core mechanism | Explicit features/optical flow + robust geometry + depth warping/regularization | Frozen DINOv3 features + learned recurrent decoder + rigid-prior evidence + empirical-Bayes camera-motion fusion |
| Model assets | None / algorithm parameters | `foundationflow_v1.safetensors` (1209.8 MiB, 466 tensors, embedded config) |
| Inputs | Two RGB frames + `K` for 2D flow; depth needed for 3D flow/depth2 | Two RGB frames + two metric depth maps + `K`; missing/zero/NaN depth follows upstream semantics |
| Output contract | Can be made identical (`flow2d`, `inverse_depth_change`, `flow3d`, `depth2`) | Same four dense outputs via `SceneFlowResult` / `ff_demo` / `ff_batch` |
| Hardware | CPU-friendly, often low memory at modest resolution | CPU LibTorch works but is slow; CUDA is the practical path |
| Measured latency (this repo, A6000, resized first pair) | Not implemented/benchmarked here | **720–979 ms/pair** GPU FP32 across the six domains; **21.2 s** (KITTI) / **45.2 s** (DROID) CPU; host RSS 1.7 GiB GPU, 3.2–3.8 GiB CPU |
| Debuggability | High: inspect features, residuals, inliers, thresholds | Lower: features/weights are opaque; C++ graph, weight loader, rigid fit, and fusion are inspectable |
| Non-rigid / articulated motion | Hard: requires piecewise models or segmentation; global rigid fit breaks | Learned direct regression plus soft rigid prior; paper reports large gains on people/animals and articulated robots |
| Textureless / occlusion / noise | Feature starvation, bad matches, depth-edge bleeding, rigid-fit local minima | Learned priors help with textureless/occlusion cases, but output still depends on input depth and calibration |
| Failure modes | Bad depth, weak texture, large motion, rolling shutter, moving foreground, local minima | Fast motion/motion blur, reflections, depth-distribution shift, calibration errors, model/license/runtime constraints; no per-pixel uncertainty |
| Deployment contract | Code + parameters | safetensors weight/config validation, LibTorch runtime, optional camera-motion fusion flag, no Python at inference |
| Downstream compatibility | Any code consuming the four dense outputs could swap in a classical core | Existing viewers/demos consume the same output files; a classical implementation could replace the neural core only by reimplementing robust dense scene-flow logic and would trade away learned robustness |

## Our benchmark vs paper Appendix C evaluation benchmarks

Two different things are called “benchmark” in this repository:

1. **Appendix C / Table 2 of the paper** is an **accuracy evaluation suite**: 3,214
   ground-truth pairs across six benchmarks, benchmark-specific calibrated depth, valid-pixel
   masks, and benchmark-specific metrics. It reports zero-shot accuracy of one checkpoint
   trained on public data plus FFSD, compared with external baselines receiving the same input
   depth. The paper's runtime study (Sec. 5.4, Fig. 6) is separate: full-resolution KITTI and
   Spring pairs on one RTX 6000 Ada, median after warm-up (0.55 s KITTI, 4.11 s Spring for
   FoundationFlow).
2. **`docs/benchmarks.md` in this repo** is an **engineering parity, latency, and showcase
   benchmark**: C++ vs NVIDIA's official PyTorch implementation on identical inputs (CPU
   fixture + random-weight CI test; 6 CUDA pairs from the start of each 30 s showcase sequence),
   5-warmed-run latency/peak-memory measurements on an RTX A6000, a fair CPU baseline, and a
   1,650-pair finite-output video showcase. It does **not** claim Appendix C accuracy or
   leaderboard numbers; the paper's published numbers are included there only as context.

### Benchmark-by-benchmark mapping

| Benchmark | Paper Appendix C (Table S6 / C.1–C.7) | This repo's 30 s showcase / local checks | Difference |
|---|---|---|---|
| KITTI 2015 | 43 training pairs, frames 157–199, gap 1 frame; frozen FoundationStereo depth; all GT pixels; outlier rates D1/D2/Fl/SF with KITTI thresholds (>3 px and >5%); main SF; rectified `P_rect_02`; top 80 rows not scored | 30 s from KITTI raw `2011_09_26_drive_0014` sync `image_02` frames 0–300 (native 10 fps, gap 1), crop top 80 rows and resize 640×152; DA V2 Outdoor depth; 300 consecutive pairs; `depth_scale=0.19`; no GT scoring | Different source drive, no GT, resized input, learned depth instead of FoundationStereo, parity/timing only |
| Spring | 90 training-scene pairs (9 scenes × 10 frames), gap 1 frame; FoundationStereo half-res depth upsampled to 1920×1080; left-camera forward flow at image resolution (every second GT sample); SF-1px main; test GT private | 30 s from Spring train scenes `0012`/`0015`/`0032`/`0039`/`0017` left camera concatenated, 10 Hz samples from 24 fps, 301 frames / 300 pairs, resize 640×360, DA V2 Outdoor, per-frame intrinsics, `depth_scale=2.31`; no GT scoring | Not the official 9-scene split, resized, concatenated clips, DA V2 depth, no SF evaluation |
| ADT-Flow | 536 filtered pairs (of 630) from 7 Aria Digital Twin recordings; gaps 33, 100, 200 ms; **rendered** depth; scored static scene + rigid objects (human diagnostic); main EPE2D, plus EPE3D/<1 px; hidden/other-object matches rejected | Project Aria MPS public `sample.vrs` camera-rgb stream `214-1` first 30.0 s at native 5 Hz (200 ms gaps), rotated upright, 512×512, DA V2 Indoor depth, 150 pairs; `depth_scale=2.0`; no GT scoring | Public Aria sample is not an ADT-Flow benchmark recording; no rendered depth or ADT digital-twin GT/metrics |
| Dynamic Replica | 600 pairs: all 20 valid left-camera sequences × 10 evenly spaced frames × gaps 1/3/6 frames at 30 fps; rendered depth at 1280×720; scored dynamic people/animal pixels (visibility/boundary checks); main EPE3D averaged per pair then per sequence; EPE2D/<1 px also | 30 s from 3 valid left-camera sequences `06dcf6-3_obj_source_left`/`0cde48-3_obj_source_left`/`151c87-3_obj_source_left` (3×300 frames concatenated), 10 Hz (gap 3 frames at 30 fps), resize 640×360, exact annotation intrinsics, DA V2 Indoor depth, 300 pairs; no GT scoring | Only 3 of 20 sequences, concatenated, resized, DA V2 depth instead of rendered depth, no dynamic mask/EPE3D |
| Panoptic Studio | 1,590 pairs: all 106 TAPVid-3D videos × 5 frames × gaps 1/3/6 frames; TAPVid-3D 3D tracks as GT; MegaSaM depth scaled once per video; visible in-bounds tracks; main EPE2D averaged per video, EPE3D also | 30 s from 6 Panoptic activities (`basketball`, `boxes`, `football`, `juggle`, `softball`, `tennis`) × 150 frames from Dynamic 3D Gaussians, 10 Hz (gap 3 at 30 fps), 640×360, per-frame camera-1 intrinsics, DA V2 Indoor depth, 300 pairs. Legacy 3-pair TAPVid sample check: EPE2D 0.818 px on 505 points, EPE3D 60.8 mm | Showcase is not the 106-video TAPVid-3D split; legacy sample is only 3 pairs/505 points and uses DA V2 depth without MegaSaM scale calibration |
| DROID-Flow | 355 filtered pairs (of 360) from 61 successful DROID episodes (9 labs), gaps 1/3/6 frames; frozen FoundationStereo depth; GT from MuJoCo-posed Franka FR3 + Robotiq gripper + wrist ZED Mini; scored moving robot pixels (≥2 px motion); main EPE2D, plus EPE3D/<1 px; moving robot roughly 10/30/50 px at gaps | 30 s from DROID raw 1.0.1 left-eye stereo clips of 3 episodes (`IRIS+85a5958f…`, `AUTOLab+84bd5053…`, `ILIAD+7ae1bcff…`) concatenated at 60 fps, 10 Hz (gap 6 frames = 100 ms), resize 640×360, per-episode scaled intrinsics, DA V2 Indoor depth, 300 pairs; no robot GT scoring | Not the DROID-Flow split, different episodes/depth/scale, no MuJoCo robot mask or moving-robot metric |

### What the numbers mean

- **Paper Table 2 / Appendix C zero-shot FoundationFlow numbers** (published context in
  `docs/benchmarks.md`; not recomputed here): KITTI D2/Fl/SF **3.87 / 4.23 / 5.51**; Spring
  **9.97 / 7.28 / 13.71**; ADT-Flow EPE2D **0.760 px**, EPE3D 5.77 mm, <1 px 83.54%;
  Dynamic Replica EPE2D **0.347 px**, EPE3D 1.48 mm, <1 px 95.27%; Panoptic EPE2D **1.148 px**,
  EPE3D 24.36 mm, <1 px 71.75%; DROID-Flow EPE2D **2.611 px**, EPE3D 3.26 mm, <1 px 42.04%.
  These are **against ground truth** on Appendix C's scored pixels.
- **This repo's parity numbers** are **against NVIDIA's official PyTorch implementation on
  the same inputs**, not against GT. On the six pairs from the start of the new showcase sequences (CUDA FP32,
  A6000): `flow2d` MAE mean **1.71e-4 px** (median 7.50e-5), implementation EPE2D **2.91e-4
  px**, `inverse_depth_change` MAE 3.41e-7 1/m, `flow3d` MAE 1.15e-5 m, `depth2` MAE
  1.83e-5 m (`evidence/sequence_showcase/parity_long_sequences.json`). The JSON field named
  `epe2d_mean_px` in `scripts/eval_parity.py` is the norm of C++ minus PyTorch flow, **not**
  ground-truth EPE2D.
- **Other parity evidence:** CPU DROID fixture `flow2d` MAE **1.97e-6 px**
  (`evidence/showcase/parity_report.txt`); random-weight upstream parity max abs difference
  **1.07e-4** across fusion/no-fusion outputs (`evidence/showcase/random_weights_parity.json`).
- **Showcase:** 1,650 consecutive C++ pair inferences (6 × 30.0 s real sequences); all four
  outputs finite; no accuracy metric is computed because the showcase uses DA V2 Metric Small
  depth and has no benchmark GT masks.
- **Latency (this repo, RTX A6000 48 GB, resized first pair, 5 warmed runs):** C++ CUDA
  720–979 ms vs PyTorch CUDA FP32 849–1143 ms; geometric-mean speedup 1.17× vs PyTorch FP32,
  1.35× vs PyTorch BF16 (BF16 timings vary by domain); CPU LibTorch 21.2 s KITTI / 45.2 s
  DROID vs PyTorch CPU 19.1 s / 42.0 s (one warm-up + 3 timed runs).
- **Why latency is not comparable to paper Sec. 5.4/Fig. 6:** paper times full-resolution
  KITTI (without top 80 rows) and Spring (1920×1080) on an RTX 6000 Ada using the compiled
  correlation CUDA kernel; this repo times resized 640×152/640×360/512×512 inputs on an A6000
  using the grid_sample correlation fallback. The paper also includes peak memory per pair for
  all methods; our table reports PyTorch allocator peaks and C++ host RSS, with C++ device
  memory measured separately on an earlier warmed run (~4.3 GiB total via `nvidia-smi`).

### Configurations and aggregation differences

| Aspect | Paper Appendix C | This repo |
|---|---|---|
| Total pairs | 3,214 benchmark pairs (43 + 90 + 536 + 600 + 1,590 + 355) | 1,650 showcase pairs over 30 s per task (no GT) + 6 parity pairs + 1 CPU fixture pair + 3 legacy Panoptic sample pairs |
| Pair construction | Benchmark-specific gaps 1 frame (KITTI/Spring), 33/100/200 ms (ADT), 1/3/6 frames (DR/Panoptic/DROID) | Mostly 10 Hz sampling (KITTI native 10 fps gap 1; DR/Panoptic gap 3 at 30 fps; DROID gap 6 at 60 fps; Aria native 5 Hz = 200 ms); Spring/DR/Panoptic/DROID concat clips |
| Resolution | Benchmark-prepared native resolution (Spring 1920×1080; DR 1280×720; KITTI without top 80 rows; etc.) | Resized to 640×152 (KITTI), 640×360 (Spring/DR/Panoptic/DROID), 512×512 (Aria) for showcase/latency |
| Input depth | Frozen FoundationStereo (KITTI/Spring/DROID), rendered (ADT/DR), scaled MegaSaM per video (Panoptic) | Depth Anything V2 Metric Small (outdoor for KITTI/Spring; indoor for others), offline only; `depth_scale` 0.19/2.31/2.0 |
| GT / scored pixels | Official GT with benchmark-specific valid masks (e.g., DR dynamic/visibility, ADT rigid, DROID moving robot, KITTI/Spring sparse GT) | No GT in showcase; parity over all finite pixels; only legacy 3-pair Panoptic sample uses TAPVid tracks (505 points) |
| Metrics | SF outliers (KITTI/Spring), EPE2D/EPE3D/<1 px with per-pixel except DR pair→sequence and Panoptic video aggregation | Parity MAE/EPE vs PyTorch (not GT), latency, memory, finite checks |
| Baselines | External learned methods with same depth; classical/optical-flow lifting comparisons reported | Only upstream PyTorch FoundationFlow reference and CPU/GPU timings; no classical CV baseline implemented or run here |
| Reproduction cost | Large/access-restricted datasets and tools (FoundationStereo, Spring 95 GB, ADT-Flow access-restricted 64.5 GB, DR 26 GB, MegaSaM/TAPIP3D, DROID MuJoCo/SAM2) | Short cloud A6000 run downloads only 30 s sequences and DA V2 depth; compact tracked logs/JSON evidence |

**Bottom line:** the paper's Appendix C is the authoritative accuracy evaluation and the source
of the zero-shot numbers; this repository's benchmark is an implementation/parity and
performance benchmark of the C++ port plus a 30 s real-sequence showcase. It intentionally does
not claim Appendix C accuracy without running the official benchmark data, depth, masks, and
metrics. A classical CV pipeline could in principle replace the neural core behind the same
output contract, but a fair accuracy/latency comparison would need to run both on the same
Appendix C pairs and reported metrics; that experiment is not part of this repository yet.

## References

- FoundationFlow paper: <https://arxiv.org/html/2612.02196> — Table 2, Sec. 5.4/Fig. 6,
  Appendix C (Table S6, metrics C.1, benchmarks C.2–C.7), Appendix D (evaluation details).
- Upstream code: <https://github.com/nvidia-isaac/FoundationFlow> at commit
  `62f8dfbddf5872aba05513385640edcb49d37aca`.
- Repo parity/performance details: [`docs/benchmarks.md`](benchmarks.md),
  [`docs/showcase.md`](showcase.md), [`docs/pipeline-contract.md`](pipeline-contract.md).
