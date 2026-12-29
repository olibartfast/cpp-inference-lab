# Multi-domain C++ showcase

The C++ LibTorch engine (`ff_batch` / `FoundationFlow::predict`) was run on **30.0 seconds of
real consecutive video sequence for every one of the six FoundationFlow tasks**. Each task
processed 30.0 s of source video through the C++ engine to produce dense updates of all four
public outputs: `flow2d`, `inverse_depth_change`, `flow3d`, and `depth2`.

## 30-second real-sequence showcase (current)

Generated showcase media (MP4 videos, JPG panels/contact sheets) and raw-output archives are
kept outside Git; only source, manifests, logs, and JSON/text evidence are tracked. They are
published in the
[`showcase-2026-12-28` GitHub Release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28).

- **Video:** [`foundationflow_cpp_long_sequence_showcase.mp4`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/foundationflow_cpp_long_sequence_showcase.mp4)
  (**3:21.6 / 201.6 s**, 6,048 frames, 1280×720, 30 fps, H.264; 201.6 s total with intro/outro).
- **Per-task processing:** six 30.0 s task sequences built from real consecutive source
  frames (concatenated clips where noted below), **1,656 source frames** and **1,650
  consecutive C++ pair inferences** in total. KITTI, Spring, Dynamic Replica,
  Panoptic Studio, and DROID are sampled at 10 Hz (**301 frames → 300 pairs** each); Project
  Aria's public stream is native 5 Hz (**151 frames → 150 pairs** over the same 30.0 s).
- **Rendering timing:** each task segment is a 2.0 s title card + **30.0 s of source-sequence
  playback** (3 video frames per 10 Hz pair; 6 video frames per 5 Hz pair, so wall-clock
  playback matches the source timing) + 8 black transition frames = **32.27 s**. Intro (3.0 s)
  + 6 × 32.27 s + outro (5.0 s) = **201.6 s**.
- **No synthetic/interpolated model outputs:** every one of the 1,650 consecutive frame pairs
  was inferred by the C++ engine with FFW1 v2 weights on an RTX A6000 (`--device cuda`, FP32).
  The renderer only plays back the cached dense C++ outputs with input-frame overlays,
  `flow2d` particles/arrows, per-output colormaps, value ranges, timestamps, and progress.
- **Contact sheet / panels:** [`preview_sequence_contact_sheet.jpg`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/preview_sequence_contact_sheet.jpg)
  and [`long_sequence_panels.tar.gz`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/long_sequence_panels.tar.gz)
  (six time-stamped panels per task).
- **Manifest / logs:** `evidence/sequence_showcase/sequence_showcase_manifest.json`,
  `validation_log.txt`, `unit_tests.log`, `long_infer.log`, `long_output_sanity.json`.
- **Parity / benchmarks:** `evidence/sequence_showcase/parity_long_sequences.json` and the
  benchmark JSONs under `evidence/sequence_showcase/`; summary in `docs/benchmarks.md`.
- **Evidence archive:** [`long_sequence_evidence_pack.tar.gz`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/long_sequence_evidence_pack.tar.gz)
  (compact raw-output/benchmark archive; SHA-256 `19e01b34f2a93d80206115a9fdf9118dc20d28452d6672261699dd317ede39ee`,
  also recorded in `validation_log.txt`) is kept out of Git history and published in the
  release. See `docs/benchmarks.md` and `THIRD_PARTY_NOTICES.md`.

| # | Domain | Real source sequence (30.0 s task clip) | Source fps | Sampling | Frames | C++ pairs | Frame source preprocessing |
|---|---|---|---|---:|---:|---:|---|
| 01 | KITTI 2015 · driving | KITTI raw `2011_09_26_drive_0014` sync `image_02`, frames 0–300 | 10 | 10 Hz | 301 | 300 | Top 80 rows crop, resize 640×152; `depth_scale` 0.19 |
| 02 | Spring · animation | Spring train scenes `0012`/`0015`/`0032`/`0039`/`0017` left camera concatenated | 24 | 10 Hz | 301 | 300 | Resize 640×360; per-frame intrinsics ÷ 3; `depth_scale` 2.31 |
| 03 | ADT-Flow · egocentric | Project Aria MPS public `sample.vrs`, camera-rgb stream `214-1`, first 30.0 s | 5 | 5 Hz native | 151 | 150 | Rotated 90° CW upright, resize 512×512; rotated intrinsics; `depth_scale` 2.0 |
| 04 | Dynamic Replica · indoor dynamic | Dynamic Replica valid left camera, 3 sequences × 300 frames concatenated: `06dcf6-3_obj_source_left`, `0cde48-3_obj_source_left`, `151c87-3_obj_source_left` | 30 | 10 Hz | 301 | 300 | Resize 640×360; exact per-frame intrinsics from annotations (×0.5); `depth_scale` 2.0 |
| 05 | Panoptic Studio · human motion | Dynamic 3D Gaussians release `basketball`/`boxes`/`football`/`juggle`/`softball`/`tennis`, 6×150 frames concatenated | 30 | 10 Hz | 301 | 300 | 640×360; per-frame camera-1 intrinsics; `depth_scale` 2.0 |
| 06 | DROID-Flow · robotics | DROID raw 1.0.1 left-eye stereo clips from 3 episodes: `IRIS+85a5958f+2023-07-05-14h-49m-05s`, `AUTOLab+84bd5053+2023-10-07-19h-19m-26s`, `ILIAD+7ae1bcff+2023-06-04-19h-27m-24s` | 60 | 10 Hz | 301 | 300 | Resize 640×360; per-episode scaled left-eye intrinsics; `depth_scale` 2.0 |
| | **Total** | **six real 30.0 s sequences** | | | **1,656** | **1,650** | |

For Dynamic Replica, the 30.0 s task clip is all 300 frames of three 10.0 s valid left-camera
sequences concatenated at native 30 fps (900 source frames = 30.0 s); the exact per-frame
intrinsics are decoded from `frame_annotations_valid.jgz` and scaled to 640×360. The earlier
preview video was a promotional montage, so the final evidence uses continuous valid sequences.

The offline depth input for every frame was produced on Brev by Depth Anything V2 Metric Small
(`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` for KITTI/Spring; indoor variant
for Aria, Dynamic Replica, Panoptic, and DROID) using `scripts/showcase_depth_batch.py`. Depth
Anything V2 is offline demo prep only; the C++ engine consumes the resulting metric depth maps.
All 1,650 C++ pair outputs passed the finite-output check and are recorded in
`long_output_sanity.json`; per-pair inference times are in the manifest and `long_infer.log`.

**Runtime depth switching:** `ff_demo` and `ff_batch` can now select `precomputed`, Depth
Anything V2 (`da2`), Depth Anything V3 metric (`da3`), or FoundationStereo (`foundationstereo`)
at runtime without rebuilding; see `docs/depth-frontends.md`. This showcase video was rendered
with the offline DA V2 path and has not yet been regenerated with the runtime depth backends.
FoundationStereo is stereo-only and applies only where rectified left/right pairs and a baseline
exist; DA3Metric-Large covers all six domains as a monocular metric model.

### Per-domain manifest summary

| Domain | Source frames | C++ pairs | Sequence playback | Segment length | C++ inference median / total |
|---|---:|---:|---:|---:|---:|
| KITTI 2015 | 301 frames @ 10 Hz (10.0 fps source) | 300 | 30.0 s (3 video frames/pair) | 32.27 s | 622 ms / 187.5 s |
| Spring | 301 frames @ 10 Hz (24.0 fps source) | 300 | 30.0 s (3 video frames/pair) | 32.27 s | 859 ms / 262.8 s |
| ADT-Flow · Aria | 151 frames @ 5 Hz (5.001 fps source) | 150 | 30.0 s (6 video frames/pair) | 32.27 s | 920 ms / 142.7 s |
| Dynamic Replica | 301 frames @ 10 Hz (30.0 fps source) | 300 | 30.0 s (3 video frames/pair) | 32.27 s | 949 ms / 285.1 s |
| Panoptic Studio | 301 frames @ 10 Hz (30.0 fps source) | 300 | 30.0 s (3 video frames/pair) | 32.27 s | 908 ms / 270.4 s |
| DROID-Flow | 301 frames @ 10 Hz (60.0 fps source) | 300 | 30.0 s (3 video frames/pair) | 32.27 s | 871 ms / 265.2 s |
| **Total** | **1,656 frames** | **1,650** | **6 × 30.0 s = 180.0 s** | **193.62 s** | **1413.8 s compute** |

### Reproduction outline (ephemeral NVIDIA Brev RTX A6000)

The host (RTX A6000 48 GB, 12 vCPU, 62 GiB RAM, CUDA 12.8, PyTorch/LibTorch 2.8.0+cu128) was
closed immediately after copying the compact evidence back locally. Input data was downloaded
and prepped only on that ephemeral host; no remote state was assumed to survive.

```bash
source ~/env.sh

# 1. Download/prepare the six consecutive source sequences (30 s each)
~/ffenv/bin/python ~/ff/scripts/prepare_long_showcase.py \
  --stage-dir ~/stage --out-root ~/stage/seq_inputs

# 2. Offline metric-depth preparation for all frames
~/ffenv/bin/python ~/ff/scripts/showcase_depth_batch.py \
  --model-id depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf \
  --dirs ~/stage/seq_inputs/kitti ~/stage/seq_inputs/spring --batch-size 4
~/ffenv/bin/python ~/ff/scripts/showcase_depth_batch.py \
  --model-id depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf \
  --dirs ~/stage/seq_inputs/adt ~/stage/seq_inputs/dynrep \
         ~/stage/seq_inputs/panoptic ~/stage/seq_inputs/droid --batch-size 4

# 3. Build the C++ engine (Release, -Werror) and run its tests
#    (the original showcase run had 28 tests; the current suite has 34)
cmake --build ~/ff/build-torch -j4
~/ff/build-torch/tests/unit_tests

# 4. Build per-domain TSV job lists and run all 1,650 C++ pairs once (CUDA FP32)
~/ffenv/bin/python ~/ff/scripts/build_long_jobs.py \
  --inputs-root ~/stage/seq_inputs --out-dir ~/long_jobs
# ff_batch was run per domain (jobs_<domain>.tsv) with:
#   ff_batch --weights foundationflow_v1.ffweights --jobs jobs_<domain>.tsv \
#            --out-root ~/long_out --device cuda --skip-existing

# 5. Render the 201.6 s video, contact sheet, and time-stamped panels
~/ffenv/bin/python ~/ff/scripts/render_long_sequence_showcase.py \
  ~/long_out ~/stage ~/long_video/foundationflow_cpp_long_sequence_showcase.mp4 \
  ~/long_infer.log ~/bench/bench_summary.json
~/ffenv/bin/python ~/ff/scripts/make_long_contact_sheet.py \
  ~/long_video/foundationflow_cpp_long_sequence_showcase.mp4 \
  ~/long_out/sequence_showcase_manifest.json \
  ~/long_out/preview_sequence_contact_sheet.jpg ~/long_out/panels
```

### Parity and verification

- **Long-sequence parity (new inputs):** 6 pairs passed (`passed=True`, failures=[]): `flow2d` MAE mean **0.00017 px** (median 0.00007), EPE2D **0.00029 px**, `inverse_depth_change` MAE **3.41e-07 1/m**, `flow3d` MAE **1.15e-05 m**, `depth2` MAE **1.83e-05 m**.
- **Regenerated DROID demo fixture parity (CPU FP32, 640×352):** after regenerating
  `tests/fixtures/demo_640_fp32` from the pinned upstream commit/checkpoint,
  `evidence/showcase/parity_report.txt` records `flow2d` MAE **1.97e-6 px** (median 1.02e-6,
  p99 1.34e-5, max 1.45e-3), `inverse_depth_change` MAE 6.5e-8 1/m, `flow3d` MAE 6.6e-9 m,
  `depth2` MAE 7.4e-9 m. The earlier 0.0379 px value was a stale fixture that did not
  reproduce against the current pinned upstream; the regenerated fixture matches C++ to
  floating-point precision.
- **Gated-weight-free upstream parity (CI):** `tests/parity/random_weights_parity.py` builds
  the pinned upstream model with fixed random initialization, converts it to FFW1 v2, and
  compares both fusion and no-fusion outputs including missing/NaN depth. Local run at seed
  1234: all 8 output comparisons passed, max absolute difference **1.07e-4**, identical NaN
  masks (`evidence/showcase/random_weights_parity.json`). CI runs this on every push/PR.
- **Unit tests:** the showcase-run build passed 28/28 C++ tests. The current integrated build
  adds 6 runtime depth-frontend tests and passes 34/34, including weight-loader hardening
  (truncated/overflow/misaligned/overlapping/duplicate/missing/unexpected/config validation),
  too-small input and intrinsics rejection, Fortran-order `.npy` rejection, 16-bit depth PNG
  enforcement, write-failure handling, and fusion local-RNG determinism. A synthetic ONNX
  smoke test (`tests/parity/depth_runtime_smoke.py`) verifies runtime switching among `da2`,
  `da3`, and `foundationstereo` without downloading weights.

### Benchmarks

See `docs/benchmarks.md` for the measured GPU/CPU latency, speedups, memory, and all
upstream-parity tables (including the fresh fair CPU benchmark and the 6-domain long-sequence
GPU benchmark), and `docs/foundationflow-vs-classic-cv.md` for the difference between these
engineering benchmarks and the paper's Appendix C evaluation benchmarks (plus a classic-CV
pipeline comparison).

## Earlier single-pair showcase (legacy)

The earlier static-pair showcase remains documented for reference:

- **Video:** [`foundationflow_cpp_showcase.mp4`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/foundationflow_cpp_showcase.mp4) (52 s, 1280×720, 30 fps, H.264)
- **Contact sheet:** [`preview_contact_sheet.jpg`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/preview_contact_sheet.jpg)
- **Manifest / logs:** `evidence/showcase/showcase_manifest.json`,
  `evidence/showcase/validation_log.txt`, `evidence/showcase/parity_report.txt`
- **Evidence archive:** [`showcase_evidence_pack.tar.gz`](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/showcase_evidence_pack.tar.gz)
  (legacy raw outputs, panels, manifest, logs, and unit-test/parity reports; purged from Git
  history and published in the
  [`showcase-2026-12-28` release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28))

Its six input samples were KITTI 2015 training pair `000000_10/11`, Spring train scene `0012`
frames `0030/0031`, Project Aria ADT test `video.vrs` frames 0/1, Dynamic Replica preview
frames 150/156, TAPVid-3D `basketball_1` frames 44/45, and the upstream DROID demo pair.
Those single pairs are superseded by the 30.0 s real-sequence showcase above.

## Licensing and provenance

Source sequence provenance is detailed in `THIRD_PARTY_NOTICES.md`: KITTI raw (cvlibs.net),
Spring train (DaRUS doi:10.18419/darus-3376), Project Aria MPS public sample (Project Aria
terms), Dynamic Replica valid left-camera sequences (CC BY-NC 4.0), Panoptic Studio / Dynamic
3D Gaussians (Panoptic Studio terms), and DROID raw 1.0.1 (CC BY 4.0). Original C++ port code is MIT
(`LICENSE`); upstream FoundationFlow code/weights remain under
`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`; DINOv3 weights under
`LICENSES/DINOv3-LICENSE.md`. Showcase media are for non-commercial research demonstration;
source datasets are not redistributed beyond rendered/derived evidence.
