# Multi-domain C++ showcase

The C++ LibTorch engine (`ff_demo` / `FoundationFlow::predict`) was run on video sequences
across all six FoundationFlow output domains to produce a demo showcase of the four public
outputs: `flow2d`, `inverse_depth_change`, `flow3d`, and `depth2`.

## Video-sequence showcase (current)

- **Video:** `evidence/sequence_showcase/foundationflow_cpp_sequence_showcase.mp4`
  (**3:16.5 / 196.5 s**, 1280×720, 30 fps, H.264; 6 video sequences, 23 frames, **17 consecutive
  C++ pair inferences**, CUDA path of the C++ engine on an RTX A6000).
  Each task/domain runs for **31.0–31.5 s**: 3 s title card with the sequence filmstrip, then
  per pair a 3.8–5.6 s animated `flow2d`-particle/input-crossfade phase, a 4.7–7.0 s
  four-output focus tour (`flow2d` → `inverse_depth_change` → `flow3d` → `depth2` with
  range values), and a full overview before the next pair (see `seconds_per_task` and
  `pacing` in `sequence_showcase_manifest.json`).
- **Contact sheet:** `evidence/sequence_showcase/preview_sequence_contact_sheet.jpg`
- **Panels:** `evidence/sequence_showcase/panels/` (one rendered frame per C++ pair)
- **Manifest / logs:** `evidence/sequence_showcase/sequence_showcase_manifest.json`,
  `validation_log.txt`, `unit_tests.log`
- **Evidence pack:** `evidence/sequence_showcase/sequence_evidence_pack.tar.gz` (all 17 raw
  output directories + benchmark/parity JSONs + panels + logs)
- **Benchmarks and speedups:** `docs/benchmarks.md` (GPU/CPU speedups, PyTorch parity,
  Panoptic sample metric, memory, and upstream published reference table)

| # | Domain | Sequence frames | C++ pairs | Showcase segment | Frame source |
|---|---|---|---:|---:|---|
| 01 | KITTI 2015 · driving | 4 frames (`10,11,12,13`) | 3 | 31.5 s | KITTI raw `2011_09_26_drive_0001` sync `image_02` (crop 80 rows, 640×152) |
| 02 | Spring · animation | 4 frames (`30,32,34,36`) | 3 | 31.5 s | Spring train scene `0012` left camera (640×360) |
| 03 | ADT-Flow · egocentric | 3 frames (`0,1,2`) | 2 | 31.0 s | Project Aria ADT test `video.vrs`, rotated 90° CW upright (512×512) |
| 04 | Dynamic Replica · indoor dynamic | 4 frames (`120,132,144,156`) | 3 | 31.5 s | official Dynamic Replica preview video (640×360) |
| 05 | Panoptic Studio · human motion | 4 frames (`44,47,50,53`) | 3 | 31.5 s | TAPVid-3D rc5 `basketball_1` + Dynamic 3D Gaussians images (640×360) |
| 06 | DROID-Flow · robotics | 4 frames (`158,162,166,170`) | 3 | 31.5 s | DROID raw episode `IRIS+7dfa2da3+2023-04-27-15h-52m-57s`, camera 29838012 left eye (640×360) |

Depth input for the sequence showcase: Depth Anything V2 Metric Small (indoor/outdoor variants
per scene) was run offline on Brev for every frame (`scripts/showcase_depth.py`), with
`depth_scale` 0.19 (KITTI), 2.31 (Spring), 2.0 (indoor domains) per upstream `eval/README.md`.
Each pair was inferred by `ff_demo --device cuda`; the long-form video plays every task for at
least 30 seconds: title card + sequence filmstrip, then for each consecutive pair an animated
`flow2d`-particle phase with input-frame crossfade, a guided tour highlighting each of the four
C++ outputs with its value range, and a full overview (the sequence continues seamlessly into
the next pair). The extra duration is offline rendering of the captured C++ outputs only — no
synthetic outputs and no extra inference. These are representative showcase samples, not
official benchmark test pairs. License/provenance notes are in `THIRD_PARTY_NOTICES.md`; the
C++ port code is MIT-licensed in `LICENSE`, and the upstream FoundationFlow NVIDIA license text
is in `LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`.

## Single-pair showcase (earlier iteration)

The earlier static-pair showcase remains available for reference:

- **Video:** `evidence/showcase/foundationflow_cpp_showcase.mp4` (52 s, 1280×720, 30 fps, H.264)
- **Contact sheet:** `evidence/showcase/preview_contact_sheet.jpg`
- **Evidence pack:** `evidence/showcase/showcase_evidence_pack.tar.gz` (raw `.npy` outputs per
  domain, panels, manifest, logs, unit-test and parity reports)
- **Manifest / logs:** `evidence/showcase/showcase_manifest.json`,
  `evidence/showcase/validation_log.txt`, `evidence/showcase/parity_report.txt`,
  `evidence/showcase/unit_tests.log`

All runs used the converted `foundationflow_v1.ffweights` (466 tensors, 1209.7 MiB) through the
C++ `ff_demo` binary on an ephemeral NVIDIA Brev host (RTX A6000, 12 vCPU, 62 GiB RAM; the
earlier pair showcase used CPU LibTorch inference, 2.8.0+cpu; the sequence showcase uses the
same engine built with CUDA-enabled LibTorch 2.8.0+cu128). The instance was closed after
copying all artifacts.

| # | Domain | Input sample | Input size | Depth input | `depth_scale` | C++ inference |
|---|---|---|---|---:|---:|
| 01 | KITTI 2015 · driving | `training/image_2/000000_10.png`, `000000_11.png` (crop 80 rows) + `P_rect_02` | 640×152 | Depth Anything V2 Metric Outdoor Small | 0.19 | 22.2 s |
| 02 | Spring · animation | scene `0012` frames `0030`, `0031` + `cam_data/intrinsics.txt` | 640×360 | Depth Anything V2 Metric Outdoor Small | 2.31 | 47.1 s |
| 03 | ADT-Flow · egocentric | Project Aria ADT test `video.vrs` frames 0/1, rotated 90° CW upright (as upstream), 512×512 pinhole | 512×512 | Depth Anything V2 Metric Indoor Small | 2.0 | 56.5 s |
| 04 | Dynamic Replica · indoor dynamic | official preview video frames 150/156 | 640×360 | Depth Anything V2 Metric Indoor Small | 2.0 | 45.5 s |
| 05 | Panoptic Studio · human motion | TAPVid-3D rc5 `basketball_1.npz` intrinsics + `basketball/ims/1` frames 44/45 | 640×360 | Depth Anything V2 Metric Indoor Small | 2.0 | 46.9 s |
| 06 | DROID-Flow · robotics | upstream `assets/demo` pair (frames 158/159, episode `IRIS+7dfa2da3+2023-04-27-15h-52m-57s`) | 640×360 | provided FoundationStereo depth PNG (16-bit mm) | 2.0 | 43.4 s |

`depth_scale` values follow upstream `eval/README.md`: 2.0 for indoor/tabletop scenes, 0.19 for
driving, 2.31 for Spring. These are representative showcase samples, not benchmark scoring runs;
the DA V2 depth inputs for non-DROID samples are offline demo prep, not the benchmark
FoundationStereo/MegaSaM depth. Dynamic Replica uses an approximate pinhole intrinsics for the
preview clip. Raw outputs and per-domain statistics are in `showcase_manifest.json` and the
evidence pack.

## Verification evidence

- C++ unit tests on the Brev build: **11/11 passed** (`evidence/showcase/unit_tests.log`).
- C++ vs pinned upstream PyTorch reference on the DROID demo pair (`demo_640_fp32`, 640×352
  FP32, `evidence/showcase/parity_report.txt`):
  - `flow2d`: mean abs error **0.0379 px**, median 0.0101 px, p99 0.310 px
  - `inverse_depth_change`: MAE 0.00242 1/m, median 4.2e-5
  - `flow3d`: MAE 9.7e-5 m, median 1.6e-5 m
  - `depth2`: MAE 0.00230 m, median 5.2e-4 m
- Six C++ runs produced finite outputs for every domain; inference times and RSS are recorded in
  `evidence/showcase/validation_log.txt` (3.0–3.8 GiB peak RSS per run).
- Offline helpers used for data prep/rendering: `scripts/showcase_depth.py`,
  `scripts/showcase_decode_adt.py`, `scripts/render_showcase.py`,
  `scripts/render_sequence_showcase.py`, `scripts/make_sequence_contact_sheet.py`,
  `scripts/bench_cpp.py`, `scripts/benchmark_reference.py`, `scripts/eval_parity.py`,
  `scripts/panoptic_metric.py`. Python is used only for offline sample preparation, video
  assembly, and benchmark/parity measurement; all scene-flow inference ran in the C++ engine.
- Sequence showcase GPU benchmark: C++ CUDA FP32 geomean **1.28×** faster than PyTorch CUDA
  FP32 (1.13× vs PyTorch BF16) across the six pair_00 inputs; C++ vs PyTorch parity over all 17
  sequence pairs: `flow2d` MAE **0.00084 px**, EPE2D **0.00133 px**; Panoptic sample EPE2D
  **0.818 px** (77.8% < 1 px). Full tables and CPU baseline in `docs/benchmarks.md`.

## Reproduction outline (ephemeral Brev run)

```bash
# on the Brev host
cmake -S ~/ff -B ~/ff/build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=$HOME/ffenv/lib/python3.10/site-packages/torch/share/cmake
cmake --build ~/ff/build-torch -j4
~/ff/build-torch/tests/unit_tests

# one C++ inference per domain (example)
~/ff/build-torch/ff_demo \
  --weights ~/checkpoints/foundationflow/foundationflow_v1.ffweights \
  --image1 ~/stage/showcase_inputs/droid/image1.png \
  --image2 ~/stage/showcase_inputs/droid/image2.png \
  --depth1 ~/stage/showcase_inputs/droid/depth1.npy \
  --depth2 ~/stage/showcase_inputs/droid/depth2.npy \
  --intrinsics ~/stage/showcase_inputs/droid/intrinsics.txt \
  --depth-scale 2.0 --out-dir ~/showcase_out/droid

# offline visualization / encoding
~/ffenv/bin/python ~/stage/render_showcase.py \
  $WORK/showcase_out $WORK/stage \
  $WORK/showcase_out/foundationflow_cpp_showcase.mp4 \
  $WORK/showcase_infer.log
```

Source sample provenance: KITTI scene flow training data (cvlibs.net), Spring train scene 0012
(DaRUS doi:10.18419/darus-3376), Project Aria ADT test data (`projectaria_tools` repo),
Dynamic Replica preview video (dynamic-stereo.github.io), TAPVid-3D rc5 `basketball_1` +
Dynamic 3D Gaussians Panoptic Studio frames, and the upstream DROID demo pair. Review each
dataset's license before redistribution.
