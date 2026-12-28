# Validation — Wave 0 Runtime/Export Spike and Scaffold

Spec: `specs/2026-12-28-runtime-spike/requirements.md` · Date: 2026-12-28
Status: **partial — local scaffold complete; reference/runtime GPU gate blocked**

## Completed locally

- Project constitution: `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md`.
- Pipeline contract: `docs/pipeline-contract.md` (upstream behavior frozen; runtime decision
  pending).
- CMake scaffold: `CMakeLists.txt`, `CMakePresets.json`, `cmake/Dependencies.cmake`,
  `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `.clang-format`, `.clang-tidy`,
  `.github/workflows/ci.yml`.
- Core C++ slice:
  - `include/foundationflow/{config,types,preprocessing,postprocessing}.hpp`
  - `src/core/preprocessing.cpp`, `src/core/postprocessing.cpp`
  - `tests/unit/test_preprocessing.cpp`, `tests/unit/test_postprocessing.cpp`
- Offline reference oracle: `reference/generate_reference.py`, `reference/README.md`.
- Harness implementation records moved out of product specs to `docs/harness-spec/`; selected
  development methodology moved to `docs/methodology.md`.

## Automated checks run

```bash
cmake --preset default
cmake --build build
ctest --test-dir build --output-on-failure

cmake --preset debug-sanitizers
cmake --build build-san
ctest --test-dir build-san --output-on-failure

find include src tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format --dry-run --Werror

python3 -m py_compile reference/generate_reference.py scripts/check_agent_harness.py
python3 scripts/check_agent_harness.py
```

- [x] **V-1 Release configure/build/test:** OpenCV 4.10.0 and system GoogleTest found; build
  succeeds; CTest `UnitTests` passes. GoogleTest runs 11 cases (6 preprocessing, 5
  postprocessing).
- [x] **V-2 Debug + ASan/UBSan + `-Werror`:** configure/build/test passes; all 11 cases pass.
- [x] **V-3 Formatting:** `clang-format --dry-run --Werror` exits 0 for `include/`, `src/`,
  `tests/`.
- [x] **V-4 Python syntax:** reference oracle and harness validation scripts pass `py_compile`.
- [x] **V-5 Harness validation:** `scripts/check_agent_harness.py` passes static checks with the
  expected warning that the repository has no initial commit yet.
- [x] **V-6 Upstream reference oracle execution (2026-12-28):** executed locally with the
  `$HOME/da3-venv` CPU PyTorch environment and the gated `foundationflow_v1.pth` checkpoint;
  fixture `tests/fixtures/demo_640_fp32/` (30 arrays + `manifest.json`, 352×640 FP32).
- [x] **V-7 C++ engine demo-pair parity and multi-domain showcase (Brev, 2026-12-28):**
  `deploy/convert_checkpoint.py` converted the checkpoint to FFW1 (466 tensors, 1209.7 MiB);
  LibTorch C++ `ff_demo` built on Brev and matched the upstream fixture (flow2d MAE 0.0379 px,
  median 0.0101 px; see `evidence/showcase/parity_report.txt`). Unit tests 11/11 passed. C++
  inference produced outputs for all six domains and the showcase video
  `evidence/showcase/foundationflow_cpp_showcase.mp4` (52 s, 1280×720, 30 fps). Raw `.npy`
  outputs, panels, logs and manifest are in `evidence/showcase/`; the ephemeral Brev instance
  was closed after artifacts were copied locally. ORT/TensorRT runtime comparison remains
  pending; full Wave 0 gate not yet closed.
- [ ] **V-8 Wave 0 gate / Wave 1 launch:** not started; T0 remains `running`.

## Evidence log

| ID | Command / check | Result | Notes |
|---|---|---|---|
| V-1 | `cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure` | PASS | `UnitTests` 1/1 CTest, 11 GoogleTest cases |
| V-2 | `cmake --preset debug-sanitizers && cmake --build build-san && ctest --test-dir build-san --output-on-failure` | PASS | ASan/UBSan + `-Werror`, 11/11 cases |
| V-3 | `clang-format --dry-run --Werror` on C++ files | PASS | Exit 0 |
| V-4 | `python3 -m py_compile reference/generate_reference.py scripts/check_agent_harness.py` | PASS | Syntax only; imports not executed |
| V-5 | `python3 scripts/check_agent_harness.py` | PASS | 448 passed, 0 failed, 1 expected no-commit warning |
| V-6 | `reference/generate_reference.py` with upstream + checkpoint | PASS | Fixture `tests/fixtures/demo_640_fp32/` (30 arrays + manifest), CPU PyTorch in `$HOME/da3-venv` |
| V-7 | LibTorch C++ demo parity + six-domain showcase on ephemeral Brev (A6000) | PASS (partial) | 11/11 unit tests; flow2d MAE 0.0379 px; 6/6 domains finite; evidence in `evidence/showcase/`; instance closed; ORT/TensorRT comparison still pending |

## Multi-domain showcase evidence (2026-12-28)

Deliverables copied from the ephemeral Brev host before closure:

- `evidence/showcase/foundationflow_cpp_showcase.mp4` — 52 s, 1280×720, 30 fps H.264 showcase
  covering KITTI 2015 (driving), Spring (animation), ADT-Flow (egocentric), Dynamic Replica
  (indoor dynamic), Panoptic Studio (human motion), and DROID-Flow (robotics).
- `evidence/showcase/preview_contact_sheet.jpg` — intro, chapter title cards, per-domain
  four-output panels, and outro.
- `evidence/showcase/showcase_manifest.json` — per-domain input size, inference ms, output
  ranges, `flow2d` p98 magnitude.
- `evidence/showcase/parity_report.txt` — C++ vs upstream PyTorch reference on `demo_640_fp32`.
- `evidence/showcase/unit_tests.log` — 11/11 C++ unit tests passed on the Brev build.
- `evidence/showcase/validation_log.txt` — host/GPU/tool metadata, parity report, inference
  log, ffprobe, SHA-256 hashes.
- `evidence/showcase/showcase_evidence_pack.tar.gz` — raw `.npy` outputs per domain, panels,
  manifest, reports/logs.

Commands executed on Brev (`<ephemeral-instance>`, RTX A6000, 12 vCPU, 62 GiB RAM; instance deleted
after copy-back):

```bash
cmake -S ~/ff -B ~/ff/build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=$HOME/ffenv/lib/python3.10/site-packages/torch/share/cmake
cmake --build ~/ff/build-torch -j4
~/ff/build-torch/tests/unit_tests          # 11/11 passed
~/ff/build-torch/ff_demo --weights ~/checkpoints/foundationflow/foundationflow_v1.ffweights \
  --image1 ... --image2 ... --depth1 ... --depth2 ... --intrinsics ... \
  --depth-scale <0.19|2.0|2.31> --out-dir ~/showcase_out/<domain>
~/ffenv/bin/python ~/stage/render_showcase.py ...
```

Showcase input notes: DROID uses the upstream demo pair with its provided FoundationStereo
depth; ADT-Flow uses the Project Aria ADT test `video.vrs` frames 0/1 rotated upright to
512×512; KITTI/Spring/Dynamic Replica/Panoptic Studio use representative pairs with metric
depth estimated offline on Brev by Depth Anything V2 Metric Small (indoor/outdoor variants
per scene) via `scripts/showcase_depth.py`. Dynamic Replica uses frames from the official
preview video with approximate pinhole intrinsics. These are showcase samples, not benchmark
evaluations; no benchmark metrics are claimed.

## Video-sequence showcase, benchmark metrics, and speedups (2026-12-28, second Brev run)

A second ephemeral Brev run (`<ephemeral-instance>`, RTX A6000, 12 vCPU, 62 GiB RAM) rebuilt the C++ engine
with CUDA-enabled LibTorch 2.8.0+cu128 (FFW1 weights converted from the same checkpoint;
`--device cuda` added to `ff_demo` and `FoundationFlow::from_pretrained`) and ran consecutive
video frames through the C++ engine:

- Sequences: KITTI raw drive 0001 frames 10–13; Spring scene 0012 frames 30,32,34,36; Project
  Aria ADT test clip frames 0–2; Dynamic Replica preview frames 120,132,144,156; Panoptic
  Studio `basketball_1` frames 44,47,50,53; DROID episode `IRIS+7dfa2da3+2023-04-27-15h-52m-57s`
  frames 158,162,166,170. 23 frames → **17 C++ pair inferences**, all CUDA FP32.
- Deliverables copied locally before closing `<ephemeral-instance>`:
  `evidence/sequence_showcase/foundationflow_cpp_sequence_showcase.mp4`,
  `preview_sequence_contact_sheet.jpg`, `panels/`, `sequence_showcase_manifest.json`,
  `validation_log.txt`, `unit_tests.log`, `sequence_evidence_pack.tar.gz` (raw outputs + JSONs).
  The final video is the **long-form cut: 196.5 s (3:16.5)**, 5895 frames, 1280×720 at 30 fps;
  every task/domain runs **31.0–31.5 s** (title card with sequence filmstrip, per-pair animated
  flow2d particles + input crossfade, four-output focus tour with value ranges, full overview),
  re-rendered offline from the same C++ CUDA FP32 outputs. ADT input frames were re-decoded from
  the VRS on a short-lived `<ephemeral-instance>` instance (deleted immediately after copying the 3 raw
  frames back; no inference or benchmarks were rerun).
- Unit tests on the CUDA-enabled build: **11/11 passed**.
- C++ vs upstream PyTorch CUDA FP32 parity across all 17 sequence pairs (`parity_sequence.json`):
  `flow2d` MAE mean **0.000838 px** (median 0.000363), EPE2D **0.00133 px**,
  `inverse_depth_change` MAE 7.66e-6, `flow3d` MAE 2.24e-5 m, `depth2` MAE 2.96e-5 m.
- Measured Panoptic Studio sample metric (TAPVid-3D rc5 tracks, 3 pairs, 505 points):
  EPE2D mean **0.818 px**, <1 px **77.8%**, EPE3D 60.8 mm (DA V2 depth, scale caveat).
- GPU speed benchmark (pair_00 per domain, 5 warmed runs): C++ CUDA 734–947 ms vs PyTorch
  CUDA FP32 981.5–1227.9 ms and PyTorch BF16 973.3–1016.0 ms; geometric-mean speedup **1.28×**
  vs FP32, **1.13×** vs BF16; C++ GPU peak device memory observed ~4.3 GiB, host RSS ~2.7 GiB.
- CPU benchmark (KITTI/DROID pair_00): C++ CPU 28.5/51.7 s vs PyTorch CPU 21.0/44.5 s
  (C++ CPU 0.74×/0.86× — GPU is the speedup path; see `docs/benchmarks.md`).
- Upstream published benchmark reference metrics for all six benchmarks are documented in
  `docs/benchmarks.md`; full official benchmark rebuilds were not rerun (external/large data
  and tools listed there). The ephemeral instance `<ephemeral-instance>` was deleted after copy-back.

## Test coverage summary

- **Preprocessing:** replicate padding to 16-multiple, NCHW layout, BGR→RGB + ImageNet
  normalization order, depth scaling and missing-value preservation (0/negative/NaN/inf),
  float64 depth support, invalid input rejection, cropping of projective flow/depth.
- **Postprocessing:** zero-flow identity, optical-axis translation backprojection, 10× depth
  clamp, crop-before-decode with padded values ignored, metric scaling (`depth_scale`),
  invalid argument rejection.

## Unresolved / next actions

1. Provide or point to an upstream FoundationFlow Python environment with `torch` and `cv2`,
   and arrange access to `foundationflow_v1.pth`.
2. Run `reference/generate_reference.py` on the upstream demo pair (FP32) and record the
   resulting manifest/array paths and hashes.
3. Run the LibTorch-vs-ORT/TensorRT runtime comparison in one bounded Brev session, copying all
   evidence locally and closing the instance immediately.
4. Freeze the runtime boundary and exported graph/tensor contracts in
   `docs/pipeline-contract.md` and `specs/tech-stack.md`, then update T0 to `verified` and
   launch Wave 1.

## Deviations / notes

- Harness meta-specs were initially placed under `specs/`; corrected before product coding by
  moving them to `docs/harness-spec/` and `docs/methodology.md`. `specs/` now contains only
  FoundationFlow project specs, the runtime-spike packet, and the live wave plan.
- No initial git commit has been made (no commit authorization); worktree writers remain
  blocked until a base commit exists.
