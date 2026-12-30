# Validation — Runtime Evaluation and Scaffold

Spec: `specs/2026-12-28-runtime-evaluation/requirements.md` · Date: 2026-12-28
Status: **complete — PASS (runtime evaluation gate closed 2026-12-29; core runtime decision: LibTorch C++
baseline).**

## Completed locally

- Project constitution: `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md`.
- Pipeline contract: `docs/pipeline-contract.md` (upstream behavior frozen; runtime decision
  frozen 2026-12-29: LibTorch C++ baseline, §5).
- LibTorch C++ engine (`include/foundationflow/api.hpp`, `src/models/**`), `ff_demo`/`ff_batch`
  CLIs, safetensors weight converter, optional runtime depth frontend, and 36 unit tests; CPU and
  CUDA execution validated (evidence below).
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

- [x] **Check 1: Release configure/build/test:** OpenCV 4.10.0 and system GoogleTest found; build
  succeeds; CTest `UnitTests` passes. GoogleTest runs 11 cases (6 preprocessing, 5
  postprocessing).
- [x] **Check 2: Debug + ASan/UBSan + `-Werror`:** configure/build/test passes; all 11 cases pass.
- [x] **Check 3: Formatting:** `clang-format --dry-run --Werror` exits 0 for `include/`, `src/`,
  `tests/`.
- [x] **Check 4: Python syntax:** reference oracle and harness validation scripts pass `py_compile`.
- [x] **Check 5: Agent-configuration validation:** `scripts/check_agent_harness.py` passes static checks (the
  earlier no-initial-commit warning is obsolete; the repository now has a verified `main` HEAD).
- [x] **Check 6: Upstream reference oracle execution (2026-12-28):** executed locally with a
  CPU PyTorch virtual environment and the access-restricted `foundationflow_v1.pth` checkpoint;
  fixture `tests/fixtures/demo_640_fp32/` (30 arrays + `manifest.json`, 352×640 FP32).
- [x] **Check 7: C++ engine demo-pair parity and multi-domain showcase (cloud GPU, 2026-12-28):**
  `deploy/convert_checkpoint.py` converted the checkpoint to safetensors (466 tensors, 1209.8 MiB);
  LibTorch C++ `ff_demo` built on cloud GPU and initially produced flow2d MAE 0.0379 px against the
  first fixture; that fixture was later found not to reproduce against the official upstream
  commit/checkpoint and was regenerated. The C++ CPU engine matches the regenerated fixture at
  flow2d MAE 1.97e-6 px (median 1.02e-6, max 1.45e-3; see `evidence/showcase/parity_report.txt`).
  The initial cloud GPU run passed 11/11 tests (the suite was later expanded to 36 tests; see the
  long-sequence/review-hardening section below). C++ inference produced outputs for all six
  domains and the showcase video `foundationflow_cpp_showcase.mp4` (52 s, 1280×720, 30 fps;
  generated media kept outside Git). Raw `.npy` outputs and panels are kept outside Git; logs
  and manifest are in `evidence/showcase/`; the temporary cloud GPU instance was closed after
  artifacts were copied locally. The core ONNX Runtime/TensorRT hybrid was subsequently
  benchmarked against this baseline in a bounded cloud GPU run and was slower and heavier; see the runtime decision below.
- [x] **Check 8: runtime evaluation gate and runtime decision (2026-12-29):** PASS. Selected the **LibTorch C++
  baseline** as the core runtime after (a) the bounded ONNX export feasibility probe showed
  full-model export fails at `aten::linalg_solve_ex` (opsets 17/18/20) and (b) the bounded
  ONNX Runtime hybrid comparison on the demo pair measured hybrid latency **3829 ms** vs
  LibTorch C++ **927 ms**, host RSS **3018.7 vs 1720.0 MiB**, and peak GPU memory **6842 vs
  4194 MiB**, with both finite and matching the reference fixture. Frozen decisions,
  parity/latency/memory evidence (including the hybrid comparison), final local checks,
  and limitations are recorded below. The initial task is marked verified in the project task
  plan; this closure does not start the next phase.

## Runtime evaluation decision (2026-12-29)

**Decision:** select the **LibTorch C++ baseline** as the core/default runtime
(`FoundationFlow::predict` + `src/models/**`, FP32, CPU/CUDA device selectable at runtime).
An ONNX Runtime hybrid was implemented for the initial evaluation and benchmarked on the demo pair
(exported neural subgraphs + C++/CUDA decoder loops/solvers); it was 4.13× slower and used
more host/GPU memory, so the LibTorch C++ baseline remains selected. The decision is frozen in
`docs/pipeline-contract.md` §5 and `specs/tech-stack.md`.

### ONNX Runtime/TensorRT hybrid feasibility probe

- Script: `scripts/onnx_export_feasibility_probe.py` (offline diagnostic only).
- Concise tracked log: `evidence/runtime_comparison/onnx_export_feasibility.log`; command:

  ```bash
  python scripts/onnx_export_feasibility_probe.py \
    --out-dir /tmp/onnx_export_probe > evidence/runtime_comparison/onnx_export_feasibility.log
  ```

- Environment: Python 3.11.15, `torch 2.8.0+cpu` (`cuda_available=False`), `onnx 1.24.0`,
  `onnxruntime 1.32.0` (`CPUExecutionProvider`, `AzureExecutionProvider`); **TensorRT
  unavailable** (`ModuleNotFoundError: No module named 'tensorrt'`); upstream `62f8dfb`,
  checkpoint SHA-256 `6e07176e…6389`.
- Results:
  - tiny `torch.linalg.solve_ex` export fails at opsets 17, 18, and 20 with
    `UnsupportedOperatorError: Exporting the operator 'aten::linalg_solve_ex' ... is not supported`;
  - full-model export without camera-motion fusion fails at opset 17 (34.90 s) and opset 20
    (34.79 s) at the same `aten::linalg_solve_ex` op (`rigid_prior.py` Gauss-Newton 6×6 step);
  - full-model export with camera-motion fusion enabled fails at opset 20 (39.31 s) at the same
    op; the fusion module also emits tracer warnings for data-dependent control flow/seeded
    sampling and uses float64 reductions;
  - isolated DINOv3 backbone + matching-pyramid subgraph export at opset 20 succeeds in 9.87 s
    (`ff_backbone_20.onnx`, 1,220,142,776 bytes at 64×64 probe size). This confirms neural
    subgraphs can be exported while the full recurrent graph cannot; the bounded hybrid
    comparison below implements that split.

### ONNX Runtime hybrid comparison (bounded cloud GPU run)

A genuine ONNX Runtime hybrid prototype was added for the evaluation:
`scripts/export_hybrid_onnx.py` exports the neural subgraphs (`ff_encoder.onnx` =
DINOv3 backbone + context/matching pyramids, `ff_update_block.onnx` = dynamic-shape update
block, `ff_mask_head.onnx` = mask head), and `apps/ff_hybrid_demo.cpp` runs those subgraphs
with ONNX Runtime while correlation, depth sampling, robust rigid fit, convex upsampling, and
camera-motion fusion stay in C++/CUDA using the existing `ff_inference_lib` (`ff_hybrid_demo`
builds when both `FOUNDATIONFLOW_WITH_TORCH=ON` and `FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`).
The hybrid was compared with the LibTorch C++ baseline on the same 640×352 demo-pair reference
output in one bounded temporary cloud GPU A6000 run (RTX A6000 48 GB,
driver 595.91.07, CUDA 12.8, PyTorch/LibTorch `2.8.0+cu128`, ONNX Runtime 1.28.0 CUDA 12
package with `CUDAExecutionProvider`; TensorRT provider libraries were not installed, so the
ONNX Runtime CUDA provider represents the ONNX Runtime/TensorRT candidate). Inputs:
`image1.png`/`image2.png`, `depth1.npy`/`depth2.npy` (metres), `intrinsics.txt`, depth scale
2.0, fusion enabled; reference fixture `tests/fixtures/demo_640_fp32`.

| Engine | Median latency, 3 runs (ms) | Host max RSS (MiB) | Peak GPU used (MiB) | `flow2d` MAE vs CPU reference (px) | Finite |
|---|---:|---:|---:|---:|---|
| LibTorch C++ CUDA FP32 baseline | **927** (919 / 927 / 934) | **1720.0** | **4194** | 1.7326e-4 | yes |
| ONNX Runtime hybrid CUDA | 3829 (3788 / 3829 / 3837) | 3018.7 | 6842 | 2.2733e-4 | yes |

- Both engines match the reference fixture at GPU FP32 tolerance; baseline-vs-hybrid `flow2d`
  MAE is 1.9147e-4 px; all four outputs finite (`evidence/runtime_comparison/hybrid_comparison/parity.json`).
- The hybrid is **4.13× slower** with +1298.7 MiB host RSS and +2648 MiB peak GPU memory.
  The prototype transfers ORT inputs/outputs through host memory, which adds overhead; even
  so it is heavier and slower than the LibTorch C++ baseline. Decision unchanged: **LibTorch
  C++ baseline** selected; the ONNX Runtime/TensorRT hybrid evaluation prototype is retained for
  reproducibility (`apps/ff_hybrid_demo.cpp`, `scripts/export_hybrid_onnx.py`) but is not the
  default runtime or a production backend contract.
- Local CPU smoke of the same hybrid prototype on the demo pair (before the cloud GPU run) also
  matched the fixture: `flow2d` MAE 2.3976e-6 px, all outputs finite, 52.8 s median vs ~50 s
  LibTorch CPU, 6.05 GiB max RSS.
- Evidence copied before teardown: `evidence/runtime_comparison/hybrid_comparison/` (runbook, metadata,
  parity JSON, baseline/hybrid stdout/time logs, GPU memory samples, ONNX manifest, build and
  unit-test logs). The temporary cloud GPU instance was deleted immediately after copy-back;
  cloud instance list verified no instances remain. No weights or ONNX binaries are stored in Git.

### Chosen-runtime FP32 demo-pair parity and runtime comparison

### Chosen-runtime FP32 demo-pair parity and runtime comparison

- Offline reference fixture: `tests/fixtures/demo_640_fp32` (30 arrays + manifest, 640×352
  FP32) from official upstream `62f8dfb` + checkpoint `6e07176e…6389`.
- CPU FP32 demo pair (`flow2d` etc. vs official upstream): `flow2d` MAE **1.97e-6 px** (median
  1.02e-6, max 1.45e-3), `inverse_depth_change` 6.5e-8, `flow3d` 6.6e-9, `depth2` 7.4e-9
  (`evidence/showcase/parity_report.txt`).
- GPU A6000 CUDA FP32 parity on six domain `pair_0000` inputs (identical inputs/intrinsics,
  compared against official upstream PyTorch CUDA): `passed=True`, failures=[]; `flow2d` MAE
  mean **1.71e-4 px** (median 7.50e-5), EPE2D 2.91e-4 px, `inverse_depth_change` 3.41e-7,
  `flow3d` 1.15e-5 m, `depth2` 1.83e-5 m
  (`evidence/sequence_showcase/parity_long_sequences.json`).
- GPU runtime/memory (temporary cloud A6000, 48 GB, driver 595.91.07, CUDA 12.8, PyTorch/LibTorch
  `2.8.0+cu128`, 5 warmed runs): C++ CUDA 720–979 ms vs PyTorch FP32 849–1143 ms
  (geometric-mean **1.17×** speedup, range 1.07–1.33×); C++ host RSS 1716–1718 MiB;
  PyTorch `max_memory_allocated` 1955–2555 MiB, reserved 2042–2984 MiB; C++ device ~4.3 GiB
  observed on an earlier warmed same-GPU run (`evidence/sequence_showcase/cpp_bench_gpu_fusion.json`,
  `torch_gpu_fp32_bench.json`, `bench_summary.json`, `docs/benchmarks.md`).
- CPU fair baseline (KITTI/DROID): C++ CPU median 21222/45188 ms vs PyTorch CPU 19104/42031 ms
  (`cpp_bench_cpu.json`, `torch_cpu_fp32_bench.json`).
- The temporary cloud GPU instance was deleted after evidence
  copy-back; cloud instance list on 2026-12-29 reports no instances. The local host has no GPU.

### Final local gate checks (2026-12-29, CPU host)

```bash
python3 scripts/check_agent_harness.py
cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure
cmake --preset debug-sanitizers && cmake --build build-san && ctest --test-dir build-san --output-on-failure
cmake --build build-torch && ctest --test-dir build-torch --output-on-failure
cmake --build build-depth && ctest --test-dir build-depth --output-on-failure
python3 -m py_compile reference/generate_reference.py scripts/check_agent_harness.py \
  scripts/onnx_export_feasibility_probe.py scripts/eval_parity.py \
  tests/parity/random_weights_parity.py tests/parity/depth_runtime_smoke.py
find include src apps tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format --dry-run --Werror
git diff --check
```

- Agent-configuration validation: **448 passed, 0 failed, 0 warnings**.
- Release scaffold (`build`, OpenCV 4.10.0, system GoogleTest): build success; CTest `1/1`
  passed, **17/17** GoogleTest cases (6 preprocessing, 5 postprocessing, 6 depth-backend
  contracts).
- Debug + ASan/UBSan + `-Werror` (`build-san`): build success; CTest `1/1` passed, **17/17**
  cases.
- Torch-enabled CPU engine (`build-torch`, `FOUNDATIONFLOW_WITH_TORCH=ON`,
  `FOUNDATIONFLOW_WERROR=ON`, local `torch 2.8.0+cpu`): build success; CTest `1/1` passed,
  **34/34** cases.
- Torch + ONNX Runtime (`build-depth`, ONNX Runtime 1.28.0, `-Werror`): build success; CTest
  `1/1` passed, **34/34** cases.
- CPU demo-pair parity rerun with `build-torch/ff_demo` on the 640×352 fixture inputs:
  `flow2d` MAE **1.97355e-6 px** (max 1.45245e-3), `inverse_depth_change` 6.49338e-8,
  `flow3d` 6.58034e-9, `depth2` 7.35014e-9; all four outputs finite; matches
  `evidence/showcase/parity_report.txt`.
- `py_compile`, `clang-format --dry-run --Werror` (after a whitespace-only line-wrap fix in
  `src/depth/depth_frontend.cpp`), and `git diff --check`: pass.
- Cloud instance check: no active cloud GPU instances remained.

## Evidence log

| ID | Command / check | Result | Notes |
|---|---|---|---|
| 1 | `cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure` | PASS | `UnitTests` 1/1 CTest, 11 GoogleTest cases |
| 2 | `cmake --preset debug-sanitizers && cmake --build build-san && ctest --test-dir build-san --output-on-failure` | PASS | ASan/UBSan + `-Werror`, 11/11 cases |
| 3 | `clang-format --dry-run --Werror` on C++ files | PASS | Exit 0 |
| 4 | `python3 -m py_compile reference/generate_reference.py scripts/check_agent_harness.py` | PASS | Syntax only; imports not executed |
| 5 | `python3 scripts/check_agent_harness.py` | PASS | 448 passed, 0 failed, 0 warnings (verified HEAD; re-run at closure) |
| 6 | `reference/generate_reference.py` with upstream + checkpoint | PASS | Fixture `tests/fixtures/demo_640_fp32/` (30 arrays + manifest), CPU PyTorch virtual environment |
| 7 | LibTorch C++ demo parity + six-domain showcase on temporary cloud GPU (A6000) | PASS | Initially 11/11 unit tests; regenerated fixture parity flow2d MAE 1.97e-6 px; 6/6 domains finite; evidence in `evidence/showcase/`; instance closed |
| 8 | runtime evaluation gate closure: ONNX export feasibility probe + ONNX Runtime hybrid vs LibTorch C++ comparison + chosen-runtime parity/latency/memory + final local checks | PASS | LibTorch C++ baseline selected; full-model ONNX export fails at `aten::linalg_solve_ex` (opset 17/18/20); CPU fixture MAE 1.97e-6 px; A6000 six-pair GPU parity 1.71e-4 px, 1.17× vs PyTorch FP32; hybrid comparison on demo pair: LibTorch C++ 927 ms / 1720 MiB RSS / 4194 MiB GPU vs ONNX Runtime hybrid 3829 ms / 3019 MiB RSS / 6842 MiB GPU, both finite and matching reference (flow2d MAE 1.73e-4 vs 2.27e-4 px), evidence in `evidence/runtime_comparison/hybrid_comparison/`; cloud instance list empty |

## Multi-domain showcase evidence (2026-12-28)

Deliverables copied from the temporary cloud GPU host before closure (generated media, raw `.npy`
outputs, and archives are kept outside Git and were purged from Git history):

- `foundationflow_cpp_showcase.mp4` — 52 s, 1280×720, 30 fps H.264 showcase
  covering KITTI 2015 (driving), Spring (animation), ADT-Flow (egocentric), Dynamic Replica
  (indoor dynamic), Panoptic Studio (human motion), and DROID-Flow (robotics).
- `preview_contact_sheet.jpg` — intro, chapter title cards, per-domain
  four-output panels, and outro.
- `evidence/showcase/showcase_manifest.json` — per-domain input size, inference ms, output
  ranges, `flow2d` p98 magnitude.
- `evidence/showcase/parity_report.txt` — C++ vs upstream PyTorch reference on `demo_640_fp32`.
- `evidence/showcase/unit_tests.log` — 11/11 C++ unit tests passed on the cloud GPU build.
- `evidence/showcase/validation_log.txt` — host/GPU/tool metadata, parity report, inference
  log, ffprobe, SHA-256 hashes.
- `showcase_evidence_pack.tar.gz` — raw `.npy` outputs per domain, panels,
  manifest, reports/logs.

Commands executed on cloud GPU (`<temporary-instance>`, RTX A6000, 12 vCPU, 62 GiB RAM; instance deleted
after copy-back):

```bash
cmake -S ~/ff -B ~/ff/build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=$HOME/ffenv/lib/python3.10/site-packages/torch/share/cmake
cmake --build ~/ff/build-torch -j4
~/ff/build-torch/tests/unit_tests          # 11/11 passed
~/ff/build-torch/ff_demo --weights ~/checkpoints/foundationflow/foundationflow_v1.safetensors \
  --image1 ... --image2 ... --depth1 ... --depth2 ... --intrinsics ... \
  --depth-scale <0.19|2.0|2.31> --out-dir ~/showcase_out/<domain>
~/ffenv/bin/python ~/stage/render_showcase.py ...
```

Showcase input notes: DROID uses the upstream demo pair with its provided FoundationStereo
depth; ADT-Flow uses the Project Aria ADT test `video.vrs` frames 0/1 rotated upright to
512×512; KITTI/Spring/Dynamic Replica/Panoptic Studio use representative pairs with metric
depth estimated offline on cloud GPU by Depth Anything V2 Metric Small (indoor/outdoor variants
per scene) via `scripts/showcase_depth.py`. Dynamic Replica uses frames from the official
preview video with approximate pinhole intrinsics. These are showcase samples, not benchmark
evaluations; no benchmark metrics are claimed.

## Earlier 17-pair sequence showcase, benchmark metrics, and speedups (2026-12-28, second cloud GPU run — superseded by the 30 s per-task showcase below)

A second temporary cloud GPU run (`<temporary-instance>`, RTX A6000, 12 vCPU, 62 GiB RAM) rebuilt the C++ engine
with CUDA-enabled LibTorch 2.8.0+cu128 (safetensors weights converted from the same checkpoint;
`--device cuda` added to `ff_demo` and `FoundationFlow::from_pretrained`) and ran consecutive
video frames through the C++ engine:

- Sequences: KITTI raw drive 0001 frames 10–13; Spring scene 0012 frames 30,32,34,36; Project
  Aria ADT test clip frames 0–2; Dynamic Replica preview frames 120,132,144,156; Panoptic
  Studio `basketball_1` frames 44,47,50,53; DROID episode `IRIS+7dfa2da3+2023-04-27-15h-52m-57s`
  frames 158,162,166,170. 23 frames → **17 C++ pair inferences**, all CUDA FP32.
- Deliverables copied locally before closing `<temporary-instance>`:
  `foundationflow_cpp_sequence_showcase.mp4`, `preview_sequence_contact_sheet.jpg`, `panels/`,
  `sequence_showcase_manifest.json`, `validation_log.txt`, `unit_tests.log`,
  `sequence_evidence_pack.tar.gz` (raw outputs + JSONs). Generated media/archives are kept
  outside Git and purged from Git history; manifest/logs remain in `evidence/sequence_showcase/`.
  That earlier video was 196.5 s (3:16.5) with 31.0–31.5 s per task built from only 17 pairs
  (animated/zoomed); it is superseded by the 30.0 s real-sequence showcase (1,650 pairs) below
  and retained as a published release asset. ADT input frames were re-decoded from
  the VRS on a short-lived `<temporary-instance>` instance (deleted immediately after copying the 3 raw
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
  and tools listed there). The temporary instance `<temporary-instance>` was deleted after copy-back.

## Test coverage summary

- **Preprocessing:** replicate padding to 16-multiple, NCHW layout, BGR→RGB + ImageNet
  normalization order, depth scaling and missing-value preservation (0/negative/NaN/inf),
  float64 depth support, invalid input rejection, cropping of projective flow/depth.
- **Postprocessing:** zero-flow identity, optical-axis translation backprojection, 10× depth
  clamp, crop-before-decode with padded values ignored, metric scaling (`depth_scale`),
  invalid argument rejection.

## Resolved in initial evaluation / remaining limitations

1. Upstream Python environment (`torch`, `cv2`) and `foundationflow_v1.pth` access — resolved;
   fixture generated with official upstream `62f8dfb` and checkpoint `6e07176e…6389`.
2. `reference/generate_reference.py` FP32 demo-pair run — resolved (`tests/fixtures/demo_640_fp32`).
3. Runtime comparison — resolved: the bounded ONNX Runtime hybrid prototype was compared
   with the LibTorch C++ baseline on the same demo-pair reference output (temporary cloud A6000),
   and was 4.13× slower and heavier, so the LibTorch C++ baseline remains selected.
4. Runtime boundary frozen in `docs/pipeline-contract.md` and `specs/tech-stack.md`; initial task is
   `verified`. Remaining work (next phase+ re-scoping, BF16 reference tier, optional TensorRT/hybrid
   revisit, independent independent checker workspace pass) requires a new dated packet.
5. Remaining technical limitations: FP32-only validated tier; no local GPU; GPU evidence is
   temporary and not reproducible locally; FoundationStereo stereo-only caveats and localized
   outlier remain documented in the depth frontend section.

## Deviations / notes

- Agent-workflow documents were initially placed under `specs/`; corrected before product coding by
  moving them to `docs/harness-spec/` and `docs/methodology.md`. `specs/` now contains only
  FoundationFlow project specs, the runtime-evaluation packet, and the project task plan.
- The repository now has a verified `main` HEAD (workspace writers require a new dated packet
  and explicit launch after the initial evaluation closure; no writer was launched by this gate).
- hybrid comparison: implemented and benchmarked on the demo pair using exported ONNX
  neural subgraphs plus the existing C++/CUDA decoder loops/solvers; results are in check 8 and
  `evidence/runtime_comparison/hybrid_comparison/`. TensorRT provider libraries were not installed in the
  temporary cloud environment, so the comparison used the ONNX Runtime CUDA provider; full-model
  ONNX export remains blocked at `aten::linalg_solve_ex`.

## 30-second real-sequence showcase and review hardening (2026-12-28, third cloud GPU run)

A third temporary cloud GPU run (RTX A6000 48 GB,
12 vCPU, 62 GiB RAM, driver 595.91.07, CUDA 12.8, PyTorch/LibTorch 2.8.0+cu128)
processed **30.0 s of real consecutive video per task** through the C++ engine
using `ff_batch` (CUDA FP32, safetensors weights). The instance was closed after copying evidence.

- **Sequences processed:** 1,656 frames / **1,650
  consecutive C++ pair inferences** total (6 tasks × 30.0 s).
  - KITTI 2015: 301 frames at 10 Hz -> 300 pairs; segment 32.27 s; C++ median 622 ms / total 187.5 s
  - Spring: 301 frames at 10 Hz -> 300 pairs; segment 32.27 s; C++ median 859 ms / total 262.8 s
  - ADT-Flow · Aria: 151 frames at 5 Hz -> 150 pairs; segment 32.27 s; C++ median 920 ms / total 142.7 s
  - Dynamic Replica: 301 frames at 10 Hz -> 300 pairs; segment 32.27 s; C++ median 949 ms / total 285.1 s
  - Panoptic Studio: 301 frames at 10 Hz -> 300 pairs; segment 32.27 s; C++ median 908 ms / total 270.4 s
  - DROID-Flow: 301 frames at 10 Hz -> 300 pairs; segment 32.27 s; C++ median 871 ms / total 265.2 s
- **All outputs finite:** all 1,650 pairs × 4 outputs passed the finite/shape check
  (`long_output_sanity.json`); weights inferred once per domain job list.
- **Video (kept outside Git):** `foundationflow_cpp_long_sequence_showcase.mp4`, 6,048 frames,
  **201.6 s** (3:21.6), 1280×720, 30 fps; per task 2.0 s
  title + 30.0 s sequence playback (3 frames per 10 Hz pair, 6 per Aria 5 Hz pair) + 8 black
  transition frames = 32.27 s; intro 3.0 s + outro 5.0 s. Renderer only plays cached C++ dense
  outputs (no synthetic/interpolated model outputs).
- **Example ffprobe:** `codec_name=h264; width=1280; height=720; pix_fmt=yuv420p; r_frame_rate=30/1; nb_frames=6048; duration=201.600000; size=29528642`
- **Showcase media / archives:** `long_sequence_evidence_pack.tar.gz` (new compact
  raw-output/refs/logs archive), `sequence_evidence_pack_legacy_17pairs.tar.gz`, and
  `showcase_evidence_pack.tar.gz` were prepared locally; large tarballs and generated media are
  ignored in Git and were purged from Git history by an owner-approved history rewrite after
  being briefly published in the `showcase-2026-12-28` GitHub Release (commit `5173141`). That
  release and its assets were removed on 2026-12-29 at owner request; the showcase video is now
  hosted on [YouTube](https://www.youtube.com/watch?v=bB128nS1a-U). No release assets remain.
- **Unit tests (cloud GPU build, `-Werror`):** **28/28 passed** (`unit_tests.log`); includes new
  weight-loader security/config tests, rejection of Fortran-order `.npy` and 8-bit depth PNG,
  16-bit depth loading, write-failure handling, tiny-input/intrinsics early rejection, duplicate
  and overlapping weight entries, and fusion local-RNG determinism/global-state isolation.
- **Fixture parity (CPU FP32, regenerated):** `tests/fixtures/demo_640_fp32` regenerated from
  official upstream `62f8dfb` + checkpoint `6e07176e…6389`; C++ matches `flow2d` MAE **1.97e-6 px**
  (max 1.45e-3), `inverse_depth_change` 6.5e-8, `flow3d` 6.6e-9, `depth2` 7.4e-9
  (`evidence/showcase/parity_report.txt`). Earlier 0.0379 px result was a stale fixture.
- **Access-restricted-weight-free random-weight parity:** `tests/parity/random_weights_parity.py` (CI) passes
  both fusion and no-fusion outputs at seed 1234, max abs diff 1.07e-04, zero NaN
  mask mismatches, non-trivial finite outputs (`evidence/showcase/random_weights_parity.json`).
- **Long-sequence parity (6 pair_0000 inputs, CUDA FP32 vs official upstream):**
  `passed=True`, failures=[]; flow2d MAE mean
  **0.00017 px** (median 0.00007), EPE2D
  0.00029 px, inverse_depth_change 3.41e-07 1/m,
  flow3d 1.15e-05 m, depth2 1.83e-05 m
  (`parity_long_sequences.json`; `scripts/eval_parity.py` exits nonzero on missing refs,
  empty comparisons, threshold breaches, or non-finite outputs).
- **GPU benchmark (pair_0000, 5 warmed runs, A6000):** C++ CUDA vs PyTorch CUDA geometric-mean
  speedup **1.17×** vs FP32 (range 1.07–1.33×), **1.35×** vs
  BF16 (range 1.13–1.82×); fusion vs no-fusion median differences ranged from -45 to +175 ms
  (one negative value reflects process/clock noise); see benchmark JSONs and `docs/benchmarks.md`.
- **Fair CPU benchmark (one warmup + 3 timed runs, same host):** C++ CPU median
  21222/45188 ms (KITTI/DROID) vs
  PyTorch CPU 19104/42031
  ms; C++ CPU/CUDA factor 29–53×; see `cpp_bench_cpu.json` and
  `torch_cpu_fp32_bench.json`.
- **Review-hardening verification:** CI workflow builds the Torch-enabled C++ engine with
  `-Werror`, runs the 28-test suite, and runs random-weight upstream parity; weight loader has
  overflow/bounds/config/key/alignment/overlap/duplicate checks and releases GPU staging host
  memory; demo I/O rejects Fortran `.npy` and non-16-bit depth PNG and reports write failures;
  intrinsics/too-small input validation happens before inference; fusion uses a local generator;
  benchmarks now warm up before timing; parity evaluation is enforced; generated media and old
  evidence archives were purged from Git history and are kept outside Git (the temporary
  `showcase-2026-12-28` GitHub Release was removed on 2026-12-29; the showcase video is on
  [YouTube](https://www.youtube.com/watch?v=bB128nS1a-U)). The core ONNX Runtime/TensorRT
  hybrid was not selected; the runtime evaluation gate is closed with LibTorch C++ baseline evidence.
- **Hashes:** `7252e59eabd0e7f0f0a8bddc9f72ef7fa657897bb0fae0ce850dac49f4f76fe6  foundationflow_cpp_long_sequence_showcase.mp4; a9c774c4e4dc5100af8658e5a914719cb39830d2fe920367beb0e312753d817a  sequence_showcase_manifest.json; 9510e25fb36841e1ba46d2db0e696c48066ac4a5fd17df1da95789722f789771  preview_sequence_contact_sheet.jpg`

## Runtime-switchable depth frontend (local validation, 2026-12-28)

The FoundationFlow core remains RGB-D (`FoundationFlow::predict` and the upstream numeric
contract are unchanged). Runtime depth selection was added as an optional pre-stage exposed in
`include/foundationflow/depth_frontend.hpp`, `ff_demo`, and `ff_batch`:

- `--depth-backend precomputed` remains the default and preserves existing depth1/depth2 file
  behavior.
- `--depth-backend da2` uses a Depth Anything V2 metric ONNX export (cubic post-resize; DA V2
  offline Hugging Face prep in `scripts/showcase_depth_batch.py` is also kept).
- `--depth-backend da3` uses a Depth Anything V3 `DA3Metric-Large` ONNX export with
  `depth_m = raw * focal_at_model_input / 300`; dynamic shapes use DA3 patch-14-aligned geometry,
  fixed-shape exports use their exported dimensions. Nested DA3 is not supported.
- `--depth-backend foundationstereo` uses an NVlabs FoundationStereo ONNX export (`left`,
  `right`, `disp`), requires rectified left/right images and `--baseline-m`, and computes
  `depth = fx_model * baseline / disparity`. It is supported for stereo-capable inputs only
  (not Aria/Panoptic monocular sequences).
- ONNX Runtime is an optional compile-time dependency
  (`-DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=...`); CPU, CUDA,
  and TensorRT ORT providers are runtime-selectable via `--depth-device`.
- `ff_batch` accepts optional trailing `right1 right2` TSV columns for FoundationStereo;
  `scripts/build_long_jobs.py --stereo-columns` emits them when `right_XXXX.(png|jpg)` exist.
- `--save-depth-out` writes computed depth maps for inspection; `ff_batch` logs
  `DEPTH <job> depth_ms <ms>` separately from the unchanged `JOB ... inference_ms` lines.

Local checks (no showcase re-render; real models stored outside Git):

- `build-no-torch` (Release, `-Werror`): **17/17** tests pass.
- `build-torch` (Torch, Release, `-Werror`): **34/34** tests pass.
- `build-depth` (Torch + ONNX Runtime 1.28.0, Release, `-Werror`): **34/34** tests pass.
- `tests/parity/depth_runtime_smoke.py` on `build-depth/ff_demo` and `ff_batch` with tiny
  synthetic ONNX models: **PASS** for `da2`, `da3`, and `foundationstereo`; verified expected
  synthetic depths (`da2` 2.5 m, `da3` 1.458333 m with focal scaling, `foundationstereo`
  1.4 m with disparity conversion), finite scene-flow outputs, and batch job parsing.
- Real local `DA3Metric-Large` ONNX check (CPUExecutionProvider, fixed 504×504 export):
  max depth diff `1.49e-6 m` on a 96×64 frame and `1.31e-5 m` on the full 1280×720 demo pair
  against Python ONNX Runtime; all four C++ outputs finite.
- Real local DA V2 Metric Indoor Small ONNX (exported from the real Hugging Face checkpoint,
  518×518): C++ CPU depth matched Python ONNX Runtime to max `1.36e-5 m` on a real 320×180
  pair; all four C++ outputs finite.
- Temporary cloud GPU A6000 GPU validation (RTX A6000, driver 595.91.07, deleted after
  copying artifacts): C++ built with Torch cu128 + ONNX Runtime 1.28.0 CUDA 12 provider and
  `-Werror`; `ctest` passed 34/34. Real-model `--depth-device cuda` runs succeeded for DA2
  (max cross-provider diff 0.0105 m, mean 2.5e-4 m), DA3 (max 0.0020 m, mean 6.3e-5 m),
  and FoundationStereo official ViT-L `23-51-11` checkpoint exported to 448×672 ONNX
  (mean 3.0e-4 m, localized max outlier 0.335 m; caveat documented in evidence). All
  `ff_demo` and `ff_batch` scene-flow outputs were finite. Evidence:
  `evidence/depth_runtime/real_models_local.log` and
  `evidence/depth_runtime/real_models_gpu/`.

GPU provider fix found during validation: `DepthFrontend::create` now creates the ONNX Runtime
environment before constructing `SessionOptions` and appending the CUDA provider; previously
CUDA initialization failed with `DefaultLogger` not registered.

Limitations: FoundationStereo is stereo-only and needs rectified pairs plus baseline; the
existing 30 s showcase video remains the offline DA V2 prep described above and has not been
re-rendered with the runtime backends. Python ORT on the temporary cloud host used CPU fallback
because its wheel required CUDA 13 libraries while Torch provided CUDA 12; the FoundationStereo
localized depth outlier and ONNX-vs-PyTorch disparity outlier remain open caveats. Model weights
remain outside Git and external exports/licenses are documented in `docs/depth-frontends.md`
and `THIRD_PARTY_NOTICES.md`. This optional ONNX Runtime depth pre-stage is separate from the
finalized runtime decision (LibTorch C++ baseline).
