# Validation — Native TensorRT Backends for Fetched Depth Model Libraries

Spec: `specs/2026-12-29-tensorrt-depth-backends/requirements.md` ·
Plan: `specs/2026-12-29-tensorrt-depth-backends/plan.md` · Date: 2026-12-29
**Status: complete — PASS (native TensorRT depth backends verified on an ephemeral Brev A6000;
see checks below)**

## Implemented scope

- `../depth-anything-v2-cpp-inference` (sibling fetched library):
  - `CMakeLists.txt`, `src/CMakeLists.txt`: `DEPTHANYTHINGV2_USE_TENSORRT`,
    `DEPTHANYTHINGV2_TENSORRT_ROOTDIR`, mutual exclusion with
    `DEPTHANYTHINGV2_WITH_ONNX_RUNTIME`, TensorRT 11.2.1.2 / CUDA 13.3 pre-staged or download
    configuration.
  - `include/depthanythingv2/depth_anything_v2.hpp`, `src/depth_anything_v2.cpp`:
    `compiled_with_tensorrt()`, native TensorRT 11 `Impl` (engine build/cache/load, dynamic batch
    profiled to 1, FP32 bindings, 4 GiB workspace), `create()`/error paths.
  - `tests/unit/test_depth_anything_v2.cpp`, `apps/depth_anything_v2_app.cpp`, `README.md`.
- `../foundation-stereo-cpp-inference` (sibling fetched library):
  - `CMakeLists.txt`, `src/CMakeLists.txt`: `FOUNDATIONSTEREO_USE_TENSORRT`,
    `FOUNDATIONSTEREO_TENSORRT_ROOTDIR`.
  - `include/foundationstereo/foundation_stereo.hpp`, `src/foundation_stereo.cpp`:
    `compiled_with_tensorrt()`, native TensorRT 11 `Impl` with `left`/`right` inputs and `disp`
    output, engine cache, dynamic batch profiled to 1, 16 GiB workspace for the correlation/
    feature-volume subgraphs.
  - `tests/unit/test_foundation_stereo.cpp`, `apps/foundation_stereo_app.cpp`, `README.md`,
    `scripts/export_onnx.py` (`--fp32` pure-FP32 export option).
- `FoundationFlow-cpp-inference`:
  - `cmake/Dependencies.cmake`: `FOUNDATIONFLOW_DEPTH_USE_TENSORRT`,
    `FOUNDATIONFLOW_TENSORRT_ROOTDIR` (pre-staged, no download), requires external mode,
    configures the three fetched libraries with their native TensorRT options.
  - `src/CMakeLists.txt`: `FOUNDATIONFLOW_DEPTH_TENSORRT=1`, TensorRT include/link/rpath
    propagation.
  - `src/depth/depth_frontend.cpp`: external native-TensorRT backend device validation
    (`--depth-device` must be `tensorrt`/aliases), preprocessor structure for external builds
    without ONNX Runtime, and ONNX Runtime capability probes returning false/empty when native
    TensorRT depth backends are selected.
  - `include/foundationflow/depth_frontend.hpp`, `tests/unit/test_depth_frontend.cpp`: API/device
    documentation and native-TensorRT config probe in the unit test.
  - `docs/depth-frontends.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `specs/tech-stack.md`,
    `specs/roadmap.md`, `specs/waves/current.md`.
- `../depth-anything-3-cpp-inference`: no code change; existing `USE_TENSORRT` backend reused
  (`src/backends/tensorrt_backend.cpp`, 1 GiB workspace, fixed-shape requirement).

Note: the FoundationFlow working tree also contains concurrent, unrelated `safetensors-io`
changes from another session (`.github/workflows/ci.yml`, `deploy/README.md`,
`src/models/weights.cpp`, `tests/unit/test_engine.cpp`, parts of `README.md`,
`specs/tech-stack.md`, `cmake/Dependencies.cmake`, `src/CMakeLists.txt`). They are not part of
this packet and were not modified by this work.

## Local checks (no local GPU; staged TensorRT headers/stubs used for compile-only checks)

Commands and recorded outcomes; no local GPU is present (`nvidia-smi` absent), so TensorRT
executables and engine runs are validated on the ephemeral Brev instance below.

- DA2 ONNX Runtime build/tests (`-DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=ON`,
  `-DDEPTHANYTHINGV2_WERROR=ON`): `cmake --build build-ort -j1` rc 0; `ctest` 1/1 passed.
- DA2 helper-only build/tests (`WITH_ONNX_RUNTIME=OFF`, `USE_TENSORRT=OFF`, `WERROR=ON`):
  configure/build rc 0; `ctest` 1/1 passed.
- DA2 native TensorRT static-library compile against staged TensorRT 11.2.1.2 headers/stub libs
  (`build-trt`, `DEPTHANYTHINGV2_USE_TENSORRT=ON`, `WERROR=ON`): rc 0.
- FoundationStereo ONNX Runtime build/tests (`-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON`,
  `-DFOUNDATIONSTEREO_WERROR=ON`): `cmake --build build-ort -j1` rc 0; `ctest` 1/1 passed.
- FoundationStereo helper-only build/tests (`WITH_ONNX_RUNTIME=OFF`, `USE_TENSORRT=OFF`,
  `WERROR=ON`): configure/build rc 0; `ctest` 1/1 passed (fixed unused `sanitize_depth` guard).
- FoundationStereo native TensorRT static-library compile against staged headers/stub libs
  (`build-trt`, `FOUNDATIONSTEREO_USE_TENSORRT=ON`, `WERROR=ON`): rc 0.
- FoundationStereo `scripts/export_onnx.py` Python syntax: `python3 -m py_compile` rc 0.
- FoundationFlow default Torch-free preset build: `cmake --build build -j1` rc 0; `ctest` 1/1
  passed.
- FoundationFlow inline ONNX depth build (`build-depth`, ONNX Runtime 1.28.0, Torch on):
  `cmake --build build-depth -j1` rc 0; `ctest` 1/1 passed.
- FoundationFlow external ONNX depth build (`build-external-depth`,
  `FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`, local sibling source overrides): rebuild rc 0;
  `ctest` 1/1 passed.
- FoundationFlow external native-TensorRT configure/compile (`build-ext-trt-check`,
  `FOUNDATIONFLOW_WITH_TORCH=OFF -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=OFF
  -DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON -DFOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON
  -DFOUNDATIONFLOW_TENSORRT_ROOTDIR=/home/oli/dependencies/tensorrt-headers
  -DFOUNDATIONFLOW_WERROR=ON` with sibling `FETCHCONTENT_SOURCE_DIR_*` overrides):
  `ff_inference_lib` build rc 0; executable linking requires real TensorRT libraries (Brev).
- `clang-format --dry-run --Werror` on modified C++/header files in all three repositories: rc 0.
- `python3 scripts/check_agent_harness.py`: 455 passed, 0 failed.
- `git diff --check` in all three repositories: rc 0.
- Final combined-tree incremental re-run of all local builds/tests after the concurrent
  safetensors-io edits and final source edits: all rc 0 (transcript in
  `evidence/depth_runtime/trt_backends/local_checks.log`).

### Post-audit repairs (2026-12-29)

An independent read-only audit of the diffs and evidence after the GPU run identified four
issues, fixed and locally re-verified; none changes the GPU-validated `--depth-device tensorrt`
path or model/output shapes:

- `src/depth/depth_frontend.cpp` now forwards a canonical `"tensorrt"` device to the sibling
  configs after validating the accepted aliases, so all documented aliases (`trt`, `engine`,
  `tensorrt-engine`, `tensorrt-execution-provider`, `tensorrtexecutionprovider`) work; previously
  two aliases passed FoundationFlow validation but were rejected by the sibling `validate_config`.
- `depth-anything-v2-cpp-inference/src/depth_anything_v2.cpp` now rejects TensorRT output
  tensors whose element count is not one H×W map (matching the FoundationStereo guard), avoiding
  a possible `memcpy` overflow for a multi-batch pre-built engine.
- Both sibling `CMakeLists.txt` files now fail with a clear error when a supplied
  `*_TENSORRT_ROOTDIR` is missing `include/NvInfer.h`, instead of falling through to a download;
  expected-failure configure checks passed for both (`da2_bad_rootdir_cfg=1`,
  `fs_bad_rootdir_cfg=1` in `local_checks.log`).
- `docs/depth-frontends.md` clarifies that DA V2/DA3 native TensorRT mode requires fixed
  spatial inputs, and the DA2 README wording was corrected.

All local builds/tests/format/harness checks were re-run after these repairs and pass (see the
post-audit section of `local_checks.log`).

## Ephemeral Brev GPU validation (2026-12-29)

One bounded NVIDIA Brev instance was provisioned for this packet and is closed after copying
artifacts (see Cleanup). No GPU state, engines, or files are relied on after closure.

### Environment

- Instance: `ff-depth-trt`, type `massedcompute_A6000_plus` (NVIDIA RTX A6000, driver
  `595.91.07`, 49,140 MiB, 12 vCPU, 62 GiB RAM), Ubuntu 22.04.
- CUDA toolkit 13.3 (`V13.3.73`); TensorRT Enterprise `11.2.1.2`
  (`TensorRT-Enterprise-11.2.1.2-Linux-x86_64-cuda-13.3-Release-external.tar.zst`).
- Python venvs: export/reference `torch 2.8.0+cu128`, `onnxruntime 1.23.2` (CPU provider);
  FoundationFlow C++ build `torch 2.8.0` CPU wheel (LibTorch CPU core; depth pre-stage uses GPU
  TensorRT).
- Sources uploaded as tarballs of the modified sibling libraries and the FoundationFlow
  TRT-integrated snapshot; `FETCHCONTENT_SOURCE_DIR_*` pointed at them.
- Model/asset hashes:
  - DA2 Metric Indoor Small ONNX (`depth_anything_v2_metric_indoor_small.onnx`, 103,100,586 B):
    SHA-256 `e994951688ccb2ba6b5a87155bdab2cc7905b01e2d51f46acb29aba56f95c3bd`.
  - FoundationStereo official checkpoint `model_best_bp2.pth`: SHA-256
    `60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`.
  - FoundationStereo mixed-precision ONNX from upstream `scripts/make_onnx.py`
    (`foundation_stereo.onnx`, 448×672, `valid_iters=16`): SHA-256
    `7a10860c8066088eb496056aea2d09ddc60ca04ce12e6934aa69fe1e7afc1b34` (upstream autocast
    default). This graph failed TensorRT 11 strongly typed engine build on the A6000 during
    development: `No low-precision conv kernel available ... Failing node:
    /cost_agg/conv_patch/conv_patch.0/Conv` (FP16 Conv3D). The failed-attempt log was overwritten
    by the successful FP32 rerun and is not in the collected evidence; the collected evidence
    contains the successful FP32 export/build logs.
  - FoundationStereo pure-FP32 ONNX exported with the sibling exporter
    `--height 448 --width 672 --valid-iters 16 --fp32` (`foundation_stereo_fp32.onnx`,
    1,492,213,532 B): SHA-256
    `6a4f576cfae3c2fafee1f371c2f46d42d621a412a961c76f95fc3f6cc06ab983`. All 969 initializers are
    FP32 (checked ad hoc with `onnx` on the instance; that inspection output is not separately
    logged), and the engine built successfully with the strongly typed builder.
  - DA3Metric-Large fixed 504×504 ONNX (`da3metric-large-504.onnx`): SHA-256
    `13e5727d8cd7f1078e591d993f93b80050c6f512a8c0c3f9d1cdb9d39e8e1573`. The shape-specialized
    equivalent used for TRT (`da3metric-large-504-trt.onnx`; dead conditional Squeeze branch
    replaced by Identity and output shape normalized to `[1,504,504]`): SHA-256
    `9619321964b3129ce7880af5d9d25fe2785bbd83dbaf0027dd31c017d0777848`.
  - FoundationFlow weights `foundationflow_v1.safetensors` (standard converted checkpoint):
    SHA-256 `1b82eb4a1dc9a5a065cd6ba59ce08eb32cd313dd988e145617c8ffecc5b71e0d`. (The legacy
    FFW1 `foundationflow_v1.ffweights` file is not readable by the current safetensors loader.)

### Builds and tests on the instance (with `-Werror`)

- `depth-anything-v2-cpp-inference`: configured with `DEPTHANYTHINGV2_WITH_ONNX_RUNTIME=OFF`,
  `DEPTHANYTHINGV2_USE_TENSORRT=ON`, `DEPTHANYTHINGV2_TENSORRT_ROOTDIR`, `WERROR=ON`,
  tests/apps on; built and `ctest` 1/1 passed.
- `foundation-stereo-cpp-inference`: configured with `FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF`,
  `FOUNDATIONSTEREO_USE_TENSORRT=ON`, `FOUNDATIONSTEREO_TENSORRT_ROOTDIR`, `WERROR=ON`,
  tests/apps on; built and `ctest` 1/1 passed.
- FoundationFlow external native-TensorRT build (`FOUNDATIONFLOW_WITH_TORCH=ON`,
  `FOUNDATIONFLOW_WITH_ONNX_RUNTIME=OFF`, `FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`,
  `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`, `FOUNDATIONFLOW_TENSORRT_ROOTDIR`,
  `FOUNDATIONFLOW_WERROR=ON`, sibling source overrides): configure/build rc 0; linked
  `ff_demo`/`ff_batch`/`unit_tests` against real TensorRT 11.2.1.2 and CUDA 13.3.
- FoundationFlow `ctest` (`build-ext-trt`): after one repair pass, `UnitTests` (36 GoogleTest
  cases; suite list in `local_checks.log`) passed 1/1 ctest target. The first run failed
  `DepthBackend.ConfigValidationAndCompiledRuntimeProbe` because
  the native TRT build validated the default `cpu` device before the invalid-model probe; the
  test now selects `tensorrt` for that probe and the capability probes were corrected to return
  false/empty when `FOUNDATIONFLOW_DEPTH_TENSORRT` is selected.

### Real-model TensorRT engine runs and parity

Standalone sibling CLIs (CPU ONNX Runtime Python reference on the same ONNX files):

| Model | Run | Time | Max RSS | Notes |
|---|---|---|---|---|
| DA V2 Metric Indoor Small (518×518) | fresh engine build + frame 1 | 28.90 s | 2,353,264 kB | engine cached at `depth_anything_v2_metric_indoor_small.engine` (161,403,044 B) |
| DA V2 | cached engine frame 2 | 0.79 s | 622,800 kB | |
| DA V2 | cached engine frame 1 repeat | 0.75 s | 622,524 kB | repeat max abs diff 0.0 |
| FoundationStereo FP32 (448×672) | fresh engine build + inference | 8:35.20 | 12,853,112 kB | engine 2,266,221,916 B |
| FoundationStereo FP32 | first cached-engine inference / repeat | 4.94 s / 5.72 s | ~2,664,000 kB | repeat max abs diff 0.0 |

- DA V2 TRT vs Python ORT CPU reference (`tests/parity/depth_da2_real_check.py`, 1280×720
  demo frames): frame 1 max abs diff 0.008428 m / mean 0.0003516 m; frame 2 max abs diff
  0.006940 m / mean 0.0003170 m.
- FoundationStereo TRT vs Python ORT CPU reference
  (`tests/parity/depth_foundationstereo_real_check.py`, 960×540 stereo pair, baseline 0.063 m,
  min disparity 0.5 px): max abs diff 0.01006 m / mean 3.05e-5 m, 0 non-zero mismatch pixels,
  PASS (limit 1.0 m).
- Determinism: repeated TRT inference max abs diff 0.0 for DA V2 and FoundationStereo.

FoundationFlow external TRT `ff_demo` with `--depth-backend {da2,da3,foundationstereo}
--depth-device tensorrt` and real `foundationflow_v1.safetensors` weights on CPU core:

| Backend | Depth estimate (cached TRT) | `ff_demo` wall time / max RSS | Depth parity vs Python ORT CPU |
|---|---|---|---|
| `da2` | 135 ms | 24.15 s / 3,401,660 kB | 2 frames: max 0.00692 / 0.00366 m, mean 0.000329 / 0.000299 m |
| `da3` | 116 ms | 1:05.35 / 4,358,140 kB (includes fresh DA3 engine build; 1,474,019,460 B engine) | 2 frames: max 0.00619 / 0.00629 m, mean 0.000110 / 0.000114 m |
| `foundationstereo` | 979 ms | 3:52.44 / 6,950,136 kB (CPU core scene-flow dominates: 113,474 ms inference at 960×540) | max 0.01006 m / mean 3.05e-5 m, 0 mismatch px |

- `ff_demo` scene-flow outputs (`flow2d`, `inverse_depth_change`, `flow3d`, `depth2`) were
  finite with expected shapes for all three backends (`ff_output_sanity.json`).
- `--depth-device cpu` in the native TensorRT build exits non-zero with
  `error: this build uses the native TensorRT depth backends; --depth-device must be tensorrt (got 'cpu')`.
- FoundationFlow `ff_demo` depth parity results used the existing parity scripts against Python
  ONNX Runtime CPU (`tests/parity/depth_{da2,da3,foundationstereo}_real_check.py`, script limit
  1.0 m). Measured maxima across all five checks are 0.0062–0.0101 m, within the earlier
  0.05 m cross-provider GPU tolerance as well.

### Evidence copied locally

Copied to `evidence/depth_runtime/trt_backends/` (71-file, 32 MiB archive with SHA-256
`e382ea1e27df1ee2bf8c20f2c9063303126866d1f0634569fd3c4bfa00cbec0d`, plus local check transcript
and Brev cleanup proof added locally; 73 files total). The 56 non-array files are committed;
the 17 raw `.npy` arrays (32 MiB) are kept out of Git by `.gitignore` per repository evidence
convention and remain only in the local archive:

- `logs/` — sibling CMake build/test logs, FoundationFlow configure/build/test logs,
  `ff_demo`/`ff_bad_device` logs and `/usr/bin/time -v` timing/RSS files, FS FP32 export log
  and engine build log/time. (`fs_download.log` was empty; checkpoint hash verification is in
  `fs_checkpoint_sha256.txt` and `logs/fs_export_fp32.log`.)
- `trt_da2/`, `trt_fs/`, `ff_da2/`, `ff_da3/`, `ff_fs/` — parity JSON (raw `.npy` arrays kept
  outside Git).
- `run_metadata.txt`, `metadata_extra.txt`, `run_depth.log`, `build_ff_run.log`,
  `ff_output_sanity.json`, `trt_checks.json`, `fs_checkpoint_sha256.txt`,
  `foundation_stereo_fp32.onnx.sha256`, `local_checks.log`, `brev_ls_after_delete.txt`.

### Limitations and notes

- Local host has no GPU; local TensorRT checks are compile-only against staged TensorRT 11.2.1.2
  headers and stub libraries. Real TensorRT linking, engine builds, inference, and parity ran
  only on the ephemeral A6000 and are recorded above.
- FoundationStereo's upstream mixed-precision (`autocast`) ONNX contains an FP16 Conv3D that
  TensorRT 11's strongly typed builder cannot instantiate on the A6000. Native TensorRT mode
  therefore requires the pure-FP32 export (`scripts/export_onnx.py --fp32`); the default ONNX
  export and ONNX Runtime backend are unchanged. This is documented in the sibling README and
  `docs/depth-frontends.md`.
- FoundationStereo TRT engine building needs a large builder workspace (raised from 1→4→16 GiB;
  the mixed graph needed >4 GiB before failing on the FP16 Conv3D; the FP32 graph succeeded with
  16 GiB) and takes 8.5 minutes / ~12.9 GiB max RSS on the A6000 host.
- DA3 TensorRT reference backend (R-3): the existing DA3 TensorRT backend builds and runs a
  504×504 fixed-shape metric graph (engine `1,474,019,460 B`, depth estimate 116 ms, parity max
  0.0063 m). The earlier local DA3 ONNX export (`13e572...`) contained an old conditional
  `Squeeze` branch (`If` node) that TensorRT's ONNX parser rejects with a shape error; the
  validation used a shape-specialized equivalent (`961932...`) that replaces the dead branch
  (condition false for fixed 504×504 input) with `Identity` and normalizes the declared output
  rank to `[1,504,504]`. No DA3 C++ change was needed; the current DA3 exporter's
  `MonocularWrapper` no longer emits the Python `if` (documented in the DA3 repo).
- Brev snapshot: the FoundationFlow snapshot uploaded for the GPU run was packed before the
  concurrent unrelated `safetensors-io` working-tree edits appeared; local checks were re-run
  on the final combined tree after those edits and passed (see `local_checks.log`).
- With user authorization the sibling native-TensorRT commits were pushed (DA2 `db01b58`,
  FoundationStereo `fe39e25`), and `cmake/Dependencies.cmake`, `docs/depth-frontends.md`, and
  `THIRD_PARTY_NOTICES.md` now pin those commits. The GPU run used `FETCHCONTENT_SOURCE_DIR_*`
  overrides; the refreshed pins were verified locally with a fresh external FetchContent
  configure without source overrides (`local_checks.log`).

## Cleanup

The ephemeral Brev instance `ff-depth-trt` (`igo3fwb3ng`) was deleted immediately after the
evidence archive was copied locally and verified by SHA-256. `brev ls` reports
`No instances in org olibartfast-hq` (recorded in
`evidence/depth_runtime/trt_backends/brev_ls_after_delete.txt`); no inference processes were
running at collection time (`metadata_extra.txt`). The local host has no GPU state and all
engines/models remain only on the deleted instance.

## Verdict

**PASS** for R-1..R-6 with the recorded limitations (FoundationStereo native TRT requires the
pure-FP32 `--fp32` export; DA3 TRT validation used a shape-specialized equivalent of the old
export). Local helper/ORT/TRT compile checks, formatting/harness checks, the ephemeral A6000
run, parity checks, evidence copy, instance cleanup, post-audit source repairs with local
re-verification, sibling commit/push (`db01b58`, `fe39e25`), and refreshed FetchContent pins
all passed.
