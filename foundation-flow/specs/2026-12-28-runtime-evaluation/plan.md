# Plan — Runtime Evaluation and Scaffold

Spec: `specs/2026-12-28-runtime-evaluation/requirements.md`

Status: **complete — closed 2026-12-29.** All steps below are done; step 6 executed the
bounded ONNX Runtime hybrid comparison (exported neural subgraphs + C++/CUDA loops/solvers)
and the chosen-runtime FP32 demo/GPU comparison, recorded in `validation.md` and
`evidence/runtime_comparison/hybrid_comparison/`; the LibTorch C++ baseline was retained because the
hybrid was slower and heavier.

## Steps

1. **Project docs and contract**
   - write `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md`;
   - write `docs/pipeline-contract.md` from the official upstream source
     (`foundationflow/api.py`, `foundationflow/utils/image_ops.py`,
     `foundationflow/configs/foundationflow.yaml`, and the decoder/fusion modules);
   - keep harness implementation records under `docs/harness-spec/`, not `specs/`.
2. **CMake scaffold**
   - `CMakeLists.txt`, `CMakePresets.json`, `cmake/Dependencies.cmake`;
   - `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `.clang-format`, `.clang-tidy`, CI workflow;
   - system OpenCV and GoogleTest first, FetchContent fallback for GoogleTest.
3. **Core C++ slice**
   - `include/foundationflow/config.hpp`, `types.hpp`, `preprocessing.hpp`, `postprocessing.hpp`;
   - `src/core/preprocessing.cpp`, `src/core/postprocessing.cpp`;
   - unit tests for padding, normalization, depth handling, backprojection, clamp, decode/crop,
     and input validation.
4. **Offline reference oracle**
   - `reference/generate_reference.py`: load upstream implementation, run demo pair, save
     prepared inputs, selected backbone/pyramid/context tensors, raw padded flow with fusion
     disabled, and final decoded outputs with fusion enabled;
   - `reference/README.md`: environment, command, output manifest, tolerance policy.
5. **Build and verify locally**
   - configure/build with presets, run CTest, harness validation, `py_compile`, whitespace check;
   - record actual results in `validation.md`.
6. **Runtime/export evaluation gate (blocked until prerequisites are present)**
   - run reference oracle with PyTorch/cv2 and `foundationflow_v1.pth` on the upstream demo pair;
   - execute the chosen runtime candidate(s) on a temporary cloud GPU, capture agreement,
     latency, memory, and environment metadata locally, close instance immediately;
   - freeze graph boundaries in `docs/pipeline-contract.md`, update `specs/tech-stack.md`,
     `specs/roadmap.md`, and `specs/waves/current.md`.

## Risks / blockers (all resolved at initial evaluation closure)

- `torch` and `cv2` are not installed in the current local Python environment — resolved via
  a local CPU PyTorch virtual environment for offline reference generation.
- `foundationflow_v1.pth` is access-restricted on Hugging Face and not present locally — resolved; local
  access-restricted checkpoint and official upstream checkout were used for fixture/evidence generation.
- No local NVIDIA GPU/`nvidia-smi` is available; the runtime comparison requires a bounded
  cloud GPU run after checkpoint access is arranged — completed on a temporary cloud A6000
  instance; evidence copied locally and the instance was deleted.
- The bounded ONNX Runtime hybrid was benchmarked on the demo pair (3829 ms vs 927 ms
  baseline, host RSS 3019 vs 1720 MiB, GPU peak 6842 vs 4194 MiB), so it was not selected
  for the default runtime; TensorRT provider libraries were not installed and remain
  deferred.
