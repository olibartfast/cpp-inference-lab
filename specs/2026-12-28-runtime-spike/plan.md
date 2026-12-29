# Plan — Wave 0 Runtime/Export Spike and Scaffold

Spec: `specs/2026-12-28-runtime-spike/requirements.md`

Status: **complete — closed 2026-12-29.** All steps below are done; step 6 used the bounded
ONNX export feasibility probe to reject the core hybrid and selected the LibTorch C++ baseline,
with the chosen-runtime FP32 demo/GPU comparison recorded in `validation.md` V-8 (the literal
hybrid benchmark was not executed; documented deviation).

## Steps

1. **Project docs and contract**
   - write `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md`;
   - write `docs/pipeline-contract.md` from the pinned upstream source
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
6. **Runtime/export spike gate (blocked until prerequisites are present)**
   - run reference oracle with PyTorch/cv2 and `foundationflow_v1.pth` on the upstream demo pair;
   - execute the chosen runtime candidate(s) on ephemeral NVIDIA Brev GPU, capture parity,
     latency, memory, and environment metadata locally, close instance immediately;
   - freeze graph boundaries in `docs/pipeline-contract.md`, update `specs/tech-stack.md`,
     `specs/roadmap.md`, and `specs/waves/current.md`.

## Risks / blockers (all resolved at Wave 0 closure)

- `torch` and `cv2` are not installed in the current local Python environment — resolved via
  `$HOME/da3-venv` for offline reference generation.
- `foundationflow_v1.pth` is gated on Hugging Face and not present locally — resolved; local
  gated checkpoint and pinned upstream checkout were used for fixture/evidence generation.
- No local NVIDIA GPU/`nvidia-smi` is available; the runtime comparison requires a bounded
  NVIDIA Brev run after checkpoint access is arranged — completed on ephemeral A6000 Brev
  instances; evidence copied locally and all instances deleted (`brev ls` empty).
- No hybrid benchmarking was performed; the core ONNX Runtime/TensorRT hybrid was rejected
  after the bounded export probe (V-8) and LibTorch C++ baseline evidence was recorded.
