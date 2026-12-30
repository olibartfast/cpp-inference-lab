# Wave Plan — FoundationFlow C++ Inference

Owner: `coordinator` only. Update a status only after verifying the child diff and running the
parent-owned wave gate. Evidence goes under `evidence/` or the active packet's `validation.md`.

## Dependency Plan

### T0: Bootstrap scaffold, runtime/export spike, reference oracle
- **depends_on:** []
- **owner:** coordinator
- **isolation:** inline
- **writable_paths:** `CMakeLists.txt`, `CMakePresets.json`, `cmake/**`, `.github/**`, `.gitignore`, `AGENTS.md`, `.opencode/**`, `apps/**`, `docs/**`, `include/foundationflow/**`, `src/**`, `tests/unit/**`, `tests/parity/**`, `tests/fixtures/**`, `reference/**`, `specs/**`, `evidence/**`, `scripts/**`
- **read_only_refs:** `docs/methodology.md`, `specs/2026-12-28-runtime-evaluation/`, upstream FoundationFlow at pinned commit, upstream demo pair
- **validation:** `python3 scripts/check_agent_harness.py`; local scaffold/sanitizer/Torch-engine checks in `specs/2026-12-28-runtime-evaluation/validation.md` (V-1..V-8 PASS); real upstream demo-pair reference fixture and FP32 C++ LibTorch parity/runtime comparison recorded; bounded ONNX Runtime hybrid comparison recorded on the demo pair (hybrid slower/heavier; `evidence/runtime_comparison/hybrid_comparison/`); runtime decision frozen (LibTorch C++ baseline); all Brev instances closed
- **status:** verified

### T1: Offline graph export and export parity
- **depends_on:** [T0]
- **owner:** export-worker
- **isolation:** worktree
- **writable_paths:** `deploy/**`, `tests/export/**`
- **read_only_refs:** `docs/pipeline-contract.md`, `specs/tech-stack.md`, upstream FoundationFlow at pinned commit, frozen graph/tensor contract, checkpoint manifest
- **validation:** exact export and ONNX-vs-PyTorch parity commands recorded in the Wave 0 packet; leave changes uncommitted in the worktree
- **status:** pending

### T2: Native kernels and backend runner
- **depends_on:** [T0]
- **owner:** kernel-worker
- **isolation:** worktree
- **writable_paths:** `include/foundationflow/kernels/**`, `include/foundationflow/backends/**`, `src/kernels/**`, `src/backends/**`, `tests/unit/kernels/**`, `tests/unit/backends/**`
- **read_only_refs:** `docs/pipeline-contract.md`, `specs/tech-stack.md`, frozen interfaces, verifier reference fixtures, `CMakeLists.txt`
- **validation:** exact targeted build, unit-test, and stage-parity commands recorded in the Wave 0 packet; leave changes uncommitted in the worktree
- **status:** pending

### T3: Independent parity fixtures and tests
- **depends_on:** [T0]
- **owner:** verifier
- **isolation:** worktree
- **writable_paths:** `reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**`
- **read_only_refs:** pinned upstream FoundationFlow, `docs/pipeline-contract.md`, Wave 0 packet requirements and tolerances, production code
- **validation:** reference fixture generation and test compilation/execution commands recorded in the Wave 0 packet; derive expected values from upstream, never from C++
- **status:** pending

### T4: Core FoundationFlow pipeline and demo CLI (produces public scene flow)
- **depends_on:** [T0]
- **owner:** coordinator
- **isolation:** inline
- **writable_paths:** `CMakeLists.txt`, `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `include/foundationflow/api.hpp`, `include/foundationflow/config.hpp`, `include/foundationflow/types.hpp`, `include/foundationflow/preprocessing.hpp`, `include/foundationflow/postprocessing.hpp`, `include/foundationflow/runtime.hpp`, `include/foundationflow/decoder.hpp`, `include/foundationflow/rigid_prior.hpp`, `include/foundationflow/camera_motion_fusion.hpp`, `src/core/**`, `src/models/**`, `apps/**`, `tests/unit/core/**`, `tests/unit/models/**`
- **read_only_refs:** `docs/pipeline-contract.md`, `specs/tech-stack.md`, frozen graph/tensor contract, T1 export interfaces, T2 backend/kernel interfaces
- **validation:** orchestration unit tests plus `ff_demo` CLI output (flow2d, inverse_depth_change, flow3d, depth2) on the upstream demo pair after T1 and T2 are integrated; output parity/evidence recorded in the Wave 1 packet
- **status:** pending

### T5: Integrated parity, performance, and Wave 2 verification
- **depends_on:** [T1, T2, T3, T4]
- **owner:** verifier
- **isolation:** worktree
- **writable_paths:** `reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**`
- **read_only_refs:** integrated coordinator tree, `docs/pipeline-contract.md`, Wave 1 evidence, `specs/waves/current.md`
- **validation:** parent-run authoritative build/test/lint plus verifier stage-parity and end-to-end demo parity; GPU timing/memory only through a bounded Brev runbook with evidence copied locally and the instance closed immediately
- **status:** pending

### T6: Native TensorRT backends for fetched depth model libraries
- **depends_on:** [T0]
- **owner:** coordinator
- **isolation:** inline
- **writable_paths:** `cmake/Dependencies.cmake`, `src/CMakeLists.txt`, `src/depth/**`, `include/foundationflow/depth_frontend.hpp`, `docs/**`, `specs/**`, `README.md`, `THIRD_PARTY_NOTICES.md`, `tests/parity/**`, `evidence/**`; plus sibling fetched libraries `../depth-anything-v2-cpp-inference/**` and `../foundation-stereo-cpp-inference/**` (coordinator-only, outside this tree's worktree isolation)
- **read_only_refs:** `specs/2026-12-29-tensorrt-depth-backends/requirements.md`, `docs/depth-frontends.md`, `docs/pipeline-contract.md`, sibling `depth-anything-3-cpp-inference` TensorRT backend pattern, pinned TensorRT 11.2.1.2 + CUDA 13.3
- **validation:** local helper/ORT/TRT-compile builds and unit tests; one bounded ephemeral Brev A6000 run building real DA V2 and FoundationStereo TensorRT engines with parity against Python ONNX Runtime, evidence copied to `evidence/depth_runtime/trt_backends/`, instance closed immediately and `brev ls` empty; packet `validation.md` recorded before status update
- **status:** verified

## Wave 0 closure (2026-12-29)

T0 is **verified** and Wave 0 is closed. Evidence and decision rationale are in
`specs/2026-12-28-runtime-evaluation/validation.md` V-8, `evidence/runtime_comparison/hybrid_comparison/`,
`docs/pipeline-contract.md` §5, and `specs/tech-stack.md`. The runtime decision selected the
LibTorch C++ baseline after an ONNX Runtime hybrid prototype was benchmarked and found slower
and heavier; T1/T2 production export/native-kernel work remains deferred and its rows are
`pending` only as placeholders until a new dated packet re-scopes the next wave; the core
engine and CLIs already exist inline. Closing Wave 0 does not launch Wave 1 writers.

## Wave Schedule

| Wave | Tasks | Isolation | Parent-owned wave gate |
|---|---|---|---|
| 0 | T0 | Inline coordinator only | Harness check passes; scaffold builds; runtime/export decision, contract, reference oracle, and one complete FP32 demo-pair reference run are recorded |
| 1 | T1, T2, T3, T4 | T1/T2/T3 in one worktree each, launched in one parallel batch; T4 by coordinator inline in integration-tree core paths | Audit all child diffs, verify coordinator core unit tests, integrate T1/T2, run integrated build/unit/export checks and `ff_demo` output parity, verify changed paths and no weakened checks |
| 2 | T5 | Fresh verifier worktree; at most one bounded Brev run | Parent audits evidence, reruns authoritative checks, updates `validation.md` and this plan, cleans up worktrees |

## Gate Rules

- No task starts until every `depends_on` entry is `verified`.
- The coordinator is the sole editor of this file.
- A child's claimed check does not update a status by itself; the parent inspects the diff and
  reruns the authoritative integrated commands.
- Under the frozen LibTorch C++ decision, the T4 `FoundationFlow::predict`/`ff_demo` path
  produces the full public output directly; T1/T2 hybrid export/kernel tasks are deferred and
  this rule applies only if a future packet re-activates them. T5 verifies outputs but does not
  author the pipeline.
- After Wave 1 integrates, launch the Wave 2 verifier fresh; do not reuse a writer session.
- Close any Brev GPU instance immediately after its single bounded run and copy all evidence
  into the local tree before closing.
