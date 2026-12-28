# Wave Plan — FoundationFlow C++ Inference

Owner: `coordinator` only. Update a status only after verifying the child diff and running the
parent-owned wave gate. Evidence goes under `evidence/` or the active packet's `validation.md`.

## Dependency Plan

### T0: Bootstrap scaffold, runtime/export spike, reference oracle
- **depends_on:** []
- **owner:** coordinator
- **isolation:** inline
- **writable_paths:** `CMakeLists.txt`, `CMakePresets.json`, `cmake/**`, `.github/**`, `.gitignore`, `AGENTS.md`, `.opencode/**`, `apps/**`, `docs/**`, `include/foundationflow/**`, `src/**`, `tests/unit/**`, `tests/parity/**`, `tests/fixtures/**`, `reference/**`, `specs/**`, `evidence/**`, `scripts/**`
- **read_only_refs:** `docs/methodology.md`, `specs/2026-12-28-runtime-spike/`, upstream FoundationFlow at pinned commit, upstream demo pair
- **validation:** `python3 scripts/check_agent_harness.py`; local scaffold checks in `specs/2026-12-28-runtime-spike/validation.md`; real upstream reference run and runtime comparison pending checkpoint/torch/GPU access (close any Brev instance immediately after the run)
- **status:** running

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
- Full FoundationFlow public output is produced only by the integrated T1 + T2 + T4 pipeline
  exposed through the T4 `ff_demo`/API; T1 or T2 alone only outputs intermediate graph tensors
  or kernels. T5 verifies outputs but does not author the pipeline.
- After Wave 1 integrates, launch the Wave 2 verifier fresh; do not reuse a writer session.
- Close any Brev GPU instance immediately after its single bounded run and copy all evidence
  into the local tree before closing.
