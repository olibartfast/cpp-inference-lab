# AGENTS.md — FoundationFlow C++ Inference

This repository is the C++ inference port of
[FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)). `specs/` holds the FoundationFlow project
constitution, dated feature packets, and the live wave plan. Agent-harness operational docs
and implementation records live under `docs/agent-harness.md`, `docs/methodology.md`, and
`docs/harness-spec/`.

The working tree contains the agent-coordination harness, CMake scaffold, core C++
preprocessing/postprocessing, the LibTorch C++ engine and CLIs, runtime depth frontends,
unit/parity checks, and Wave 0 evidence. Wave 0 is closed (verified 2026-12-29) with the
LibTorch C++ baseline selected as the core runtime.

## Read first

Every primary or subagent session must follow:

1. This file.
2. `docs/agent-harness.md` — roles, delegation gates, isolation, wave and verification protocol.
3. `docs/handoff-templates.md` — required prompt templates and return contracts.
4. `specs/waves/current.md` — parent-owned live task plan.
5. The active dated packet under `specs/` and `docs/methodology.md`.

## Current phase

**Wave 0 — runtime/export spike, done inline by `coordinator` only (status: verified / closed
2026-12-29).** The coordinator has:

- recorded the project constitution (`specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md`) — done;
- created the build scaffold and core preprocessing/postprocessing tests — done (34 tests with
  the Torch engine; sanitizer checks pass);
- established the offline upstream reference oracle — executed against pinned upstream and
  the gated checkpoint (`tests/fixtures/demo_640_fp32`);
- frozen the graph/runtime boundary and tensor contracts in `docs/pipeline-contract.md` —
  LibTorch C++ baseline selected as core runtime after an ONNX Runtime hybrid prototype
  (exported encoder/update/mask subgraphs + C++/CUDA loops) was benchmarked at 3829 ms vs
  927 ms and higher host/GPU memory; optional ONNX Runtime depth pre-stage remains separate;
- passed the FP32 demo-pair reference run and runtime comparison — CPU FP32 `flow2d` MAE
  `1.97e-6 px`; ephemeral A6000 CUDA FP32 six-pair parity `1.71e-4 px` MAE, geometric-mean
  `1.17×` vs upstream PyTorch with latency/memory recorded; bounded hybrid comparison
  evidence in `evidence/runtime_comparison/hybrid_comparison/`; all ephemeral Brev instances deleted
  (`brev ls` empty).

Active packet: `specs/2026-12-28-runtime-evaluation/` (V-1..V-8 PASS, including the R-6 ONNX
Runtime hybrid comparison). Wave 1+ tasks in
`specs/waves/current.md` remain pending and require a new dated packet to re-scope under the
LibTorch decision before any worktree-isolated writers are launched.

## Selected development methodology

- **Primary:** Demonstration-Driven Development against pinned upstream PyTorch outputs
  with explicit per-stage and end-to-end tolerances.
- **Supporting:** TDD for specifiable C++ units and helpers; lightweight Specification-Driven
  Development using dated `specs/<date>-<name>/{requirements,plan,validation}.md` packets.
- **Not adopted for the port:** EDD, BDD, ADD/ATDD, heavyweight spec tooling. Revisit EDD only
  when the work changes from port parity to judging or changing model accuracy across data.

The full rationale and gate map are in `docs/methodology.md`.

## Agent roles and ownership

| Agent | Mode | Writable paths | Purpose |
|---|---|---|---|
| `coordinator` | primary | Integration tree; all shared files | Plans waves, delegates, owns git/plans/contracts, integrates and verifies |
| `explorer` | subagent | none (read-only) | Bounded code, doc, or log investigation with cited evidence |
| `export-worker` | subagent (worktree) | `deploy/**`, `tests/export/**` | Offline Python export, graph wrappers, export parity checks |
| `kernel-worker` | subagent (worktree) | `include/foundationflow/kernels/**`, `include/foundationflow/backends/**`, `src/kernels/**`, `src/backends/**`, `tests/unit/kernels/**`, `tests/unit/backends/**` | Native kernels, graph runners, unit tests |
| `verifier` | subagent (worktree) | `reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**` | Independent reference fixtures, parity tests, audited evidence |

The coordinator owns `CMakeLists.txt`, `cmake/**`, `.github/**`, shared headers under
`include/foundationflow/` outside the two worker subdirectories, core/decoder code, `apps/**`,
`specs/**`, `docs/**`, `.opencode/**`, `AGENTS.md`, and `scripts/**`.

## Hard coordination rules

- **Single writer:** no two agents edit the same file or shared plan at once. The coordinator
  is the only agent that updates `specs/waves/current.md` and shared specs.
- **Worktree isolation:** every implementation or verifier write uses a fresh git worktree
  and short-lived branch created from the exact verified base SHA. Do not rely on a harness
  default branch. See `docs/agent-harness.md`.
- **Depth 1:** subagents cannot launch other subagents. Use only the four configured child
  roles. Launch independent children in one parallel batch and never poll or sleep.
- **Parent owns git:** workers and verifier do not commit, push, checkout, reset, or merge.
  The coordinator commits or pushes only when the user has authorized it; explicit user
  authorization is required for push.
- **No silent installs or side effects:** do not install dependencies, download weights, or
  provision external resources without explicit user authorization. Workers are denied
  package-manager, `sudo`, and Brev commands.
- **Independent judge:** implementers never edit verifier-owned fixtures, parity tests,
  tolerances, or evidence. Tolerance changes require verifier evidence and owner approval.
- **Bounded repair:** at most two focused repair passes per failing stage, then escalate with
  the failing fixture and mismatch details.
- **Verify claims in the parent:** inspect `git status` and diffs for scope, cite `file:line`,
  and run the integrated authoritative checks before accepting a wave.

## GPU validation on NVIDIA Brev

NVIDIA Brev is used only for transient GPU tests. The instance is closed as soon as the test
finishes. The coordinator must:

1. Prepare the exact commands, inputs, expected artifacts, and pass/fail criteria locally first.
2. Run one bounded GPU test at a time, with no long-lived daemons or unapproved installs.
3. Copy logs, parity results, timings, peak memory, and GPU/driver metadata into the local
   `evidence/` or `specs/**/validation.md` record before closing.
4. Close the Brev instance immediately after the test, including on failure; never leave it
   running and never depend on remote state surviving.
5. Note explicitly in the validation record that the GPU run was ephemeral and what could
   not be verified locally.

## Validation of this harness

Run:

```bash
python3 scripts/check_agent_harness.py
```

The script validates the OpenCode config, agent files, permission simulations, required
documents, and the live wave plan without calling models or network services.

## Target repository conventions

These follow the sibling C++ inference repositories and are confirmed in Wave 0:

- C++20, CMake, OpenCV, GoogleTest/CTest; warnings clean with `-Wall -Wextra -Wpedantic`.
- Core runtime split selected by Wave 0: LibTorch C++ baseline (FP32, CPU/CUDA device at
  runtime); ONNX Runtime optional for runtime depth frontends only; TensorRT/core ONNX hybrid
  deferred; one compile-time backend per binary where practical.
- Python only for offline export and fixture generation; no Python runtime dependency.
- CLI/demo output and upstream parity are recorded in validation evidence, never asserted
  without commands and results.

## Key references

- Upstream code: <https://github.com/nvidia-isaac/FoundationFlow>
- Paper: <https://arxiv.org/abs/2612.02196>
- Reference scaffold: <https://github.com/olibartfast/cpp-inference-lab/tree/main/case-studies/foundation-pose>
- Reference export/parity patterns: <https://github.com/olibartfast/cpp-inference-lab/tree/main/case-studies/depth-anything-3>
- Harness skill used: `launch-subagents` from <https://github.com/olibartfast/skills>
