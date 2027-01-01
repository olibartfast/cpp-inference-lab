# Roadmap — SceneAnything C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2026-12-31)
- **Outcome:** registered SceneAnything case study, pinned the paper, NVIDIA project page, official project-page repository, supplementary material and available `.blend` scene metadata; recorded the agentic system contract, release status, license boundary and explicit unknowns; added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2026-12-31-scoping/validation.md), [sources](2026-12-31-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — Obtain the official release, resolve licenses and select a bounded slice

- **Status:** blocked (upstream harness/code, agent instructions, libraries and evaluation records not released as of 2026-12-31)
- **Outcome:** pin the official harness/release revision and dependency versions, confirm code/asset/component licenses, decide whether to track the system contract only or one bounded learned component/tool, and freeze an independent reference artifact with hashes and expected outputs.
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the official revision, license boundary, bounded slice, reference artifact, predeclared tolerances and asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** determine how the selected slice (for example a vision-model graph, a preprocessing/tool stage or a Blender-scene validation contract) can execute natively in C++, recording input/output shapes, dynamic axes, model/tool split, Blender/Cycles dependencies and export limits.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared hardware/memory budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ path for the bounded slice with model-free preprocessing/postprocessing tests and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen artifact/fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold timing, memory and, if in scope, task-quality checks on stated hardware, input size, precision and method, separated from correctness claims.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and license review)
- **Outcome:** smallest platform-facing contract and runtime assets if the license and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and license decision reviewed; no automatic promotion.

## Deferred / revisit

- Reimplementing the full multi-agent pipeline in C++, embedding Blender/Cycles, reproducing commercial-agent orchestration, rebuilding the 100-scene evaluation set, comparing against all baselines, quantization, backend selection and product integration are out of scope until a later packet selects them.
- Unofficial third-party implementations are excluded from upstream pins and are not part of this roadmap.
