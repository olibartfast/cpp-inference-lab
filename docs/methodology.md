# Selected Development Methodology

Selected with `select-development-methodologies` for the FoundationFlow C++ inference port.

## Recommendation

- **Primary:** Demonstration-Driven Development against official upstream PyTorch outputs with
  explicit per-stage and end-to-end tolerances.
- **Supporting:** TDD for specifiable C++ helpers, kernels, and contracts; lightweight
  Specification-Driven Development (SDD) using the existing dated packet format under `specs/`.
- **Implementation accelerator only:** Prompt-Driven Development (PDD) may draft code or
  prompts, but prompts are not a source of truth or verification.
- **Explicitly not adopted for the initial port:** EDD, BDD, ADD/ATDD, and heavyweight spec
  tooling.

## Worksheet

```text
Work unit: C++ inference port of FoundationFlow, starting with the runtime evaluation and
           stage-wise parity against the upstream PyTorch implementation.
Correctness kind: Specifiable per input for the port (numerical parity, contract compliance,
                  deterministic edge cases, measured latency/memory). Not statistical model
                  quality.
Author(s) and reviewers: AI coding agents across sessions and handoffs; human owner reviews
                         and accepts; independent checker reviews evidence.
Top failure(s) to prevent: Silent numerical drift from convention mismatches, compounded
                           across 20 recurrent updates; choosing an unworkable export/runtime
                           boundary; unverified claims of parity or performance.
Blast radius and reversibility: Local research repository; reversible; no safety-critical
                                deployment.
Existing artifacts and checks: Upstream repository and paper, upstream demo pair, selected
                               methodology, agent configs, and task plan. No project C++
                               scaffold or frozen reference fixtures yet.
Primary practice: Demonstration-Driven Development.
Supporting layers: TDD for specifiable units; lightweight SDD for multi-session intent,
                   handoffs, and validation evidence.
Durable artifacts and locations:
  - specs/<date>-<name>/{requirements,plan,validation}.md
  - docs/pipeline-contract.md
  - reference/** and tests/fixtures/** (reference assets)
  - tests/parity/** and tests/unit/**: parity and unit checks
  - evidence/**: command output, parity tables, performance records
Owners / approvers: Maintainer authors specs and plans; human owner approves acceptance and
                    tolerance changes; independent checks own reference fixtures/evidence;
                    implementers own only their assigned paths.
Gates and commands:
  - initial phase: runtime evaluation and demo-pair reference run before parallel writers.
  - Per change: targeted build/unit/export checks in an isolated workspace.
  - Integration gate: maintainer audits diffs, integrates, runs authoritative build/test/lint, checks gaps.
  - Phase gate: validation.md records exact commands, results, evidence, and limitations.
  - GPU gate: bounded cloud GPU run with evidence copied locally and the instance closed immediately.
Independence rule: Reference outputs come from official upstream code and requirements,
                  not from C++ implementation. Implementers and maintainer must not weaken
                  reference fixtures, parity tests, or tolerances; changes require
                  recorded evidence and owner approval.
Revisit trigger / date: Add EDD only when work becomes judging or changing statistical
                       accuracy across datasets or models (for example quantization, a new
                       depth model, or benchmark-suite accuracy claims). Add ADD/ATDD only if
                       acceptance criteria or target hardware/backend become disputed. Revisit
                       after the initial evaluation.
```

## Why this fits

The port's correctness is specifiable per input: with fixed inputs and precision tier, the C++
implementation should reproduce the upstream reference within declared tolerances. A
concrete reference output and tolerance make mismatches visible earlier and more cheaply than
prose requirements or imagined dataset evals. Errors compound across the four-scale,
20-update decoder and camera-motion fusion, so stage-wise reference comparisons are essential.

EDD would apply to a different question: whether scene-flow quality is statistically acceptable
across representative data. That is not the initial port's acceptance question. It becomes
relevant only if the work changes model quality or makes dataset-level accuracy claims.

## Artifact and gate map

| Practice | Artifact | Owner | Gate / failure response |
|---|---|---|---|
| Demonstration-Driven | Upstream reference oracle, stage dumps, demo and edge-case fixtures with tolerances | Reference fixtures are owned by independent checks; maintainer may bootstrap the initial set before handoff | C++ output compared with upstream reference at recorded tolerance. Mismatch blocks integration; isolate the diverging stage. |
| TDD | `tests/unit/**` GoogleTest suites for preprocessing, padding, normalization, sampling, correlation, upsampling, rigid-fit primitives, fusion helpers, backend contracts | Module implementers; independent checks own parity tests | Test fails before fix and passes afterward; runs through CTest/CI without requiring weights where possible. |
| Lightweight SDD | `specs/{mission,tech-stack,roadmap}.md`, dated packets, `docs/pipeline-contract.md`, the project task plan, `AGENTS.md` | Maintainer authors; human owner approves; evidence recorded in `validation.md` | Phase closes only with exact commands, results, evidence, and limitations recorded. Start with the runtime evaluation packet. |
| PDD | Optional prompts/drafts | Implementer | Never accepted as evidence; same gates apply. |
| EDD | Deferred | — | Add only under the revisit trigger. |

## Independence and bounded repair

- Reference outputs and tolerances are derived from the official upstream implementation and
  requirements, not from the C++ code under test.
- Reference fixtures, parity tests, tolerances, and evidence are read-only to
  implementers and to the maintainer during implementation.
- Tolerance changes require explicit owner approval and technical justification, such as the
  difference between FP32 and BF16 precision tiers.
- Allow at most two focused repair passes per failing stage; then escalate with the failing
  fixture, expected versus actual values, and suspected cause.

## First slice

1. Pin upstream commit, config, and checkpoint hash; create the runtime evaluation packet.
2. Generate reference outputs from the upstream demo pair plus a stage-dump fixture format.
3. Freeze the graph/runtime boundary and tensor contracts.
4. Run the chosen runtime path through one complete FP32 demo-pair parity check with recorded
   latency and memory. Only then launch parallel implementation work.

## Revisit triggers

- **Add EDD** when evaluating accuracy across KITTI, Spring, ADT-Flow, Dynamic Replica, Panoptic
  Studio, or DROID-Flow, or when changing precision/quantization/model behavior can alter
  statistical quality. Define data subsets, metrics, thresholds, and failure taxonomy first.
- **Add ADD/ATDD** if target hardware, backend, latency budget, packaging, or acceptance
  criteria become disputed among stakeholders.
- **Add BDD** only if multi-role user-visible behavior or domain rules become ambiguous.
- **Drop the SDD packet** for small isolated fixes inside an established contract: use
  Demonstration-Driven checks plus TDD.
- **Use characterization tests first** for any behavior-preserving refactor of existing C++
  code.
