# Selected Development Methodology

Selected with `select-development-methodologies` for the FoundationFlow C++ inference port.

## Recommendation

- **Primary:** Demonstration-Driven Development against pinned upstream PyTorch outputs with
  explicit per-stage and end-to-end tolerances.
- **Supporting:** TDD for specifiable C++ helpers, kernels, and contracts; lightweight
  Specification-Driven Development (SDD) using the existing dated packet format under `specs/`.
- **Implementation accelerator only:** Prompt-Driven Development (PDD) may draft code or
  prompts, but prompts are not a source of truth or verification.
- **Explicitly not adopted for the initial port:** EDD, BDD, ADD/ATDD, and heavyweight spec
  tooling.

## Worksheet

```text
Work unit: C++ inference port of FoundationFlow, starting with the runtime/export spike and
           stage-wise parity against the upstream PyTorch implementation.
Correctness kind: Specifiable per input for the port (numerical parity, contract compliance,
                  deterministic edge cases, measured latency/memory). Not statistical model
                  quality.
Author(s) and reviewers: AI coding agents across sessions and handoffs; human owner reviews
                         and accepts; independent verifier checks evidence.
Top failure(s) to prevent: Silent numerical drift from convention mismatches, compounded
                           across 20 recurrent updates; choosing an unworkable export/runtime
                           boundary; unverified claims of parity or performance.
Blast radius and reversibility: Local research repository; reversible; no safety-critical
                                deployment.
Existing artifacts and checks: Upstream repository and paper, upstream demo pair, selected
                               methodology, harness configs, and wave plan. No project C++
                               scaffold or frozen reference fixtures yet.
Primary practice: Demonstration-Driven Development.
Supporting layers: TDD for specifiable units; lightweight SDD for multi-session intent,
                   handoffs, and validation evidence.
Durable artifacts and locations:
  - specs/<date>-<name>/{requirements,plan,validation}.md
  - docs/pipeline-contract.md
  - reference/** and tests/fixtures/** (verifier-owned golden/reference assets)
  - tests/parity/** and tests/unit/**: parity and unit checks
  - evidence/**: command output, parity tables, performance records
Owners / approvers: Coordinator authors specs and plans; human owner approves acceptance and
                    tolerance changes; verifier owns independent fixtures/checks/evidence;
                    implementers own only their assigned writable paths.
Gates and commands:
  - Wave 0: runtime/export spike and demo-pair reference run before parallel writers.
  - Per change: targeted build/unit/export parity checks in the worktree.
  - Wave gate: parent audits diffs, integrates, runs authoritative build/test/lint, checks gaps.
  - Phase gate: validation.md records exact commands, results, evidence, and limitations.
  - GPU gate: bounded Brev run with evidence copied locally and instance closed immediately.
Independence rule: Golden/reference outputs come from pinned upstream code and requirements,
                  not from C++ implementation. Implementers and coordinator must not weaken
                  verifier-owned fixtures, parity tests, or tolerances; changes require
                  verifier evidence and owner approval.
Revisit trigger / date: Add EDD only when work becomes judging or changing statistical
                       accuracy across datasets or models (for example quantization, a new
                       depth model, or benchmark-suite accuracy claims). Add ADD/ATDD only if
                       acceptance criteria or target hardware/backend become disputed. Revisit
                       after the Wave 0 spike.
```

## Why this fits

The port's correctness is specifiable per input: with fixed inputs and precision tier, the C++
implementation should reproduce the pinned upstream reference within declared tolerances. A
concrete reference output and tolerance make mismatches visible earlier and more cheaply than
prose requirements or imagined dataset evals. Errors compound across the four-scale,
20-update decoder and camera-motion fusion, so stage-wise reference comparisons are essential.

EDD would apply to a different question: whether scene-flow quality is statistically acceptable
across representative data. That is not the initial port's acceptance question. It becomes
relevant only if the work changes model quality or makes dataset-level accuracy claims.

## Artifact and gate map

| Practice | Artifact | Owner | Gate / failure response |
|---|---|---|---|
| Demonstration-Driven | Pinned upstream reference oracle, stage dumps, demo and edge-case fixtures with tolerances | Verifier owns fixtures/reference; coordinator may bootstrap in Wave 0 before handoff | C++ output compared with upstream reference at recorded tolerance. Mismatch blocks integration; isolate the diverging stage. |
| TDD | `tests/unit/**` GoogleTest suites for preprocessing, padding, normalization, sampling, correlation, upsampling, rigid-fit primitives, fusion helpers, backend contracts | Implementing workers for their modules; verifier owns independent parity checks | Test fails before fix and passes afterward; runs through CTest/CI without requiring weights where possible. |
| Lightweight SDD | `specs/{mission,tech-stack,roadmap}.md`, dated packets, `docs/pipeline-contract.md`, `specs/waves/current.md`, `AGENTS.md` | Coordinator authors; human owner approves; verifier evidence recorded in `validation.md` | Phase closes only with exact commands, results, evidence, and limitations recorded. Start with the runtime-spike packet. |
| PDD | Optional prompts/drafts | Implementer | Never accepted as evidence; same gates apply. |
| EDD | Deferred | — | Add only under the revisit trigger. |

## Independence and bounded repair

- Reference outputs and tolerances are derived from the pinned upstream implementation and
  requirements, not from the C++ code under test.
- Verifier-owned fixtures, parity tests, tolerances, and evidence are read-only to
  implementers and to the coordinator during implementation.
- Tolerance changes require explicit owner approval and technical justification, such as the
  difference between FP32 and BF16 precision tiers.
- Allow at most two focused repair passes per failing stage; then escalate with the failing
  fixture, expected versus actual values, and suspected cause.

## First slice

1. Pin upstream commit, config, and checkpoint hash; create the runtime-spike packet.
2. Generate reference outputs from the upstream demo pair plus a stage-dump fixture format.
3. Freeze the graph/runtime boundary and tensor contracts.
4. Run the chosen runtime path through one complete FP32 demo-pair parity check with recorded
   latency and memory. Only then launch Wave 1 writers.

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
