# Requirements — Coordinating Agent Harness

Spec: `docs/harness-spec/requirements.md` · Date: 2026-12-28
Methodology: `docs/methodology.md` (Demonstration-Driven + TDD + lightweight SDD)

## Goal

Implement an OpenCode V2 agent harness for the FoundationFlow C++ inference port that
operationalizes the selected workflow (one coordinator, independent verifier, bounded
worktree-isolated workers) and the `launch-subagents` skill.

## In scope

- [R-1] **Coordinator and bounded roles:** a primary `coordinator` agent plus subagents
  `explorer`, `export-worker`, `kernel-worker`, and `verifier`; depth limited to 1; only the
  coordinator may launch children; at most the four configured child roles are allowed.
- [R-2] **Guardrails:** coordinator owns git and shared files; workers and verifier cannot
  commit, push, checkout, reset, install dependencies, use sudo, or run Brev commands;
  destructive resets are denied; commits and coordinator pushes require explicit approval and
  user authorization.
- [R-3] **Disjoint ownership:** every worker and verifier has explicit writable paths;
  verifier owns `reference/**`, `tests/parity/**`, `tests/fixtures/**`, and `evidence/**`,
  which implementers cannot edit.
- [R-4] **Worktree isolation:** documentation and handoff templates require a fresh worktree
  and branch from an explicitly verified base SHA, parent diff audit, deterministic
  integration, and cleanup of only session-created worktrees.
- [R-5] **Wave protocol:** a parent-owned live plan (`specs/waves/current.md`) with dependency
  tasks, isolation modes, validation commands, statuses, and parent wave gates.
- [R-6] **Ephemeral NVIDIA Brev GPU validation:** bounded one-shot GPU runbook, local evidence
  capture, immediate instance closure on success or failure, and no reliance on remote state
  surviving.
- [R-7] **Durable documentation and templates:** `AGENTS.md`, `docs/agent-harness.md`,
  `docs/handoff-templates.md`, `docs/methodology.md`, and this packet.
- [R-8] **Automated harness validation:** a standard-library Python script checks JSON and
  frontmatter, simulates key permission rules, verifies required files, and parses the live
  wave plan without network access or model calls.

## Out of scope

- Writing the C++ project scaffold or FoundationFlow inference code (Wave 0 tasks).
- Exporting ONNX graphs, selecting the runtime backend, downloading weights, or running GPU
  jobs.
- Installing dependencies, initializing remote repositories, committing, or pushing.

## Constraints

- OpenCode V2 configuration only: `permissions` (not legacy `permission`), `subagent` (not
  `task`), `mode`, `steps`; no deprecated fields.
- Permissions are defense in depth; shell commands can still bypass `edit` allowlists. Parent
  diff audit and worktree isolation remain mandatory.
- No model overrides in agent configs; subagents inherit the session model unless the user
  configures otherwise.
- No subagent may launch another subagent.

## Acceptance criteria

- `python3 scripts/check_agent_harness.py` exits 0 and reports all checks passing.
- `git diff --check` and JSON parsing succeed.
- Permission simulations confirm: coordinator can launch only the four child roles; workers
  and verifier cannot edit outside their owned paths or run git mutations/installs/Brev;
  explorer is read-only; coordinator commit is `ask`, push is allowed with explicit user
  authorization.
- Required docs, templates, spec packet, methodology, and wave plan exist and reference the
  same agent IDs and ownership paths.
