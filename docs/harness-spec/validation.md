# Validation — Coordinating Agent Harness

Spec: `docs/harness-spec/requirements.md` · Date: 2026-12-28

## Automated checks

```bash
python3 scripts/check_agent_harness.py
python3 -m json.tool .opencode/opencode.json >/dev/null
opencode debug agents
opencode debug config
```

- [x] **V-1 Harness validation script:** `python3 scripts/check_agent_harness.py` passes all
  static and simulated-permission checks (see Evidence Log below).
- [x] **V-2 Config JSON:** `python3 -m json.tool .opencode/opencode.json` succeeds.
- [x] **V-3 OpenCode V2 live loading:** `opencode debug agents` loads all five configured
  agents with the expected modes and step caps, inherited models (`model=None`), and
  permission rules. `opencode debug config` resolves the project config, `instructions`
  (`docs/agent-harness.md`), worktree directory, and `experimental.subagent_depth: 1`.
- [x] **V-4 Permission simulations:** coordinator can launch only `explorer`,
  `export-worker`, `kernel-worker`, and `verifier`; workers and verifier are denied edits
  outside their owned paths and denied git mutations/package installs/sudo/Brev; explorer is
  read-only; coordinator `git commit` resolves to `ask` and `git push` resolves to `allow`
  (push still requires explicit user authorization).
- [x] **V-5 Required artifacts:** `AGENTS.md`, `docs/agent-harness.md`,
  `docs/handoff-templates.md`, `docs/methodology.md`, `specs/waves/current.md`, this packet,
  and `.gitignore` exist and cross-reference the agent IDs.
- [x] **V-6 Wave plan:** tasks T0-T5 parse with required fields, known owners, valid
  statuses/isolation, existing dependencies, and an acyclic graph.
- [x] **V-7 Whitespace check:** no trailing whitespace found in harness Markdown, JSON, Python,
  or `.gitignore`.
- [ ] **V-8 Subagent end-to-end smoke test:** not run during harness construction to avoid
  spawning agents, mutating repository work, or calling external models. The first real
  child launch is Wave 1 (or a read-only `explorer` when the coordinator needs one) after the
  Wave 0 gate. Record the launch IDs, isolation, and parent verification in the relevant
  packet.

## Evidence log

| ID | Command / check | Result | Notes |
|---|---|---|---|
| V-1 | `python3 scripts/check_agent_harness.py` | PASS — 448 passed, 0 failed, 1 warning | Warning is expected: repository has no initial commit yet, so worktree writers cannot start until one exists |
| V-2 | `python3 -m json.tool .opencode/opencode.json` | PASS | Valid JSON |
| V-3 | `opencode debug agents` / `opencode debug config` | PASS | Five custom agents loaded; config and instruction paths resolved; no model overrides |
| V-4 | Permission simulation inside `scripts/check_agent_harness.py` | PASS | Covers coordinator, explorer, export-worker, kernel-worker, verifier |
| V-5 | Required-file checks in validation script | PASS | All harness artifacts present |
| V-6 | Wave-plan parser in validation script | PASS | T0-T5 dependency graph valid |
| V-7 | Trailing-whitespace grep | PASS | No matches |

## Environment

- OpenCode CLI: `opencode v2.6.7`
- Repository: initialized on branch `main`; no commits created by harness work.
- No dependencies installed, no models or GPUs called, no Brev instance provisioned.

## Deviations / notes

- Permissions are defense in depth, not a complete sandbox. Shell commands can still write
  files outside `edit` allowlists; worktree isolation and parent diff audits remain required
  and are documented in `docs/agent-harness.md`.
- `git commit` is configured as `ask`; coordinator `git push` is allowed only with explicit
  user authorization, while workers and verifier can run only read-only git subcommands.
- Brev commands are `ask` for the coordinator and `deny` for all child agents. The ephemeral
  Brev protocol (local runbook, evidence copied before close, immediate instance closure) is
  recorded in `AGENTS.md`, `docs/agent-harness.md`, the coordinator/verifier prompts, and the
  Wave 2 gate.
