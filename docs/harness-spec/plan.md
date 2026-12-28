# Plan — Coordinating Agent Harness

Spec: `docs/harness-spec/requirements.md`

## Approach

Use OpenCode V2 project configuration for enforceable agent permissions and Markdown agent
files for role prompts. Keep the coordinator as the default primary agent and constrain its
subagent allowlist to the four operational roles. Store the operating procedure, handoff
templates, live wave plan, and automated validation next to the roles so a fresh session can
orient itself from `AGENTS.md`.

## Steps

1. **Project config** — `.opencode/opencode.json`
   - set `default_agent: coordinator`; `experimental.subagent_depth: 1`;
   - point worktrees at `../foundationflow-worktrees`;
   - add global commit-ask, destructive and install/Brev prompts; coordinator push allowed with explicit user authorization;
   - define per-agent `permissions` using ordered rules (last match wins).
2. **Agent prompts** — `.opencode/agents/{coordinator,explorer,export-worker,kernel-worker,verifier}.md`
   - fresh-context role instructions, ownership, checks, stop conditions, return formats;
   - no model overrides; `steps` caps on subagents;
   - document Brev ephemeral GPU rules in coordinator and verifier.
3. **Operating manual and templates** — `docs/agent-harness.md`, `docs/handoff-templates.md`
   - spawn-vs-inline gate, patterns, handoff requirements, worktree lifecycle, wave protocol,
     background completion rules, verification, failure recovery, and Brev protocol.
4. **Repository instructions** — `AGENTS.md`
   - current phase, selected methodology, role/ownership map, hard rules, GPU policy, and
     harness validation command.
5. **Durable methodology and packet** — `docs/methodology.md`,
   `docs/harness-spec/{requirements,plan,validation}.md`
   - record the selected development strategy, artifact/gate map, and evidence for this work.
6. **Live wave plan** — `specs/waves/current.md`
   - parent-owned T0-T5 dependency plan: Wave 0 inline spike, Wave 1 parallel export/kernels/
     verifier fixtures in worktrees plus coordinator core pipeline/CLI inline, Wave 2 fresh
     integrated verification.
7. **Validation script** — `scripts/check_agent_harness.py`
   - standard-library checks for config shape, deprecated fields, frontmatter, required files,
     permission simulations, and wave plan structure; run it and record results.

## Verification

- `python3 scripts/check_agent_harness.py`
- `python3 -m json.tool .opencode/opencode.json >/dev/null`
- `git diff --check` (after repository initialization/staging as applicable)
- Attempt OpenCode config loading against the local service if available; otherwise record
  that validation is static plus schema-compatible.

## Risks and mitigations

- **Permission bypass through shell:** documented as defense in depth; require worktree
  isolation and parent diff audit.
- **Config/file drift:** single validation script checks IDs, modes, rules, and plan structure.
- **Worktree base mistakes:** manual explicit base-SHA workflow documented; do not rely on
  harness default branch behavior.
- **Remote GPU cost or leaked instance:** Brev commands require approval at coordinator level
  and are denied to children; one-shot runbook and immediate closure required.
