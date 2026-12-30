# Agent Harness — Operating Manual

This manual implements the `launch-subagents` skill for the FoundationFlow C++ inference
repository. It is operational guidance for the coordinator and every child agent. The live
task list is `specs/waves/current.md`; the selected development methodology is recorded in
`docs/methodology.md`.

## 1. Roles and isolation

| Agent | Mode | Effective isolation | Responsibility |
|---|---|---|---|
| `coordinator` | primary | Parent session; owns integration tree and git | Plan, delegate, integrate, verify, update shared plans, escalate |
| `explorer` | subagent | Read-only, no shell except read-only git | Bounded investigation with exact evidence |
| `export-worker` | subagent | Own git worktree; edits `deploy/**`, `tests/export/**` only | Offline Python export, graph wrappers, export parity |
| `kernel-worker` | subagent | Own git worktree; edits kernel/backend paths only | C++/CUDA kernels, graph runners, focused unit tests |
| `verifier` | subagent | Own git worktree; edits `reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**` only | Independent fixtures, parity checks, audits, verdicts |

Only the coordinator may launch children. Subagents are configured to deny `subagent *`, and
the project sets `experimental.subagent_depth` to `1`. Keep concurrency at two or three
children; never exceed two simultaneous writers.

Permissions are defense in depth, not a complete sandbox. Shell commands can still create
files outside the `edit` allowlist. The parent must audit every child diff against the
ownership boundary before integrating.

## 2. Gate: spawn or stay inline

**Stay inline** when the task touches 1-3 known files, requires tight interactive debugging,
is strictly sequential, shares dense working state, or would only make another agent re-read
the same files to return a summary.

**Spawn a subagent** only for one of these concrete benefits:

- **Context protection:** noisy exploration, documentation lookup, large logs or test output.
- **Independent fan-out:** two or more decoupled searches, reviews, or strictly disjoint work
  packages that can run concurrently.
- **Role separation:** a fresh-context verifier, or a focused worker in its own worktree.
- **Dependency-ordered waves:** tasks whose `depends_on` entries are satisfied and whose
  writes cannot collide.

If none applies, do the work directly in the coordinator session.

## 3. Launch patterns

| Work shape | Pattern | Isolation |
|---|---|---|
| Broad search, docs/log triage, subsystem mapping | Read-only fan-out | Parallel `explorer` children, no writes |
| Review, risk audit, second opinion | Parallel perspective review | One read-only lens per `verifier` child; no edits to production |
| Independent known-file edits | Disjoint-path fan-out, only if the coordinator explicitly narrows paths | Shared tree only when paths and build outputs cannot collide; normally prefer worktrees |
| Parallel implementation in this repository | Worktree-isolated writers | One fresh worktree and branch per worker |
| Tasks with dependencies | Dependency-ordered waves | Parallel only inside a wave; parent gate between waves |
| High-risk or parity-sensitive change | Generator + independent verifier | Writer implements; fresh verifier checks against requirements and reference outputs |

Default to worktree isolation for every writer and verifier in this repository. A shared-tree
writer is an exception that requires explicit disjoint paths in the handoff and no shared
build/cache outputs.

## 4. Handoff requirements

A fresh child sees none of the parent conversation. Every handoff must be self-contained and
use the matching template in `docs/handoff-templates.md`. Include:

1. **Objective and deliverable:** one bounded goal and the exact return structure.
2. **Authoritative context:** exact paths, symbols, contracts, pinned revisions, frozen
   decisions, and constraints. Point to files instead of pasting large blobs.
3. **Ownership boundary:** writable paths, read-only paths, and sibling scope. Required for
   every writer and the verifier.
4. **Permitted checks:** exact build, test, lint, or comparison commands; state explicitly
   what is forbidden.
5. **Stop and escalate condition:** stop when checks pass or immediately when a missing
   interface or out-of-scope edit is required. Never silently expand scope.
6. **Role and model:** use the configured role; do not override models ad hoc.

## 5. Worktree lifecycle

Preconditions: the repository is a git repository with a verified base commit, and the
coordinator has checked `git status --short --branch`. Never create a writer worktree from a
dirty or unverified base.

```bash
# Parent: record base and verify a clean tree
git status --short --branch
BASE=$(git rev-parse HEAD)
git rev-parse --short "$BASE"

# Create a short-lived branch and worktree from the exact base SHA
WT="../foundationflow-worktrees/wave<N>-<task>"
git worktree add -b "change/<slug>" "$WT" "$BASE"
```

Pass the worktree path, branch name, and base SHA in the child prompt. The child reads and
writes only inside that worktree. The OpenCode `worktree.directory` setting points to
`../foundationflow-worktrees`, but the parent must still verify the base revision rather than
relying on a default branch.

After the child returns:

```bash
# Parent: inspect the child's real changes
git -C "$WT" status --short
git -C "$WT" diff --stat "$BASE"
git -C "$WT" diff "$BASE" -- <owned paths>

# Parent: apply the audited patch to the integration tree (no child commit required)
git -C "$WT" diff --binary "$BASE" > "/tmp/opencode/wave<N>-<task>.patch"
git apply --check "/tmp/opencode/wave<N>-<task>.patch"
git apply "/tmp/opencode/wave<N>-<task>.patch"
```

Resolve conflicts deliberately in the integration tree. After the integrated wave gate
passes and the applied diff is verified, remove only the worktree and branch created for this
session:

```bash
git worktree remove "$WT"          # use --force only after confirming the patch is integrated
git branch -d "change/<slug>"
git worktree list
git status --short
```

Never force-remove a worktree with unintegrated changes, and never delete pre-existing user
work.

## 6. Wave protocol

- The plan lives in `specs/waves/current.md`; **only the coordinator edits it**.
- Tasks list `depends_on`, `writable_paths`, `read_only_refs`, `validation`, and `status`.
- Launch all tasks in a wave only when their dependencies are `verified` and their writable
  paths are disjoint.
- Parallel children run in one batch of independent calls. Never poll or sleep; work on
  non-overlapping parent tasks or end the turn and wait for completion notifications.
- **Wave gate (parent-owned):** audit every child diff for scope, verify findings, integrate
  in dependency order, run the full authoritative build/lint/test commands on the integrated
  tree, check for plan gaps, then update statuses and record evidence.
- Do not launch wave `N+1` until the wave `N` gate passes.

## 7. Resuming, failures, and partial runs

- **Resume** an existing child via its returned `sessionID` for a narrow continuation, fix,
  or clarification when its context is still trustworthy.
- **Spawn fresh** after drift, context saturation, a hard error, or when independent review
  must not share the writer's reasoning.
- Inspect `git status` and the worktree diff before deciding whether to resume, replace, or
  finish inline. Never trust a child's description of what it changed without checking.
- If writers keep colliding or the wave gate repeatedly fails, stop the fan-out and serialize
  or collapse to the coordinator.
- If the harness cannot launch subagents or hits concurrency limits, run the same bounded
  checklist sequentially in the parent; do not invent background shell loops.

## 8. Verification and reconciliation

The verifier is the independent judge for parity and acceptance evidence. The coordinator
still verifies the verifier's claims and runs the authoritative integrated gate.

For each verification pass:

1. Audit `git status` and diff scope. Stop on out-of-scope edits, weakened tests, skipped
   checks, or tolerance changes without approval.
2. Compare actual outputs with the pinned upstream reference at the recorded tolerance for the
   correct precision tier (FP32 and BF16 references are separate).
3. Spot-check high-impact or conflicting claims against exact files and lines.
4. Reconcile multiple review lenses into:
   - **Verified consensus:** confirmed in code or by a check.
   - **Unique valid findings:** caught by one lens and confirmed.
   - **Contradictions / false positives:** with the evidence that resolved each.
5. Record commands, results, evidence paths, limitations, and unresolved items in the packet's
   `validation.md` and `evidence/` directory.

Bounded repair: two focused repair passes per failing stage, then escalate.

## 9. NVIDIA Brev GPU protocol (ephemeral)

Brev is used only for a bounded GPU test. The instance is closed as soon as the test finishes.

Before provisioning or connecting to an instance, the coordinator records a one-shot runbook:

- exact commit SHA, build flags, test commands, inputs, and expected artifact paths;
- pass/fail criteria and tolerances for the precision tier under test;
- required GPU/driver/runtime metadata;
- local destination under `evidence/` for logs, parity results, timings, and memory numbers.

During the run:

- Run one GPU job at a time; no background services, long-lived servers, or interactive
  sessions left behind.
- Do not install dependencies, download weights, or alter remote state unless the user has
  explicitly authorized it for that run.
- Capture every artifact needed for the report locally before closing. Do not rely on remote
  files, compiled engines, or checkpoints surviving.

After the run — success or failure:

1. Copy logs, command output, parity metrics, timings, peak GPU memory, and environment
   metadata into the local validation record.
2. Close the Brev instance immediately.
3. Record that the instance was closed, what was verified, and what could not be verified.
4. If a rerun is needed, create a new bounded runbook; do not reuse presumed remote state.

## 10. Failure recovery

| Failure | Parent action | Recovery |
|---|---|---|
| Writer edits outside owned paths | Inspect the exact diff immediately | Revert only the child's out-of-scope changes; re-scope or reassign the task |
| Child hits step limit or API error | Inspect partial diff and status | Resume with the same `sessionID` if close; otherwise spawn a narrower fresh child |
| Two writers produce incompatible interfaces | Halt the next wave; compare diffs against the contract | Reconcile the contract once in the coordinator, re-verify, then continue |
| Shared build/cache contention | Inspect failing locks/artifacts | Move writers into separate worktrees or run checks serially in the parent |
| Vague or unverified report | Do not act on the summary | Request `file:line` evidence or inspect the critical lines directly |
| Unauthorized commit, install, push, or Brev instance left running | Stop the wave; inspect `git log`, `git status`, and external state | Report honestly to the user; confirm authorization before any history rewrite; close instance immediately |
| Tolerance or fixture changes to make a test pass | Reject the change | Require verifier evidence and owner approval; restore the prior check |

## 11. Harness validation

```bash
python3 scripts/check_agent_harness.py
```

The check validates JSON, agent frontmatter, permission rules by simulated operations,
required harness documents, and the live wave plan. It does not call models, use the network,
provision GPU instances, or modify tracked files.
