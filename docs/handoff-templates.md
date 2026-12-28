# Handoff Templates and Wave Plan

Copy the matching template into the `subagent` prompt. Fill every angle bracket. Keep prompts
self-contained but point to files instead of pasting large content. The coordinator remains
the sole editor of `specs/waves/current.md`.

## 1. Read-only exploration (`explorer`)

```markdown
Task: <one clear question or subsystem to investigate>

Context:
- Repository / worktree root: <path>
- Start from these paths or symbols: <paths, symbols, line ranges>
- Decisions / constraints already known: <brief facts so you do not rediscover them>
- Ignore: <generated, vendored, or out-of-scope directories>

Constraints:
- Read-only investigation. Do not edit files, launch agents, or run state-mutating commands.
- Shell is limited to read-only git commands.

Deliverable (concise):
1. Direct answer to the task question.
2. Verified evidence with exact `file:line` references, symbol names, or URLs.
3. Uncertainties, edge cases, and files not inspected.
```

## 2. Independent verification (`verifier`)

```markdown
Task: Verify <task / wave / commit range> against the acceptance criteria and pinned upstream reference.

Working location:
- Worktree path: <path>
- Branch / base SHA: <branch> based on <base-sha>
- Read-only outside your writable paths: `reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**`.

Authoritative context:
- Active requirements / validation contract: <paths>
- Frozen pipeline / tensor contract: <paths>
- Pinned upstream commit and reference oracle: <paths / SHAs>
- Precision tier and tolerances: <FP32 or BF16 and exact criteria>
- Authorized commands: `<exact build/test/parity commands>`

Constraints:
- Derive expected values from the reference implementation and requirements, not from the C++ code under test.
- Do not edit production code, unit tests, specs, plans, or harness files.
- Do not loosen tolerances or weaken fixtures to hide a failure; report the discrepancy and request owner approval.
- Do not run git mutations, package installs, sudo, or Brev commands.

Stop condition:
- Stop after verification evidence is recorded, or immediately if blocked by missing weights, inputs, or an unclear contract.

Deliverable:
1. Verdict: PASS / FAIL / BLOCKED, with a one-line reason.
2. Scope audit result and files inspected.
3. Exact commands run and results.
4. Findings by severity with `file:line`, failure scenario, and smallest suggested fix.
5. Evidence paths and unverified areas.
```

## 3. Worktree-isolated export worker (`export-worker`)

```markdown
Task: <bounded export / graph-wrapper goal and task ID>

Working location:
- Worktree path: <path>
- Branch / base SHA: <branch> based on <base-sha>
- Writable paths (edit ONLY these): `deploy/**`, `tests/export/**`
- Do not read from or write to the main checkout or sibling worktrees.

Authoritative context:
- Upstream commit / checkpoint manifest: <paths>
- Frozen graph boundaries and tensor I/O contract: <paths>
- Precision and shape requirements: <FP32/BF16, dynamic/fixed shapes, padding>
- Existing conventions to match: <reference paths>

Constraints:
- Offline Python export only; no Python runtime dependency in the C++ engine.
- Do not modify contracts, fixtures, tolerance files, specs, plans, or files outside your writable paths.
- Do not run git mutations, package installs, sudo, or Brev commands.

Verification:
- Run `<exact export and parity commands>` inside the worktree.
- Leave changes uncommitted in the worktree; never commit, push, or merge.

Stop condition:
- Stop when the export satisfies the contract and targeted checks pass, or immediately if blocked by a missing interface or an out-of-scope change.

Deliverable:
1. Worktree path, branch, final HEAD SHA, and `git status --short`.
2. Files changed and concise implementation decisions.
3. Exact commands run, pass/fail results, and parity table with tolerances.
4. Integration notes, blockers, and requested out-of-scope changes.
```

## 4. Worktree-isolated native worker (`kernel-worker`)

```markdown
Task: <bounded kernel / backend goal and task ID>

Working location:
- Worktree path: <path>
- Branch / base SHA: <branch> based on <base-sha>
- Writable paths (edit ONLY these): `include/foundationflow/kernels/**`, `include/foundationflow/backends/**`, `src/kernels/**`, `src/backends/**`, `tests/unit/kernels/**`, `tests/unit/backends/**`
- Do not read from or write to the main checkout or sibling worktrees.

Authoritative context:
- Interfaces / contracts to satisfy (read-only): <paths, exact signatures>
- Reference outputs and tolerances: <fixture paths and precision tier>
- Existing conventions to match: <reference paths>
- Decisions already made and edge cases: <brief list>

Constraints:
- Match the frozen interfaces and numerical contract. Do not weaken or skip verified tests.
- Do not modify `CMakeLists.txt`, shared headers, fixtures, parity tests, specs, or files outside your writable paths.
- Do not run git mutations, package installs, sudo, or Brev commands.

Verification:
- Run `<exact targeted build/test/lint commands>` inside the worktree.
- Leave changes uncommitted in the worktree; never commit, push, or merge.

Stop condition:
- Stop when writable files satisfy the requirements and targeted checks pass, or immediately if blocked by a missing interface, manifest change, or required out-of-scope edit.

Deliverable:
1. Worktree path, branch, final HEAD SHA, and `git status --short`.
2. Files changed, implementation decisions, and precision notes.
3. Exact commands run and results.
4. Blockers, requested manifest/interface changes, and integration notes.
```

## 5. Disjoint-path writer (exception, shared tree)

Use only when the coordinator has verified that every active writer owns strictly disjoint
paths and does not share build or cache outputs. Otherwise use a worktree.

```markdown
Task: <bounded goal and task ID>

Authoritative context:
- Interfaces / contracts (read-only): <paths, signatures>
- Conventions to match: <reference paths>

Ownership boundary:
- Writable paths (edit ONLY these): <exact paths>
- Read-only paths (never modify): <tests, specs, manifests, contracts, shared plans>
- Parallel sibling scope (do not touch): <files owned by other active children>

Permitted checks:
- Run `<exact targeted checks>`.
- Do NOT run `git add`, `git commit`, `git push`, `git checkout`, or edit shared plan files; the parent owns git and plan updates.

Stop condition:
- Stop when writable files meet requirements and targeted checks pass, or immediately if blocked by a missing interface or out-of-scope edit.

Deliverable:
1. Files created or modified.
2. Summary and edge cases handled.
3. Exact check commands and results.
4. Blockers, assumptions, and follow-up items.
```

## 6. Live wave plan format

`specs/waves/current.md` uses this structure (coordinator-owned):

```markdown
### T<N>: <short title>
- **depends_on:** [T1, T2] or []
- **owner:** coordinator | export-worker | kernel-worker | verifier
- **isolation:** inline | worktree | read-only
- **writable_paths:** `path/**`, ...
- **read_only_refs:** `path`, ...
- **validation:** `<exact command(s) or "recorded in Wave N contract">`
- **status:** pending | running | verified | blocked
```

The coordinator updates statuses only after verifying the child diff and running the wave
gate. Record evidence under `evidence/` or the active packet's `validation.md`.
