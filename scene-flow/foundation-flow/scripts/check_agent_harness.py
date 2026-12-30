#!/usr/bin/env python3
"""Validate the OpenCode agent harness without model calls or network access.

Checks:
- .opencode/opencode.json structure, V2-only fields, agent allowlists, and permission rules;
- Markdown agent frontmatter and role prompts;
- required harness documents and cross-references;
- simulated effective permissions (OpenCode semantics: ordered rules, last match wins);
- the parent-owned wave plan dependency structure.

Uses only the Python standard library. Exit code 0 means all checks passed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / ".opencode" / "opencode.json"
AGENTS_DIR = ROOT / ".opencode" / "agents"

EXPECTED_AGENTS = {
    "coordinator": {"mode": "primary", "subagent": False},
    "explorer": {"mode": "subagent", "subagent": True},
    "export-worker": {"mode": "subagent", "subagent": True},
    "kernel-worker": {"mode": "subagent", "subagent": True},
    "verifier": {"mode": "subagent", "subagent": True},
}
ALLOWED_SUBAGENTS = {"explorer", "export-worker", "kernel-worker", "verifier"}
DEPRECATED_KEYS = {"permission", "tools", "disable", "maxSteps", "temperature", "top_p", "prompt", "bash", "task"}
REQUIRED_FILES = [
    "AGENTS.md",
    "docs/agent-harness.md",
    "docs/handoff-templates.md",
    "docs/methodology.md",
    "specs/waves/current.md",
    "docs/harness-spec/requirements.md",
    "docs/harness-spec/plan.md",
    "docs/harness-spec/validation.md",
    ".opencode/opencode.json",
    "scripts/check_agent_harness.py",
    ".gitignore",
]
WAVE_FIELDS = {
    "depends_on",
    "owner",
    "isolation",
    "writable_paths",
    "read_only_refs",
    "validation",
    "status",
}
WAVE_STATUSES = {"pending", "running", "verified", "blocked"}
WAVE_ISOLATION = {"inline", "worktree", "read-only"}
GIT_MUTATIONS = [
    "git add .",
    "git commit -m test",
    "git push origin main",
    "git checkout -- file",
    "git reset --hard HEAD",
]
BLOCKED_SHELL = [
    "pip install onnx",
    "pip3 install onnx",
    "python3 -m pip install onnx",
    "sudo apt-get update",
    "apt-get update",
    "brev start gpu",
    "brev ls",
]


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check(self, condition: bool, name: str, detail: str = "") -> bool:
        if condition:
            self.passed += 1
        else:
            self.failures.append(f"{name}: {detail}" if detail else name)
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))
        return condition

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"[WARN] {message}")

    def summary(self) -> int:
        print(
            f"\nSummary: {self.passed} passed, {len(self.failures)} failed, "
            f"{len(self.warnings)} warning(s)"
        )
        if self.failures:
            print("Failures:")
            for failure in self.failures:
                print(f"  - {failure}")
            return 1
        print("Harness validation PASSED.")
        return 0


def wildcard_match(pattern: str, value: str) -> bool:
    """OpenCode-style whole-value wildcard: * matches any chars, ? matches one."""
    regex = "".join(
        ".*" if ch == "*" else "." if ch == "?" else re.escape(ch) for ch in pattern
    )
    return re.fullmatch(regex, value, flags=re.DOTALL) is not None


def effective_effect(
    global_rules: list[dict], agent_rules: list[dict], action: str, resource: str
) -> str:
    """Simulate OpenCode V2: base allow, then global rules, then agent rules; last match wins."""
    rules = [{"action": "*", "resource": "*", "effect": "allow"}] + global_rules + agent_rules
    effect = "allow"
    for rule in rules:
        if wildcard_match(rule["action"], action) and wildcard_match(rule["resource"], resource):
            effect = rule["effect"]
    return effect


def parse_frontmatter(path: Path) -> tuple[dict[str, str] | None, str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return None, text
    header = text[4:end]
    body = text[end + 5 :]
    fields: dict[str, str] = {}
    for line in header.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            return None, body
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip("'\"")
    return fields, body


def validate_rule_list(checker: Checker, rules: object, context: str) -> None:
    if not checker.check(isinstance(rules, list), f"{context}: rules are a list"):
        return
    for index, rule in enumerate(rules):  # type: ignore[arg-type]
        ok = (
            isinstance(rule, dict)
            and set(rule) == {"action", "resource", "effect"}
            and isinstance(rule.get("action"), str)
            and isinstance(rule.get("resource"), str)
            and rule.get("effect") in {"allow", "ask", "deny"}
        )
        checker.check(ok, f"{context}: rule[{index}] valid", repr(rule))


def validate_config(checker: Checker) -> dict:
    if not checker.check(CONFIG_PATH.is_file(), "config exists", str(CONFIG_PATH)):
        return {}
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        checker.check(False, "config: valid JSON", str(error))
        return {}
    checker.check(True, "config: valid JSON")
    checker.check(
        config.get("$schema") == "https://opencode.ai/config.json",
        "config: V2 schema URL",
        str(config.get("$schema")),
    )
    checker.check(
        config.get("default_agent") == "coordinator",
        "config: default_agent is coordinator",
        str(config.get("default_agent")),
    )
    instructions = config.get("instructions", [])
    checker.check(
        isinstance(instructions, list)
        and "docs/agent-harness.md" in instructions
        and all((ROOT / item).is_file() for item in instructions if isinstance(item, str)),
        "config: instruction files exist",
        str(instructions),
    )
    experimental = config.get("experimental", {})
    checker.check(
        isinstance(experimental, dict) and experimental.get("subagent_depth") == 1,
        "config: experimental.subagent_depth == 1",
        str(experimental),
    )
    checker.check(
        config.get("worktree", {}).get("directory") == "../foundationflow-worktrees",
        "config: worktree directory set",
        str(config.get("worktree")),
    )
    for key in DEPRECATED_KEYS | {"subagent_depth"}:
        checker.check(key not in config, f"config: no legacy/ambiguous top-level key {key}")

    global_rules = config.get("permissions", [])
    validate_rule_list(checker, global_rules, "config.permissions")

    agents_config = config.get("agents", {})
    checker.check(
        isinstance(agents_config, dict) and set(agents_config) == set(EXPECTED_AGENTS),
        "config: agents match expected roles",
        f"found {sorted(agents_config) if isinstance(agents_config, dict) else type(agents_config).__name__}",
    )
    for agent_id, entry in agents_config.items() if isinstance(agents_config, dict) else []:
        if not checker.check(isinstance(entry, dict), f"config.agents.{agent_id}: object"):
            continue
        for legacy in DEPRECATED_KEYS:
            checker.check(
                legacy not in entry,
                f"config.agents.{agent_id}: no legacy field {legacy}",
            )
        checker.check(
            set(entry) == {"permissions"},
            f"config.agents.{agent_id}: permissions defined centrally",
            f"keys={sorted(entry)}",
        )
        validate_rule_list(checker, entry.get("permissions", []), f"config.agents.{agent_id}.permissions")
    return config


def validate_agent_files(checker: Checker) -> None:
    for agent_id, spec in EXPECTED_AGENTS.items():
        path = AGENTS_DIR / f"{agent_id}.md"
        if not checker.check(path.is_file(), f"agent file: {agent_id}.md"):
            continue
        fields, body = parse_frontmatter(path)
        if not checker.check(fields is not None, f"{agent_id}.md: frontmatter present"):
            continue
        checker.check(
            set(fields) <= {"description", "mode", "steps"},
            f"{agent_id}.md: only V2 frontmatter fields",
            f"found {sorted(fields or {})}",
        )
        checker.check(bool(fields.get("description")), f"{agent_id}.md: description non-empty")
        checker.check(
            fields.get("mode") == spec["mode"],
            f"{agent_id}.md: mode is {spec['mode']}",
            str(fields.get("mode")),
        )
        if spec["subagent"]:
            steps = fields.get("steps", "")
            checker.check(
                steps.isdigit() and 1 <= int(steps) <= 40,
                f"{agent_id}.md: bounded steps",
                steps,
            )
            checker.check(
                "read-only" in body.lower() or "worktree" in body.lower(),
                f"{agent_id}.md: isolation stated",
            )
        checker.check(len(body.strip()) >= 400, f"{agent_id}.md: system prompt substantive")
    extra = {p.stem for p in AGENTS_DIR.glob("*.md")} - set(EXPECTED_AGENTS)
    checker.check(not extra, "agents directory: no unconfigured agent files", str(sorted(extra)))


def validate_docs(checker: Checker) -> None:
    for relative in REQUIRED_FILES:
        checker.check((ROOT / relative).is_file(), f"required file: {relative}")
    if any(not (ROOT / rel).is_file() for rel in REQUIRED_FILES):
        return
    agents_text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    harness_text = (ROOT / "docs/agent-harness.md").read_text(encoding="utf-8")
    templates_text = (ROOT / "docs/handoff-templates.md").read_text(encoding="utf-8")
    for agent_id in EXPECTED_AGENTS:
        checker.check(agent_id in agents_text, f"AGENTS.md mentions {agent_id}")
        checker.check(agent_id in harness_text, f"agent-harness.md mentions {agent_id}")
    for term in ["worktree", "Brev", "closed", "verifier", "spawn", "wave gate"]:
        checker.check(term.lower() in harness_text.lower(), f"agent-harness.md covers {term!r}")
    for term in ["Worktree path", "Writable", "Deliverable", "Stop condition"]:
        checker.check(term.lower() in templates_text.lower(), f"handoff templates cover {term!r}")
    for term in ["Brev", "closed as soon as", "evidence"]:
        checker.check(term.lower() in agents_text.lower(), f"AGENTS.md covers {term!r}")
    checker.check(
        "Demonstration-Driven" in (ROOT / "docs/methodology.md").read_text(encoding="utf-8"),
        "methodology records Demonstration-Driven primary practice",
    )


def validate_permissions(checker: Checker, config: dict) -> None:
    global_rules = config.get("permissions", [])
    agents = config.get("agents", {})

    def rules(agent_id: str) -> list[dict]:
        return agents.get(agent_id, {}).get("permissions", [])

    def expect(agent_id: str, action: str, resource: str, effect: str) -> None:
        actual = effective_effect(global_rules, rules(agent_id), action, resource)
        checker.check(
            actual == effect,
            f"permission: {agent_id} {action} {resource!r} -> {effect}",
            f"got {actual}",
        )

    # Coordinator: parent-session capabilities, bounded subagent allowlist, git safety.
    for allowed in sorted(ALLOWED_SUBAGENTS):
        expect("coordinator", "subagent", allowed, "allow")
    for denied in ["general", "explore", "build", "coordinator", "any-other-agent"]:
        expect("coordinator", "subagent", denied, "deny")
    for path in ["src/core/main.cpp", "docs/agent-harness.md", "deploy/export_onnx.py", "specs/waves/current.md"]:
        expect("coordinator", "edit", path, "allow")
    expect("coordinator", "shell", "git status --short", "allow")
    expect("coordinator", "shell", "git commit -m test", "ask")
    expect("coordinator", "shell", "git push origin main", "allow")
    expect("coordinator", "shell", "git reset --hard HEAD", "deny")
    expect("coordinator", "shell", "rm -rf build", "deny")
    expect("coordinator", "shell", "sudo apt-get update", "ask")
    expect("coordinator", "shell", "brev start gpu", "ask")

    # Explorer: strictly read-only.
    for path in ["docs/agent-harness.md", "src/core/main.cpp", "specs/waves/current.md"]:
        expect("explorer", "edit", path, "deny")
    for target in ["explorer", "export-worker", "verifier", "general"]:
        expect("explorer", "subagent", target, "deny")
    for command in ["git status --short", "git diff --stat", "git log --oneline -5", "git show HEAD"]:
        expect("explorer", "shell", command, "allow")
    for command in GIT_MUTATIONS + BLOCKED_SHELL + ["rg TODO", "python3 script.py", "cmake --build build"]:
        expect("explorer", "shell", command, "deny")

    ownership = {
        "export-worker": {
            "allow": [
                "deploy/export_onnx.py",
                "deploy/wrappers/dino.py",
                "tests/export/test_export_parity.py",
            ],
            "deny": [
                "deploy_extra/foo.py",
                "src/core/main.cpp",
                "tests/export_extra/test.py",
                "tests/parity/test_demo.py",
                "tests/fixtures/demo/manifest.json",
                "reference/dump.py",
                "evidence/run.md",
                "CMakeLists.txt",
                "specs/waves/current.md",
                "docs/agent-harness.md",
                ".opencode/opencode.json",
            ],
            "shell_allow": ["python3 deploy/export_onnx.py", "python3 -m pytest tests/export"],
        },
        "kernel-worker": {
            "allow": [
                "include/foundationflow/kernels/correlation.hpp",
                "include/foundationflow/backends/backend.hpp",
                "src/kernels/correlation.cu",
                "src/backends/onnx_backend.cpp",
                "tests/unit/kernels/test_correlation.cpp",
                "tests/unit/backends/test_backend.cpp",
            ],
            "deny": [
                "include/foundationflow/kernels_extra/x.hpp",
                "include/foundationflow/api.hpp",
                "src/backends_extra/foo.cpp",
                "src/core/main.cpp",
                "tests/unit/test_core.cpp",
                "tests/unit/backends_extra/test.cpp",
                "tests/parity/test_demo.py",
                "tests/fixtures/x.json",
                "reference/dump.py",
                "CMakeLists.txt",
                "deploy/export_onnx.py",
                "specs/waves/current.md",
            ],
            "shell_allow": ["cmake --build build", "ctest --test-dir build --output-on-failure"],
        },
        "verifier": {
            "allow": [
                "reference/dump_reference.py",
                "reference/manifest.json",
                "tests/parity/test_demo_pair.cpp",
                "tests/fixtures/demo/manifest.json",
                "tests/fixtures/demo/flow.bin",
                "evidence/2026-12-28/report.md",
            ],
            "deny": [
                "src/core/main.cpp",
                "src/kernels/correlation.cu",
                "include/foundationflow/backends/backend.hpp",
                "tests/unit/kernels/test_correlation.cpp",
                "tests/unit/test_core.cpp",
                "tests/export/test_export_parity.py",
                "deploy/export_onnx.py",
                "specs/waves/current.md",
                "docs/agent-harness.md",
                "AGENTS.md",
                "CMakeLists.txt",
            ],
            "shell_allow": [
                "cmake --build build",
                "ctest --test-dir build --output-on-failure",
                "python3 tests/parity/check.py",
            ],
        },
    }

    for agent_id, cases in ownership.items():
        for path in cases["allow"]:
            expect(agent_id, "edit", path, "allow")
        for path in cases["deny"]:
            expect(agent_id, "edit", path, "deny")
        for target in ["explorer", "export-worker", "kernel-worker", "verifier", "general"]:
            expect(agent_id, "subagent", target, "deny")
        for command in cases["shell_allow"]:
            expect(agent_id, "shell", command, "allow")
        for command in ["git status --short", "git diff --stat"]:
            expect(agent_id, "shell", command, "allow")
        for command in GIT_MUTATIONS + BLOCKED_SHELL:
            expect(agent_id, "shell", command, "deny")


def validate_wave_plan(checker: Checker) -> None:
    path = ROOT / "specs" / "waves" / "current.md"
    if not checker.check(path.is_file(), "wave plan exists"):
        return
    text = path.read_text(encoding="utf-8")
    matches = list(re.finditer(r"^### (T\d+): .+$", text, flags=re.MULTILINE))
    checker.check(bool(matches), "wave plan: at least one task")
    tasks: dict[str, dict[str, str]] = {}
    for index, match in enumerate(matches):
        task_id = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section = text[start:end].split("\n## ", 1)[0]
        checker.check(task_id not in tasks, f"wave plan: unique task id {task_id}")
        fields: dict[str, str] = {}
        for line in section.splitlines():
            field_match = re.match(r"^- \*\*([a-z_]+):\*\*\s*(.+)$", line.strip())
            if field_match:
                fields[field_match.group(1)] = field_match.group(2).strip()
        missing = WAVE_FIELDS - set(fields)
        checker.check(not missing, f"wave plan: {task_id} has required fields", f"missing {sorted(missing)}")
        checker.check(
            fields.get("status") in WAVE_STATUSES,
            f"wave plan: {task_id} valid status",
            str(fields.get("status")),
        )
        checker.check(
            fields.get("isolation") in WAVE_ISOLATION,
            f"wave plan: {task_id} valid isolation",
            str(fields.get("isolation")),
        )
        checker.check(
            fields.get("owner") in EXPECTED_AGENTS,
            f"wave plan: {task_id} known owner",
            str(fields.get("owner")),
        )
        if fields.get("owner") in {"export-worker", "kernel-worker", "verifier"}:
            checker.check(
                fields.get("isolation") == "worktree",
                f"wave plan: {task_id} writer/verifier uses worktree",
                str(fields.get("isolation")),
            )
        deps = re.findall(r"T\d+", fields.get("depends_on", ""))
        if fields.get("depends_on") not in {"[]", ""} and not deps:
            checker.check(False, f"wave plan: {task_id} valid depends_on syntax", fields.get("depends_on", ""))
        fields["_deps"] = ",".join(deps)
        tasks[task_id] = fields

    for task_id, fields in tasks.items():
        for dep in filter(None, fields["_deps"].split(",")):
            checker.check(dep in tasks, f"wave plan: {task_id} dependency {dep} exists")
            checker.check(dep != task_id, f"wave plan: {task_id} does not depend on itself")

    visiting: set[str] = set()
    visited: set[str] = set()

    def has_cycle(task_id: str) -> bool:
        if task_id in visited:
            return False
        if task_id in visiting:
            return True
        visiting.add(task_id)
        for dep in filter(None, tasks.get(task_id, {}).get("_deps", "").split(",")):
            if dep in tasks and has_cycle(dep):
                return True
        visiting.remove(task_id)
        visited.add(task_id)
        return False

    checker.check(not any(has_cycle(t) for t in tasks), "wave plan: dependency graph acyclic")
    for owner_needed in ["coordinator", "export-worker", "kernel-worker", "verifier"]:
        checker.check(
            any(fields.get("owner") == owner_needed for fields in tasks.values()),
            f"wave plan: includes a task for {owner_needed}",
        )


def check_git_state(checker: Checker) -> None:
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        checker.warn("not a git work tree; worktree isolation requires `git init` and an initial commit")
        return
    has_head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    ).returncode == 0
    if not has_head:
        checker.warn("git repository has no initial commit yet; create one before launching worktree writers")
    else:
        checker.check(True, "git: repository has a verified HEAD for worktree bases")


def main() -> int:
    checker = Checker()
    print(f"Validating agent harness in {ROOT}")
    config = validate_config(checker)
    validate_agent_files(checker)
    validate_docs(checker)
    if config:
        validate_permissions(checker, config)
    validate_wave_plan(checker)
    check_git_state(checker)
    return checker.summary()


if __name__ == "__main__":
    sys.exit(main())
