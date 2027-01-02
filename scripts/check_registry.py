#!/usr/bin/env python3
"""Check the JSON-compatible YAML model registry and its local evidence links."""

import argparse
import json
from pathlib import Path
import re
import sys

CATEGORIES = ("contract", "correctness", "performance", "integration")
EMPTY_STATUSES = {"not-recorded", "not-assessed"}
MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def check_case_study_index(root: Path, models: list[object]) -> list[str]:
    index_path = root / "specs" / "README.md"
    try:
        markdown = index_path.read_text(encoding="utf-8")
    except OSError:
        return ["specs/README.md: case-study index does not exist"]

    errors: list[str] = []
    links: set[Path] = set()
    for destination in MARKDOWN_LINK.findall(markdown):
        destination = destination.strip()
        if destination.startswith(("https://", "http://", "mailto:")):
            continue
        local_target = destination.split("#", 1)[0]
        if not local_target:
            continue
        target_path = Path(local_target)
        resolved = (index_path.parent / target_path).resolve()
        if target_path.is_absolute() or not resolved.is_relative_to(root.resolve()):
            errors.append(f"specs/README.md: local link escapes repository: {destination}")
        elif not resolved.exists():
            errors.append(f"specs/README.md: local link target does not exist: {destination}")
        else:
            links.add(resolved)

    for model in models:
        if not isinstance(model, dict) or not isinstance(model.get("path"), str):
            continue
        project_path = (root / model["path"]).resolve()
        if not project_path.is_relative_to(root.resolve()) or not project_path.is_dir():
            continue
        specs_dir = project_path / "specs"
        if specs_dir.is_dir():
            expected = specs_dir.resolve()
        else:
            readme = next((project_path / name for name in ("README.md", "Readme.md") if (project_path / name).is_file()), None)
            if readme is None:
                errors.append(f"{model.get('id', model['path'])}: no specs/ directory or README.md for case-study index")
                continue
            expected = readme.resolve()
        if expected not in links:
            errors.append(f"{model.get('id', model['path'])}: missing entry in specs/README.md")
    return errors


def check_registry(root: Path) -> list[str]:
    errors: list[str] = []
    registry_path = root / "registry.yaml"
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"registry.yaml: cannot parse JSON-compatible YAML: {exc}"]

    if not isinstance(data, dict):
        return ["registry.yaml: top-level value must be an object"]
    if data.get("version") != 1:
        errors.append("registry.yaml: version must be 1")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        return errors + ["registry.yaml: models must be a non-empty list"]

    registered_paths: set[str] = set()
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, model in enumerate(models):
        label = f"models[{index}]"
        if not isinstance(model, dict):
            errors.append(f"{label}: expected an object")
            continue
        model_id, rel_dir = model.get("id"), model.get("path")
        if not isinstance(model_id, str) or not model_id:
            errors.append(f"{label}: id must be a non-empty string")
            model_id = label
        if model_id in seen_ids:
            errors.append(f"{label}: duplicate id {model_id!r}")
        seen_ids.add(model_id)
        if not isinstance(rel_dir, str) or not rel_dir:
            errors.append(f"{model_id}: path must be a non-empty relative path")
            rel_dir = ""
        if rel_dir in seen_paths:
            errors.append(f"{model_id}: duplicate project path {rel_dir!r}")
        seen_paths.add(rel_dir)
        registered_paths.add(rel_dir)
        rel_parts = Path(rel_dir).parts
        if len(rel_parts) != 2 or rel_parts[0] != "case-studies":
            errors.append(f"{model_id}: path must name a direct child of case-studies/: {rel_dir}")
        project_path = (root / rel_dir).resolve()
        if Path(rel_dir).is_absolute() or not project_path.is_relative_to(root.resolve()):
            errors.append(f"{model_id}: project path must stay inside the repository")
        elif not project_path.is_dir():
            errors.append(f"{model_id}: project directory does not exist: {rel_dir}")
        elif project_path.parent != (root / "case-studies").resolve():
            errors.append(f"{model_id}: project path must be a direct child of case-studies/: {rel_dir}")
        elif not (project_path / "CMakeLists.txt").is_file():
            errors.append(f"{model_id}: project has no top-level CMakeLists.txt: {rel_dir}")
        if not isinstance(model.get("task"), str) or not model["task"].strip():
            errors.append(f"{model_id}: task must be a non-empty string")

        for category in CATEGORIES:
            entry = model.get(category)
            if not isinstance(entry, dict):
                errors.append(f"{model_id}: {category} must have status and evidence")
                continue
            status, evidence = entry.get("status"), entry.get("evidence")
            if not isinstance(status, str) or not status.strip():
                errors.append(f"{model_id}: {category}.status must be a non-empty string")
            if not isinstance(evidence, list) or any(not isinstance(item, str) for item in evidence):
                errors.append(f"{model_id}: {category}.evidence must be a list of paths")
                continue
            if not evidence and status not in EMPTY_STATUSES:
                errors.append(f"{model_id}: {category} needs evidence for status {status!r}")
            for item in evidence:
                path = Path(item)
                resolved = (root / path).resolve()
                if path.is_absolute() or not resolved.is_relative_to(root.resolve()):
                    errors.append(f"{model_id}: evidence path escapes repository: {item}")
                elif not resolved.is_file():
                    errors.append(f"{model_id}: evidence file does not exist: {item}")
    case_studies = root / "case-studies"
    if not case_studies.is_dir():
        errors.append("case-studies/: directory does not exist")
    else:
        for candidate in case_studies.iterdir():
            if candidate.is_dir() and (candidate / "CMakeLists.txt").is_file():
                rel_path = candidate.relative_to(root).as_posix()
                if rel_path not in registered_paths:
                    errors.append(f"unregistered case study with CMakeLists.txt: {rel_path}")
    for candidate in root.iterdir():
        if candidate.name != "case-studies" and candidate.is_dir() and (candidate / "CMakeLists.txt").is_file():
            errors.append(f"case study project remains outside case-studies/: {candidate.name}")
    errors.extend(check_case_study_index(root, models))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = check_registry(args.root.resolve())
    if errors:
        print("Registry check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    count = len(json.loads((args.root / "registry.yaml").read_text(encoding="utf-8"))["models"])
    print(f"Registry check passed: {count} models and all local evidence links resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
