# Contributing

## Shared repository workflow

Keep each case study self-contained under `case-studies/<name>/`. Before changing one, read its README and `AGENTS.md` when present. Follow that project's own compiler, runtime, build and test commands. Keep model-specific choices in the case study.

Use the root Git hook configuration for shared hooks. Install with `pre-commit install` from the repository root. The ordinary `pre-commit run` checks staged files and may rewrite formatting. The optional `pre-commit run --all-files` checks the full tree and may rewrite files outside the current change. The hooks are scoped to EdgeCrafter and FoundationPose. Follow the other case studies' own formatting and lint instructions.

The root `specs/` and `workflows/` directories own lab-wide specifications and procedures. Each case study owns its technical contract, plans, tests, and validation evidence in its local `specs/`, `docs/`, `tests/`, or `evidence/` layout. The [case-study specification index](specs/README.md) points to the local source of truth without copying project statuses or evidence. Store durable validation records and generated comparison summaries with the owning case study, then link each registry claim to its supporting file. Keep transient build outputs and user data out of Git.

## Match the documentation to the change

- **Light** covers documentation, formatting, and small fixes within an established contract. Run the relevant existing checks and review the diff. A dated feature packet is unnecessary.
- **Standard** covers behavior changes within an established contract. Update the relevant local specs and add or run focused tests. Keep each project's own build and test workflow authoritative.
- **Full** covers meaningful model or backend contract changes, multi-step experiments, and measurable acceptance targets. Use a dated `requirements.md`, `plan.md`, and `validation.md` packet based on the [existing template](specs/templates/feature-packet/). State the pinned model revision, inputs, acceptance checks, commands, results, and remaining gaps that apply.

Use the smallest level that fits the change. These levels do not require projects to migrate historical specs into one format.

For Git work, start a focused branch from current `main`, keep the change small, run the checks that apply, and review the complete diff before committing. A pull request is useful when the change needs review or CI results.

Run the catalog checks after changing case-study directories or evidence links.

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

Each project command assumes its case-study directory as the working directory. The following commands run the Depth Anything V2 helper-only check.

```bash
cd case-studies/depth-anything-v2
cmake -S . -B build -G Ninja \
  -DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=OFF \
  -DDEPTHANYTHINGV2_BUILD_APPS=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

## Adding a case study

1. Add the self-contained project under `case-studies/<name>/` with a top-level `CMakeLists.txt` and a README that states supported build and runtime paths.
2. Add a registry entry with the project path, task, contract, correctness, performance and integration status. Link each recorded claim to checked-in evidence.
3. Add a root workflow with path filters and a model-local working directory. Keep that project's supported commands authoritative.
4. Update the root catalog, evidence roadmap, and [specification index](specs/README.md). Keep measurements tied to their inputs, revision, runtime and hardware.
5. Run the registry checker and unit tests, then run the case study checks that apply to the change.

Keep checkpoints, generated engines and user datasets out of Git unless the project has a specific reason to track them. For meaningful model or backend contract changes, add a dated requirements, plan and validation packet. Historical results remain scoped to the commits and environments that produced them.
