# Working in C++ Inference Lab

The root README explains the lab lifecycle. `registry.yaml` indexes checked-in project evidence. Keep it honest and point each claim to the file that supports it.

## Before editing a model

1. Read that model's `README.md` and its `AGENTS.md`, if present. Follow its supported compiler, runtime, build and test commands.
2. Check the upstream model revision, exported graph, tensor inputs and outputs, preprocessing, postprocessing, precision and hardware assumptions that the change depends on. Put relevant facts and unknowns in a dated specification when the change affects its contract.
3. Keep model-specific choices local. The lab does not require one runtime, directory layout or test framework across all projects.

## Validation and evidence

- Use existing tests for changes inside an established contract. Add a dated requirements, plan and validation packet when work introduces or changes a meaningful model/backend contract, a multi-step experiment or a measurable acceptance target. Tiny fixes do not need a new packet.
- Numerical parity records identify the upstream revision, input/checkpoint where available, precision and tolerances, compared tensors or outputs, command and result. Keep correctness, task accuracy, latency and resource claims distinct.
- State target hardware, runtime/backend, input shape, warm-up/repeat method and statistic for performance measurements. Identify single-run smoke timings as smoke results.
- Mark unrun checks and unavailable assets as pending or blocked. A result recorded in an older validation document is historical evidence. Do not imply it validates the current commit unless rerun there.
- Do not change reference fixtures or tolerances to turn a failure green. Explain the mismatch and establish a justified tolerance against an independent reference.
- Keep downloaded checkpoints, generated engines and user datasets out of Git unless the project has an explicit reason to track them.

## Shared files

- Keep all model projects as direct children of `case-studies/`. Root catalog, CI and registry paths point into those project directories. The registry check rejects unregistered case studies and model projects left at the repository root.
- `registry.yaml` points to evidence paths relative to the repository root. Update it when project evidence or status materially changes.
- `workflows/` contains concise procedures. Add only steps that catch a concrete failure or make an experiment reproducible.
- Root CI runs the registry check and dispatches model checks from their own `case-studies/<name>/` working directories. A model's own instructions remain authoritative for its build.

No new tool, agent role or common build system is required for work in this repository.
