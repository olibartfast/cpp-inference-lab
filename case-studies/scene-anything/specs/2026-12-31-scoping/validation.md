# Validation — SceneAnything case-study scoping

Date and commit: 2026-12-31, working tree based on lab commit `b018701`; this packet is the change under review.
Hardware, OS, compiler and runtime: local Linux workspace; upstream facts came from read-only paper/HTML/PDF/GitHub API/HTTP HEAD inspection. No model, agent, Blender, checkpoint, video or `.blend` scene was executed or loaded.
Model/export/checkpoint revision and input hashes: [pinned sources](sources.md) include `arXiv:2611.25340v1`, the NVIDIA project page, `bowenxueai/SceneAnything@cec3ad7c8be4ba037503c11166b2ca8e572313f2`, supplementary HTTP metadata and representative `.blend` HTTP HEAD metadata; no local input, weight or scene hashes exist because no artifact was downloaded.

| Requirement | Command | Result and measured values | Evidence or limitation |
| --- | --- | --- | --- |
| R1 | `python3 scripts/check_registry.py`; `python3 -m unittest discover -s tests -v` | PASS — registry resolves 9 models and all local evidence links; 8 registry unit tests pass. | Run after the tracking entry and validation file were added; see root checks. |
| R2 | Read-only arXiv/project-page/GitHub API/HTTP HEAD inspection, pinned URLs in [sources](sources.md) | PASS (documentation only) — paper/project-page repo/supplementary revisions and three representative `.blend` HTTP sizes/dates recorded; no scene or model weights downloaded. | No asset content or license was verified; no local hashes exist. |
| R3 | Manual contract review against the pinned paper sections 3–5, supplementary S1–S13, project page and repository contents; scaffold `cmake -S . -B /tmp/scene-anything-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release` and `cmake --build /tmp/scene-anything-scaffold` | PASS (documentation only) — agentic contract, subsystem/model inventory, `.blend` output, planned release, license boundary and unknowns documented; empty CMake scaffold configures and builds (Ninja reports "no work to do"). | No C++ targets, agent runs or runtime checks exist; no numerical or task claims. |
| R4 | New Phase 1 packet required | PENDING — upstream official harness/code unreleased; bounded component/system slice, license decision, checkpoint/asset revision and reference fixture not selected. | Blocked on upstream release and maintainer scope/license decision. |
| R5 | Phase 2 export/runtime spike | PENDING — no harness boundary or runtime selected. | Not run. |
| R6 | C++ parity checks | PENDING — no implementation exists. | Not run; no correctness claim. |
| R7 | Runtime/memory/quality measurements | PENDING — no runtime exists. | Not run; no performance or scene-quality claim. |

## Skipped or blocked checks

All `.blend` downloads/parsing, video/photo preprocessing, checkpoint/model downloads, Lyra 2/ViPE/Depth Anything 3/Mask2Former/SAM inference, LLM/VLM agent runs, Blender/Cycles rendering, graph export, C++ target build/tests, parity, task-quality, latency and memory checks were skipped. This packet is tracking-only and must not be cited as model correctness, numerical parity, scene accuracy, performance or integration evidence.
