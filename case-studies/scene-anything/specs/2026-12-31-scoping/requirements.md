# Requirements — SceneAnything case-study scoping

Date: 2026-12-31
Model and upstream revision: `arXiv:2611.25340v1` (submitted 2026-11-19); NVIDIA project page accessed 2026-12-31; official project-page repository `bowenxueai/SceneAnything@cec3ad7c8be4ba037503c11166b2ca8e572313f2`; upstream harness/code revision unavailable as of this date.
Question this change answers: What is SceneAnything, what contract and assets are actually available, what is missing or licensed how, and what must be selected and proven before choosing a C++ inference slice?

## Scope

**In scope:** open and register the case study; pin the paper, project page, official project-page repository, supplementary material and available `.blend` scene metadata; record the agentic system contract, subsystem/model inventory, availability limits, license boundary and explicit unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** obtaining or reimplementing the unreleased harness, downloading or inspecting `.blend` scenes/videos/checkpoints, selecting a learned component or system slice, implementing C++ code, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime, running model/agent/Blender/parity/accuracy/performance checks, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

- **System scope:** SceneAnything is an agentic reconstruction pipeline, not a single neural network. It coordinates a scene-owner agent, author agents, separate judge agents, pretrained vision models, numerical/geometry tools and Blender/Cycles through a software harness.
- **Inputs:** one continuous shot selected from an ordinary 8-bit display-referred sRGB video or photo set; timestamped frames and shot boundaries are extracted. The paper reports evaluating handheld, drone, generated and photo-set inputs across 100 scenes.
- **Outputs:** an editable `.blend` scene with separate named closed mesh objects, materials, fitted lights, shared camera table, supported motion/animation, object-label manifests, declared supports and records of measurements, generators and inferred parts. No tensor graph, fixed-shape model call or standalone inference API is documented.
- **Subsystems:** Lyra 2 reconstruction branch with ViPE and a Lyra-tuned Depth Anything 3 prior on 128 sampled frames; OpenCV/numerical camera diagnostics, optional COLMAP/GLOMAP structure from motion and focal cross-checks (ViPE, Depth Pro, MoGe-2, UniDepth); Mask2Former semantic regions, SAM 3.1 prompted instances and SAM 2.1 mask propagation; projection/plane/clustering tools; owner/author/judge agents; parameterized Blender Python generators, Cycles rendering, lighting/material/motion fitting, L0/L1/L2 level-of-detail policy, physical/motion audits and blind pairwise acceptance; reusable generator/experience libraries.
- **Upstream runtime context:** Python harness, Blender/Cycles, pretrained vision models, geometry/numerical tools and external LLM/VLM agent calls; exact harness source, dependency versions, hardware requirements and API/runtime contract are unpublished. Default owner/judges use Claude Opus 5.5; open-weight author alternatives (DeepSeek V4.1 Flash, Nemotron 3.5 Super VL, Kimi on a subset) are reported at lower quality. Upstream token cost is context only, not a lab measurement.
- **Availability:** the paper/supplement promise future release of the harness, tools, agent instructions, both libraries, scenes and evaluation records. As of 2026-12-31 the official GitHub repository is a project-page redirect with HTML/media only; the project page links 100 pre-generated `.blend` scene files but no harness/code. Representative HTTP HEAD metadata is recorded without downloading the assets.
- **License boundary:** the paper uses the arXiv perpetual non-exclusive license, which is not a software license; the project-page repository has no observed license file; no explicit license terms were found for downloadable `.blend` scenes; pretrained components and Blender/Cycles have separate terms. The selected slice's code/asset/model licenses must be resolved before redistribution or product integration.
- **Unknowns or exclusions:** official harness/code revision and dependency manifest; bounded slice/component selection; model/checkpoint revisions; preprocessing/postprocessing spec; `.blend` schema/version and asset hashes; reference fixture and tolerances; target hardware, runtime, precision, input limits and offline operation; privacy/data-transfer handling for commercial agents; task-quality protocol; integration contract. Unofficial third-party implementations are excluded.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `scene-anything` under `case-studies/scene-anything`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Paper, NVIDIA project page, official project-page repository and supplementary material are pinned, and representative available scene asset HTTP metadata is recorded with a 2026-12-31 access date. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records the agentic system contract, multi-model/tool inventory, `.blend` output, release status, license boundary and explicit unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | One bounded slice/component, license boundary, official revision and independent reference artifact are selected with predeclared tolerances. | Pending; blocked by upstream release and maintainer decision |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence. | Pending; requires Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, memory and any task-quality measurements are recorded separately, with hardware, input shape, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ correctness, upstream numerical parity, scene-quality, accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
