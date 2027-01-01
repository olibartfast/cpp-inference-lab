# SceneAnything C++ Inference

**Tracking status (2026-12-31): scoped only.** This case study is open and tracked, but no component, checkpoint, C++ inference implementation, runtime selection, correctness result or performance measurement has been selected or validated.

[SceneAnything](https://research.nvidia.com/labs/rtr/project/sceneanything/) is an NVIDIA Real-Time Graphics Research system that turns a recorded or generated video into an editable Blender scene with separate, meaningfully labeled mesh objects, materials, lighting, supported motion and marked inferred regions. It is an agentic pipeline coordinating a scene-owner agent, author and judge agents, pretrained vision models, geometry tools and Blender/Cycles, not a single exportable neural network. The paper and project page promise a future harness/code release; as of 2026-12-31 the official release is not available and only pre-generated `.blend` scene files are linked.

From the lab root, enter this project before running its commands with `cd case-studies/scene-anything`.

## Pinned upstream sources

Pinned on 2026-12-31. These are reference revisions and external claims for this case study, not locally validated artifacts.

| Source | Revision | Role |
| --- | --- | --- |
| [SceneAnything paper](https://arxiv.org/abs/2611.25340) | [arXiv:2611.25340v1](https://arxiv.org/html/2611.25340v1) (submitted 2026-11-19) | Method, system contract, model/tool inventory, evaluation context and planned release. Paper text uses the arXiv perpetual non-exclusive license, not a software license. |
| [NVIDIA project page](https://research.nvidia.com/labs/rtr/project/sceneanything/) | Accessed 2026-12-31 | Overview, applications, linked scenes/results, supplementary material and release status. No harness/code download link was found. |
| [Official project-page repository](https://github.com/bowenxueai/SceneAnything) | [`cec3ad7c8be4ba037503c11166b2ca8e572313f2`](https://github.com/bowenxueai/SceneAnything/tree/cec3ad7c8be4ba037503c11166b2ca8e572313f2) (2026-12-09) | Contains only `.nojekyll`, an `index.html` redirect to the NVIDIA page, `all_results/`, `media/` and `supplementary.pdf`; no harness/tool source and no license metadata. |
| [Supplementary material](https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf) | Linked from the project page, 10,794,549 bytes; accessed 2026-12-31 | Model/tool details, level-of-detail thresholds, judging/acceptance rules, open-weight author context and reproducibility statement. |
| [All reconstructed scenes](https://research.nvidia.com/labs/rtr/project/sceneanything/all_results/) | Accessed 2026-12-31 | 100 scene entries with `.blend` download links and a stage-by-stage record of one Sacred Heart Church run. Representative HTTP HEAD metadata for `prague.blend` (912,205,864 bytes), `lod_0017.blend` (151,049,742 bytes) and `in_sacred_heart_church.blend` (55,256,201 bytes) was recorded without downloading files. |

**License boundary:** no harness/tool code release or software license was observed. The paper is under the arXiv perpetual non-exclusive license, the project-page repository has no license file, and no explicit license terms for the downloadable `.blend` scenes were found on the inspected pages. Pretrained components named by the paper (Lyra 2, ViPE, Depth Anything 3, Mask2Former, SAM 3.1, SAM 2.1, COLMAP/GLOMAP, DINOv3 and the owner/author/judge models) and Blender/Cycles have separate licenses and terms that must be reviewed individually before redistribution or product integration. Third-party "unofficial" implementations are not the upstream release and are excluded from this case study's pins.

Paper/supplement state that the harness, tools, agent instructions, both generator/experience libraries, scenes and evaluation records "will be released"; this is planned, not available evidence.

## Contract snapshot

These facts come from the pinned paper, supplementary material, project page and API/HTTP metadata. They have not been verified by a local harness run, model run, `.blend` inspection or C++ implementation.

- **Input:** one selected continuous shot from an ordinary 8-bit, display-referred sRGB video or photo set (frames extracted with timestamps; shot boundaries detected). The paper reports evaluating handheld, drone, generated and photo-set inputs across 100 scenes. Each run reconstructs one shot; unifying multiple shots is future work.
- **Output:** an editable Blender scene (`.blend`) containing separate named closed mesh objects, materials, fitted light sources, a shared camera table, supported animation/motion, object-label manifests, declared supports and records of measurements, generator provenance and inferred parts. There is no documented tensor graph, standalone inference API or fixed-shape model contract.
- **Geometric initialization:** the upstream harness samples 128 frames and runs the released Lyra 2 reconstruction branch with ViPE camera estimation and a Lyra-tuned Depth Anything 3 model to obtain initial cameras, depth and a Gaussian prior. The owner validates/corrects cameras with OpenCV/numerical diagnostics, optional COLMAP incremental or GLOMAP global structure from motion, and focal-length cross-checks (ViPE, Depth Pro, MoGe-2, UniDepth); it sets gravity and metric scale from two independent physical cues.
- **Segmentation and 3D association:** Mask2Former supplies per-frame semantic labels/regions, SAM 3.1 supplies prompted instance masks and SAM 2.1 propagates masks through time; tools project labeled points with occlusion filtering, intersect rays with measured planes, resample/rectify planes and cluster 3D locations and extents.
- **Agentic construction and revision:** a scene-owner agent (default Claude Opus 5.5) plans components/families and briefs author agents, which write parameterized Blender Python generators; separate judge agents compare candidate and parent renders with the reference frames in both display orders, with identical-image controls and a two-sided sign-test acceptance rule. Lighting, materials, camera response and supported motion are fitted; programmatic support/physical/motion audits gate candidates. Level-of-detail L0/L1/L2 rules select procedural recipes, fitted instances or part-by-part construction. Accepted generators and curated lessons persist in reusable libraries.
- **Upstream runtime stack:** Python harness, Blender/Cycles rendering, pretrained vision models, geometry/numerical tools and external language/vision-language agent calls. Exact harness source, dependency lockfile, software versions, GPU/hardware requirements and API/runtime contract are not published. Upstream evaluation uses commercial agent models by default; open-weight author runs (DeepSeek V4.1 Flash, Nemotron 3.5 Super VL and Kimi on a subset) are reported at lower quality. Upstream output-token cost on 40 scenes is reported as US $18–111 per run (median $47), excluding vision-model, fitting and rendering compute; this is upstream context, not a local measurement.
- **Upstream evaluation context:** the paper reports 100 scenes, improved original-view fidelity (LPIPS and DINOv3 similarity) over direct-agent baselines, and higher novel-view DINOv3 content similarity than the compared video-to-3D methods on a 10-scene jointly aligned subset. These are paper claims, not lab results.

## Unknowns and exclusions

- No official harness/agent-instruction/library/evaluation source revision exists to pin, inspect or port. The project-page repository is an HTML/media mirror only, and no software license or dependency manifest is available.
- No bounded inference slice is selected. It is undecided whether this case study should track the system contract only or isolate one learned component (for example the Lyra 2/Depth Anything 3 geometric prior or a segmentation model), and each candidate has different inputs, outputs, licenses and export constraints.
- No checkpoint/model revision, preprocessing/postprocessing spec, local input fixture, tensor/artifact hash, numerical tolerance or task-quality protocol exists. The linked `.blend` scenes were not downloaded, parsed or hashed; their Blender version/schema and embedded data provenance are unknown.
- Target hardware, runtime, precision, supported resolutions/shot lengths, offline/closed-network operation, latency/memory budget and integration contract are undecided. The default pipeline depends on commercial agent models and external API calls; video/footage handling, privacy and data-transfer terms are unassessed.
- Code, agent-instruction, library, scene and pretrained-component licenses are unresolved; this case study makes no legal determination.
- `CMakeLists.txt` is an empty configure scaffold only. There are no C++ targets, tests, export scripts or runtime assets yet.

The next gate is to wait for or obtain the official harness/code and license terms (or have a maintainer select one bounded component from the released system), then pin its revision, dependency contract and reference artifact, choose a bounded C++ inference slice, predeclare tolerances and prove an export/runtime boundary before implementation. See the [roadmap](specs/roadmap.md) and the [scoping packet](specs/2026-12-31-scoping/requirements.md).

## Upstream references

- [NVIDIA project page](https://research.nvidia.com/labs/rtr/project/sceneanything/) · [arXiv:2611.25340v1](https://arxiv.org/html/2611.25340v1) · [supplementary material](https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf)
- [All reconstructed scenes](https://research.nvidia.com/labs/rtr/project/sceneanything/all_results/) · [Astra 6.3 comparison](https://research.nvidia.com/labs/rtr/project/sceneanything/astra63/)
- [Official project-page repository](https://github.com/bowenxueai/SceneAnything/tree/cec3ad7c8be4ba037503c11166b2ca8e572313f2)
- [Pin, source log and asset metadata](specs/2026-12-31-scoping/sources.md)
