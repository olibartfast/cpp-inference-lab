# Requirements — Molmo3 case-study scoping

Date: 2026-12-31
Model and upstream revision: `allenai/molmo3@3a90ba761db0d21014d8a9c59206336cd5d3eedb`, `allenai/molmo3-vllm@c66d923d910b95999d6f218a25bd21e95a9c636a`, `allenai/Molmo3-4B@5df8da1a719944671ebdae201991efdde512662c`, `allenai/Molmo3-8B@41612eb8cacef77d4e635c7c4b934c659fd9e41b`
Question this change answers: What is pinned about Molmo3's upstream inference contract, and what must be proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the case study; pin upstream repositories, model cards and licenses; record the observable input/output surface and known limitations; identify unknowns and the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** downloading checkpoints, implementing C++ code, porting preprocessing/tokenization, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime, running parity/accuracy/performance tests, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

- **Inputs:** chat text, images or multi-image sets, one video per prompt, optional input points and optional depth maps. Upstream defaults include image tiling to 8 crops (up to 24 in evaluation examples) and video sampling at up to 2 fps / 128 frames. The Hugging Face processor defines preprocessing; `molmo3-vllm`'s optional `uint8_resize` can change pixels by one level relative to training resize.
- **Outputs:** generated text tokens plus head-derived grounding elements: points, points with depth or surface normals, video points/tracks, masks, 3D boxes and camera field of view. `molmo3-vllm` exposes raw grounding tokens or JSON documents with text, decoded `multi_modal` elements and replayable `tokens`.
- **Runtime and precision:** no C++ runtime or precision selected. Upstream references are Transformers 5.26+ (Hugging Face), native PyTorch in `molmo3` (Transformers `<5.6`), and `molmo3-vllm` on vLLM/vllm-omni 0.26.0 with version-specific internal patches.
- **Hardware and assets:** target hardware and memory budget undecided. Model cards describe Qwen3 text backbones and a SigLIP 2 so400m vision encoder; fp32 native checkpoints are reported as 20 GB (4B) and 35 GB (8B). No weights or datasets are tracked or downloaded.
- **Unknowns or exclusions:** no graph/export boundary, first task slice, reference fixture, tokenizer/preprocessing parity contract, tolerances, grounding-quality metric, latency budget or integration contract. Video/multi-image/8B/full-chat/quantization are deferred unless a later packet selects them.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `molmo3` under `case-studies/molmo3`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Upstream repositories, model-card revisions, licenses and the 2026-12-31 access date are pinned; source facts are linked. | [sources](sources.md) |
| R3 | Contract snapshot records observable inputs, outputs, upstream runtime limits and explicit unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | One checkpoint and one bounded inference slice are selected with predeclared scope, reference oracle and tolerances. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence. | Pending; requires Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, memory and any task-quality measurements are recorded separately, with hardware, input shape, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
