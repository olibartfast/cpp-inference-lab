# Requirements — Perception Models case-study scoping

Date: 2026-12-31
Model and upstream revision: `facebookresearch/perception_models@3e352cca660658d4b5c90f42a7808b11469e4c66`; representative checkpoint revisions `facebook/PE-Core-B16-224@a16450b46fef32363459920c2685a1b4ef13dcd9`, `facebook/PE-Spatial-B16-512@9ea59c16f2d31b1bac766e9b54d94e78bb03ee93`, `facebook/PE-Lang-L14-448@67351d8033e14a704d6c84307896222d336e817f`, `facebook/Perception-LM-3B@31e3665b544e2dbac215e80200923139fb398975`
Question this change answers: What does the Perception Models umbrella contain and license, and what must be selected and proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the case study; pin the umbrella repository and representative PE/PLM checkpoint metadata and licenses; record the umbrella/subfamily contract surface, representative PE-Core contract and unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** selecting a subfamily or final first slice, downloading checkpoints, implementing C++ code, porting preprocessing/tokenization, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime, running parity/accuracy/performance tests, audio-visual/PLM generation, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

- **Umbrella scope:** PE core (CLIP-style image/text and video embedding), PE lang/PE spatial (vision-only encoders), PE audio-visual/A-Frame (audio/video/text embeddings and audio event spans), and PLM 1B/3B/8B (PE encoder + Llama decoder generating text). One contract does not cover all subfamilies.
- **Representative PE core (`PE-Core-B16-224`):** image `[B,3,224,224]` float after bilinear squash resize, RGB and mean/std 0.5 normalization; text token ids with context length 32 and vocabulary 49,408; normalized image/text embeddings of dimension 1024 plus `logit_scale.exp()` from `CLIP.forward`; video encoding averages per-frame image embeddings. Vision tower: 12 layers, width 768, patch 16, attention pool plus class token; text tower: 24 layers, width 1024.
- **Representative vision-only (`PE-Spatial-B16-512`, `PE-Lang-L14-448`):** token feature outputs without class pooling; configs vary resolution, depth, width, output dimensions and context length. Vision supports interpolated absolute position embeddings and 2D RoPE.
- **Runtime and precision:** no C++ runtime or precision selected. Upstream documents Python 3.12/PyTorch 2.5.1/torchvision 0.20.1/xformers/torchcodec CUDA setup, Hugging Face `.pt` checkpoints for PE and sharded safetensors for PLM; no export path is documented in the pinned snapshot.
- **License boundary:** repository metadata/root README describe code as Apache-2.0; `LICENSE.PE` is Apache-2.0 and PE page checkpoints are Apache-2.0 unless noted; `LICENSE.PLM` and PLM checkpoints use the FAIR Noncommercial Research License; `setup.py` declares the package under the FAIR Noncommercial Research License. The selected subfamily's code/checkpoint terms must be resolved explicitly before redistribution or product integration.
- **Unknowns or exclusions:** subfamily/slice selection, graph/export boundary, tokenizer and preprocessing parity, reference fixture, numerical tolerances, task-quality protocol, latency/memory budget, audio/video handling and integration contract. PLM generation and audio-visual paths are deferred.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `perception-models` under `case-studies/perception-models`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Umbrella repository, representative checkpoint metadata and the PE/PLM license boundary are pinned with 2026-12-31 access date. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records subfamily differences, representative PE inputs/outputs, runtime limits and explicit unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | One subfamily, license boundary and bounded checkpoint/slice are selected with a predeclared reference fixture and tolerances. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence. | Pending; requires Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, memory and any task-quality measurements are recorded separately, with hardware, input shape, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
