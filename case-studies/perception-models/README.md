# Perception Models C++ Inference

**Tracking status (2026-12-31): scoped only.** This case study is open and tracked, but no subfamily, checkpoint, C++ inference implementation, runtime selection, correctness result or performance measurement has been selected or validated.

[Perception Models](https://github.com/facebookresearch/perception_models) is Meta FAIR's umbrella repository for the **Perception Encoder (PE)** family (PE core, PE lang, PE spatial, PE audio-visual/A-Frame) and **Perception Language Model (PLM)**. Because these subfamilies have different architectures, inputs, outputs and licenses, this case study first records the umbrella snapshot and treats subfamily selection as a gate rather than assuming one contract.

From the lab root, enter this project before running its commands with `cd case-studies/perception-models`.

## Pinned upstream sources

Pinned on 2026-12-31. These are reference revisions for this case study, not locally validated artifacts.

| Source | Revision | Role |
| --- | --- | --- |
| [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models) | [`3e352cca660658d4b5c90f42a7808b11469e4c66`](https://github.com/facebookresearch/perception_models/tree/3e352cca660658d4b5c90f42a7808b11469e4c66) (2025-12-18) | Umbrella repository: PE vision/text/audio-visual encoders, PLM code, evaluation apps and model licenses. |
| [PE-Core-B16-224](https://huggingface.co/facebook/PE-Core-B16-224) | [`a16450b46fef32363459920c2685a1b4ef13dcd9`](https://huggingface.co/facebook/PE-Core-B16-224/tree/a16450b46fef32363459920c2685a1b4ef13dcd9) | Representative PE core image/text CLIP checkpoint; 1,790,786,632-byte `.pt`, Apache-2.0. |
| [PE-Spatial-B16-512](https://huggingface.co/facebook/PE-Spatial-B16-512) | [`9ea59c16f2d31b1bac766e9b54d94e78bb03ee93`](https://huggingface.co/facebook/PE-Spatial-B16-512/tree/9ea59c16f2d31b1bac766e9b54d94e78bb03ee93) | Representative PE spatial vision-only checkpoint; 345,783,707-byte `.pt`, Apache-2.0. |
| [PE-Lang-L14-448](https://huggingface.co/facebook/PE-Lang-L14-448) | [`67351d8033e14a704d6c84307896222d336e817f`](https://huggingface.co/facebook/PE-Lang-L14-448/tree/67351d8033e14a704d6c84307896222d336e817f) | Representative PE language-aligned vision encoder; 582,874,414-byte `.pt`, Apache-2.0. |
| [Perception-LM-3B](https://huggingface.co/facebook/Perception-LM-3B) | [`31e3665b544e2dbac215e80200923139fb398975`](https://huggingface.co/facebook/Perception-LM-3B/tree/31e3665b544e2dbac215e80200923139fb398975) | Representative PLM checkpoint; sharded safetensors, FAIR Noncommercial Research License. |

**License boundary:** repository metadata and the root README describe the code as Apache-2.0; [LICENSE.PE](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/LICENSE.PE) is Apache-2.0 and the PE page says PE checkpoints are Apache-2.0 unless otherwise specified. However [LICENSE.PLM](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/LICENSE.PLM) is the FAIR Noncommercial Research License, PLM checkpoints carry that restriction, and `setup.py` declares the package under the FAIR Noncommercial Research License. Confirm the applicable code, checkpoint and model-card terms for the selected subfamily before redistribution or any product integration; PE vs PLM licensing must not be conflated.

## Contract snapshot

These facts come from the pinned repository, model cards and checkpoint metadata. They have not been verified by a local checkpoint run or C++ implementation.

- **Subfamilies:** PE core is a CLIP-style dual vision/text tower for image and video classification/retrieval; PE lang and PE spatial expose vision-only encoders for multimodal LLM alignment or dense spatial features; PE audio-visual and A-Frame embed audio, video and text or localize audio events; PLM 1B/3B/8B pairs a PE encoder with a Llama decoder for image/video question answering and generation.
- **Representative PE core contract (`PE-Core-B16-224`):** vision tower has 12 layers, width 768, patch 16, 12 heads, 224×224 input, a class token and an 8-head attention pool, CLIP dimension 1024; text tower has 24 layers, width 1024, 16 heads, context length 32 tokens, vocabulary 49,408 and CLIP dimension 1024 (`core/vision_encoder/config.py`). Image preprocessing in `transforms.py` squashes to 224×224 with bilinear resize, converts RGB, scales to `[0, 1]` and normalizes with mean/std 0.5. `CLIP.forward` returns normalized image features, normalized text features and `logit_scale.exp()`; `encode_video` averages frame embeddings over the frame axis. The model outputs embeddings and a scale, not class logits directly.
- **Representative vision-only checkpoints:** `PE-Spatial-B16-512` uses the B/16 vision width/layers at 512×512 with no pooling/projection for dense tokens; `PE-Lang-L14-448` uses the L/14 width/layers at 448×448 with no pooling for LLM alignment. Vision configs support absolute position embeddings with bilinear interpolation for non-native grids, 2D RoPE, optional class token, and `forward_features(..., layer_idx=..., strip_cls_token=...)` token access.
- **PE core configs:** T/16-384, S/16-384, B/16-224, L/14-336 and G/14-448; parameter counts range from about 0.01B+0.04B to 1.88B+0.47B vision/text per the PE README. Output dimensions and text context lengths vary by config (512 to 1280; 32 or 72 tokens).
- **PLM scope:** PLM-1B/3B/8B combine a PE encoder with a Llama decoder; the repository provides generation via `apps/plm/generate.py`, training/finetuning configs and evaluation with `lmms-eval`. The pinned root README notes Transformers integration. It is a separate, larger, license-restricted contract from PE core.
- **Upstream runtime path:** Python 3.11+ package (README installs Python 3.12), PyTorch 2.5.1/torchvision 0.20.1/xformers/torchcodec CUDA wheels in the documented setup, timm, OpenCV, transformers and other dependencies. Checkpoints download from Hugging Face as `.pt` files (or sharded `.safetensors` for PLM). No ONNX/TensorRT export path is documented in this pinned snapshot.

## Unknowns and exclusions

- No subfamily or bounded slice is selected. PE-Core-B16-224 image/text embedding and PE-Spatial-B16-512 vision-only features are candidate slices for evaluation; PE-AV, A-Frame and PLM are deferred by default.
- No exported ONNX/TensorRT/LibTorch graph boundary exists; 2D RoPE, attention pooling, dynamic position interpolation, video frame averaging and tokenizer assets need an export/runtime spike.
- No checkpoint has been downloaded or locally hashed. The HF metadata revisions and sizes in [sources](specs/2026-12-31-scoping/sources.md) are upstream facts.
- No local reference fixture, preprocessing/tokenizer parity check, embedding/logit comparison, numerical tolerance, task-quality metric or latency/memory budget exists.
- Target hardware, runtime, precision, supported input sizes and text vocabulary assets are undecided. Benchmark tables in the upstream README are external context, not lab measurements.
- Code/package/model license statements differ across repository metadata, `setup.py`, `LICENSE.PE` and `LICENSE.PLM`; the selected subfamily and distribution model require explicit license review.
- `CMakeLists.txt` is an empty configuration scaffold only. There are no C++ targets, tests, export scripts or runtime assets yet.

The next gate is to audit the license for one subfamily, select one bounded first slice and checkpoint, freeze a reproducible upstream reference fixture, and prove an export/runtime path before implementation. See the [roadmap](specs/roadmap.md) and the [scoping packet](specs/2026-12-31-scoping/requirements.md).

## Upstream references

- [Perception Models repository](https://github.com/facebookresearch/perception_models) and [README](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/README.md)
- [Perception Encoder guide](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/apps/pe/README.md) · [PLM guide](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/apps/plm/README.md)
- [Vision encoder configs](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder/config.py) · [PE model code](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder/pe.py) · [Transforms](https://github.com/facebookresearch/perception_models/blob/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder/transforms.py)
- [Pin and source log](specs/2026-12-31-scoping/sources.md)
