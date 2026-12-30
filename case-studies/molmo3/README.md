# Molmo3 C++ Inference

**Tracking status (2026-12-31): scoped only.** This case study is open and tracked, but no C++ inference implementation, runtime selection, correctness result or performance measurement exists yet.

Molmo3 is Ai2's open vision-language model family for image, multi-image and video understanding plus spatial and 3D grounding. It pairs a language model and vision encoder with dedicated pointing and segmentation heads; `molmo3-vllm` is the upstream serving plugin for the Hugging Face checkpoints.

From the lab root, enter this project before running its commands with `cd case-studies/molmo3`.

## Pinned upstream sources

Pinned on 2026-12-31. These are reference revisions for this case study, not locally validated artifacts.

| Source | Revision | Role |
| --- | --- | --- |
| [allenai/molmo3](https://github.com/allenai/molmo3) | [`3a90ba761db0d21014d8a9c59206336cd5d3eedb`](https://github.com/allenai/molmo3/tree/3a90ba761db0d21014d8a9c59206336cd5d3eedb) (2026-12-17) | Native PyTorch model configuration, preprocessing, grounding/Mask modules, training and evaluation code. |
| [allenai/molmo3-vllm](https://github.com/allenai/molmo3-vllm) | [`c66d923d910b95999d6f218a25bd21e95a9c636a`](https://github.com/allenai/molmo3-vllm/tree/c66d923d910b95999d6f218a25bd21e95a9c636a) (2026-12-15) | Python serving plugin for vLLM/vllm-omni, including grounding state, token handling, RLE mask outputs and the JSON document format. |
| [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) | [`5df8da1a719944671ebdae201991efdde512662c`](https://huggingface.co/allenai/Molmo3-4B/tree/5df8da1a719944671ebdae201991efdde512662c) (2026-12-17) | Smaller released checkpoint and Hugging Face processor configuration. |
| [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | [`41612eb8cacef77d4e635c7c4b934c659fd9e41b`](https://huggingface.co/allenai/Molmo3-8B/tree/41612eb8cacef77d4e635c7c4b934c659fd9e41b) (2026-12-17) | Larger released checkpoint sharing the 4B vision/grounding layout. |

Both upstream code repositories and the Hugging Face model cards declare Apache-2.0. The model card notes that training data includes third-party datasets with academic and non-commercial restrictions and that use is subject to Ai2's Responsible Use Guidelines; checkpoint and dataset redistribution terms must be reviewed before packaging.

## Contract snapshot

These facts come from the pinned repositories, model cards and `config.json` files. They have not been verified by a local checkpoint run or C++ implementation.

- **Models and architecture:** `Molmo3-4B` and `Molmo3-8B`. Model cards list Qwen3 text backbones (`Qwen3-4B-Instruct-2507` for 4B, `Qwen3-8B` for 8B) and a SigLIP 2 so400m patch14-384 vision encoder. Pinned configs show 36 text layers, a 152,064-token vocabulary, 16,384 maximum positions, a 25-layer 378×378 patch-14 vision tower, an adapter/connector and additional grounding/mask head parameters.
- **Inputs:** chat text, images or multi-image sets, one video per prompt, optional input points and optional depth maps. Upstream defaults tile images into up to 8 crops (evaluation examples use up to 24); video sampling defaults to at most 2 fps and 128 frames. Images and video cannot be mixed in one `molmo3-vllm` request. Preprocessing is defined by the Hugging Face processor and `olmo/models/molmo3/molmo3_preprocessor.py`; `molmo3-vllm` offers a faster `uint8_resize` path that can differ by one pixel level from the training float32 resize.
- **Outputs:** generated text tokens plus grounding elements derived from dedicated heads and location ids. The Hugging Face path returns `out.grounding` and decodes points, points with depth or surface normals, video tracks, boolean segmentation masks, 3D boxes and camera field of view. `molmo3-vllm` can return raw grounding tokens or a JSON document whose `text` keeps grounding tags, `multi_modal` holds decoded elements (points in pixels/normalized coordinates, masks as COCO RLE) and `tokens` preserves replayable output.
- **Upstream runtime paths:** Transformers 5.26+ according to the model card (greedy/sampling decoding, no beam search or multiple return sequences); the native `molmo3` repo pins Transformers `<5.6` for its PyTorch training/evaluation path; `molmo3-vllm` targets vLLM and vllm-omni 0.26.0, patches several framework internals and documents limits including forced piecewise CUDA graphs, disabled prefix caching/pipeline parallelism/speculative decoding/beam search, and unsupported `logprobs`.
- **Model size context:** the model card reports 20 GB (4B) and 35 GB (8B) fp32 native checkpoints. Hugging Face Hub metadata at the pinned revisions lists 4,876,182,016 and 8,695,178,240 safetensors parameters. No checkpoint has been downloaded into this lab.

## Unknowns and exclusions

- No exported ONNX/TensorRT/LibTorch graph boundary exists. The autoregressive language model, vision tower/connector and stateful grounding/mask heads may require multiple graphs or a LibTorch/custom runtime design.
- No first slice has been selected: full chat generation versus one bounded image task (for example pointing or segmentation) is an open decision.
- No local reference fixture, input/tensor hash, token sequence, logit tolerance or grounding-output comparison exists.
- Target hardware, backend, precision, memory/latency budget and supported input sizes are undecided. The model card's H100/vLLM serving numbers are upstream context, not measurements from this lab.
- Grounding quality metrics for points, masks, depth, normals and 3D boxes are not yet defined. No dataset accuracy claim is possible from this tracking entry.
- `CMakeLists.txt` is an empty configuration scaffold only. There are no C++ targets, tests, export scripts or runtime assets yet.

The next gate is to select one checkpoint and one bounded task, then freeze a reproducible upstream reference fixture and assess an export/runtime boundary before any implementation. See the [roadmap](specs/roadmap.md) and the [scoping packet](specs/2026-12-31-scoping/requirements.md).

## Upstream references

- [Molmo3 repository](https://github.com/allenai/molmo3) and [README](https://github.com/allenai/molmo3/blob/3a90ba761db0d21014d8a9c59206336cd5d3eedb/README.md)
- [Molmo3-vLLM repository](https://github.com/allenai/molmo3-vllm) and [README](https://github.com/allenai/molmo3-vllm/blob/c66d923d910b95999d6f218a25bd21e95a9c636a/README.md)
- [Molmo3-4B model card](https://huggingface.co/allenai/Molmo3-4B/blob/5df8da1a719944671ebdae201991efdde512662c/README.md) · [Molmo3-8B model card](https://huggingface.co/allenai/Molmo3-8B/blob/41612eb8cacef77d4e635c7c4b934c659fd9e41b/README.md)
- [Pin and source log](specs/2026-12-31-scoping/sources.md)
