# Sources — Molmo3 case-study scoping

Accessed 2026-12-31. These pinned sources establish the tracking snapshot only. Model cards and upstream code are external references, not local validation results.

| Topic | Pinned source | What was used |
| --- | --- | --- |
| Molmo3 overview, releases, license and HF/vLLM split | [allenai/molmo3 README @3a90ba76](https://github.com/allenai/molmo3/blob/3a90ba761db0d21014d8a9c59206336cd5d3eedb/README.md) | Native repo purpose, checkpoint links, Transformers/vLLM notes, Apache-2.0 and training-data caveat. |
| Molmo3 source pin | [allenai/molmo3 tree @3a90ba76](https://github.com/allenai/molmo3/tree/3a90ba761db0d21014d8a9c59206336cd5d3eedb) | Pinned native model code (`olmo/models/molmo3/`), mask modules and `pyproject.toml` (`transformers<5.6`). |
| vLLM plugin overview, limits and JSON documents | [allenai/molmo3-vllm README @c66d923d](https://github.com/allenai/molmo3-vllm/blob/c66d923d910b95999d6f218a25bd21e95a9c636a/README.md) | Serving modes, vLLM/vllm-omni 0.26.0 pins, patches, preprocessing `uint8_resize` caveat, streaming/video limits and unsupported features. |
| vLLM plugin source pin | [allenai/molmo3-vllm tree @c66d923d](https://github.com/allenai/molmo3-vllm/tree/c66d923d910b95999d6f218a25bd21e95a9c636a) | Pinned `config.py`, `model.py`, `grounding.py`, `document.py`, `processing.py`, `pyproject.toml` and tests. |
| Molmo3-4B model card and config | [Hugging Face @5df8da1a](https://huggingface.co/allenai/Molmo3-4B/tree/5df8da1a719944671ebdae201991efdde512662c) | Model card contract/examples, architecture bases, config dimensions, processor defaults (378×378, patch 14, 8 crops) and Apache-2.0 metadata. |
| Molmo3-8B model card and config | [Hugging Face @41612eb8](https://huggingface.co/allenai/Molmo3-8B/tree/41612eb8cacef77d4e635c7c4b934c659fd9e41b) | Model card metadata, config dimensions and shared vision/grounding layout. |

## Limits

- Source inspection was performed with read-only API calls; no upstream repository or checkpoint was vendored or downloaded into the lab.
- The Hugging Face `safetensors` parameter totals (4,876,182,016 and 8,695,178,240) and native fp32 size statements (20 GB and 35 GB) are upstream metadata only, not measured local artifacts.
- Upstream vLLM serving numbers on H100 are intentionally not treated as lab performance evidence.
