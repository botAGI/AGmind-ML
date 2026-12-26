# AGmind-ML

**Small models for search and RAG in Russian, Armenian, Georgian, Kazakh and Uzbek, trained on our own hardware.**
Made for the self-hosted [AGmind](https://github.com/botAGI/AGmind) RAG stack.
Teacher distillation, quantization to GGUF, inference on **AMD (Vulkan, no CUDA)** via
`llama.cpp`. Commercial-OK licenses, fully local. Trained on a single consumer GPU
(RTX 5090, the four language models on a laptop RTX 5070 Ti), deployed on AMD Strix Halo.
Shipped so far: a document splitter, query expansion, a Russian retrieval embedder, and
**[a recipe for a search model in any language](strizh-any-language/)** with four models made by it.

![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Serve](https://img.shields.io/badge/inference-AMD%20Vulkan-red)
![Lang](https://img.shields.io/badge/lang-RU%20HY%20KA%20KK%20UZ-informational)

## Models

| Project | What it does | Base | Key numbers | Status |
|---|---|---|---|---|
| [**agmind-rag-splitter-ru**](agmind-rag-splitter-ru/) · [🤗](https://huggingface.co/AGmind/agmind-rag-splitter-ru) | Context-aware document splitter for RAG: semantic chunks, tables and code kept whole, lossless reconstruction | `t-tech/T-lite-it-2.1` (Qwen3-8B) | 100% valid JSON, boundary-F1@±1 0.821 | ✅ on HF |
| [**qmd-query-expansion-ru**](qmd-query-expansion-ru/) · [🤗](https://huggingface.co/AGmind/qmd-query-expansion-ru) | Search-query expansion for [qmd](https://github.com/tobi/qmd) (hyde/lex/vec, word forms for BM25); fixes the stock model's English hallucinations on Russian | `Qwen/Qwen3-1.7B` | reward-score 94.8; 100% format | ✅ on HF |
| [**strizh-ru-retriever**](strizh-ru-retriever/) · [🤗](https://huggingface.co/AGmind/strizh-ru-retriever) · [GGUF](https://huggingface.co/AGmind/strizh-ru-retriever-GGUF) | RU-first no-prefix dense retriever: 4 layers, distilled by layer-pruning + BGE-M3 hard negatives. A speed/drop-in specialist — beats rubert-tiny2 on Russian, below USER2-small/bge-m3 on quality | `deepvk/RuModernBERT-small` | RU recall@10 0.75 (clean) / EN nDCG@10 0.34; 24M, fast on Strix Vulkan (slower on CPU) | ✅ on HF |
| [**strizh-any-language**](strizh-any-language/) · 🤗 [hy](https://huggingface.co/AGmind/strizh-hy-retriever) [ka](https://huggingface.co/AGmind/strizh-ka-retriever) [kk](https://huggingface.co/AGmind/strizh-kk-retriever) [uz](https://huggingface.co/AGmind/strizh-uz-retriever) | One script that makes a small search model for one language; Armenian, Georgian, Kazakh, Uzbek are ready, and they also read the letters people really type | `intfloat/multilingual-e5-small`, teacher `BAAI/bge-m3` | Armenian: right passage first 53.7% → 66.2% (Belebele), 29M; 23–24 minutes on a laptop | ✅ on HF |
| _next…_ | _(150M embedder, reranker, grounded-QA)_ | | | planned |

## Method

- **Teacher distillation.** A strong model labels the task or defines the target space —
  no manual annotation, with strict validation gates, dedup and retries.
- **One RTX 5090 (32 GB).** Generative models: bf16 LoRA; the splitter also with rsLoRA and a response-only loss.
  Embedders: teacher layer-pruning (warm-start) + contrastive (MNRL) on hard negatives,
  or a trimmed multilingual-e5-small that learns the order of texts from bge-m3.
- **Cyrillic bases.** Russian-tuned tokenizers are more economical than vanilla ones.
- **Deploy anywhere.** GGUF → `llama.cpp` Vulkan on AMD Strix Halo, no CUDA.

## Layout

```
AGmind-ML/
├── agmind-rag-splitter-ru/   # document splitter
├── qmd-query-expansion-ru/   # query expansion
├── strizh-ru-retriever/      # retrieval embedder
└── strizh-any-language/      # the same for your language: script, tests, GGUF
```

Each project has its own `README.md`: task, method, metrics, reproduction.
