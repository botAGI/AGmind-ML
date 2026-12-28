# AGmind-ML

**Small open models, each trained for one task, with the numbers before and after.**

Search in Russian, Armenian, Georgian, Kazakh and Uzbek, document splitting, query expansion. The weights are on [Hugging Face](https://huggingface.co/AGmind), the recipes and tests are here. Everything was trained on a single consumer graphics card: the Russian models on an RTX 5090, the four language models on a laptop RTX 5070 Ti.

Need a model for your own task? [Describe it](https://agmind.ai/contact/). We measure first, and say so if training will not pay off.

![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Serve](https://img.shields.io/badge/inference-AMD%20Vulkan-red)
![Lang](https://img.shields.io/badge/lang-RU%20HY%20KA%20KK%20UZ-informational)

## Models

| Project | What it does | Base | What came out |
|---|---|---|---|
| [**strizh-any-language**](strizh-any-language/) · 🤗 [hy](https://huggingface.co/AGmind/strizh-hy-retriever) [ka](https://huggingface.co/AGmind/strizh-ka-retriever) [kk](https://huggingface.co/AGmind/strizh-kk-retriever) [uz](https://huggingface.co/AGmind/strizh-uz-retriever) | One script that makes a small search model for one language. Armenian, Georgian, Kazakh and Uzbek are ready, and they also read the letters people really type | `intfloat/multilingual-e5-small`, teacher `BAAI/bge-m3` | Right passage first, % of 900 questions per language (Belebele, correct spelling), before → after: Armenian 53.7 → **66.2**, Georgian 56.4 → **68.4**, Kazakh 65.6 → **71.6**, Uzbek 58.7 → **76.2**. 25-32M parameters, under 24 minutes of training each. bge-m3, 568M, still finds more there: 81.0 to 85.6 |
| [**agmind-rag-splitter-ru**](agmind-rag-splitter-ru/) · [🤗](https://huggingface.co/AGmind/agmind-rag-splitter-ru) | Cuts a Russian document into pieces for search. The model returns the borders and a topic and never rewrites the text; the tables and code it recognises stay whole | `t-tech/T-lite-it-2.1` (Qwen3-8B) | GGUF Q5, 140 legal documents marked up by two other models: the checker could read the JSON in every answer, boundary F1@±1 0.606 (the first version: 99.3% and 0.595) |
| [**qmd-query-expansion-ru**](qmd-query-expansion-ru/) · [🤗](https://huggingface.co/AGmind/qmd-query-expansion-ru) | Prepares Russian questions for [qmd](https://github.com/tobi/qmd) search (hyde/lex/vec) | `Qwen/Qwen3-1.7B` | Right format on **99.8%** of 450 questions, the stock model on none. In a separate replay of the first search stage, 1,692 questions (RuBQ), almost nothing changed: right paragraph first for 54.5% with it, [55.0% without](https://agmind.ai/reports/qmd-russian-search/) |
| [**strizh-ru-retriever**](strizh-ru-retriever/) · [🤗](https://huggingface.co/AGmind/strizh-ru-retriever) · [GGUF](https://huggingface.co/AGmind/strizh-ru-retriever-GGUF) | Our first Russian search model, four layers, 24M | `deepvk/RuModernBERT-small` | Fast and weak: right paragraph first for 27.2% of 1,692 questions (RuBQ), multilingual-e5-small [60.6%](https://agmind.ai/reports/bm25-or-embeddings-russian-search/). For quality take that one or bge-m3 |

## Method

- **A strong model teaches a small one.** It labels the examples or shows which texts are close.
  Only the first Russian retriever also learned from labels made by people (MIRACL).
- **One graphics card.** RTX 5090, 32 GB, for the Russian models; a laptop RTX 5070 Ti, 12 GB, for the four languages. Generative models: bf16 LoRA; the splitter also with rsLoRA and a response-only loss.
  Embedders: teacher layer-pruning (warm-start) + contrastive (MNRL) on hard negatives,
  or a trimmed multilingual-e5-small that learns the order of texts from bge-m3.
- **Bases that know Cyrillic.** On one Russian passage of 42 words, special tokens left out, T-lite spends 1.74 tokens a word, Qwen2.5 2.71, Llama 2 3.17.
- **Runs in `llama.cpp`.** Every model has a GGUF file. The splitter and the Russian search model were run on AMD Strix Halo through Vulkan, without CUDA.

## Layout

```
AGmind-ML/
├── strizh-any-language/      # a search model for your language: script, tests, GGUF
├── agmind-rag-splitter-ru/   # document splitter
├── qmd-query-expansion-ru/   # query expansion
└── strizh-ru-retriever/      # the first Russian search model
```

Each project has its own `README.md`: task, method, metrics, scripts.

The code and the Russian models are under Apache-2.0, the four language models under MIT.
