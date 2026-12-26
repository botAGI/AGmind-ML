# strizh-any-language

**A recipe for a small search model in your own language, on one consumer graphics card.** Four models came out of it: Armenian, Georgian, Kazakh and Uzbek. Nobody marked a single pair by hand.

*По-русски: рецепт маленькой поисковой модели под свой язык и четыре готовые модели. Разбор с замерами: [agmind.ai](https://agmind.ai/ru/reports/train-search-model-any-language/).*

Right passage in the first place, % of 900 [Belebele](https://huggingface.co/datasets/facebook/belebele) questions, none of them seen in training:

| Language | Size | Correct spelling, before → after | bge-m3, 568M | The way people type, before → after | bge-m3, 568M |
|---|---:|---:|---:|---:|---:|
| [Armenian](https://huggingface.co/AGmind/strizh-hy-retriever) | 28.7M | 53.7 → **66.2** | 81.0 | 8.9 → **48.1** | 18.1 |
| [Georgian](https://huggingface.co/AGmind/strizh-ka-retriever) | 28.9M | 56.4 → **68.4** | 85.6 | 12.8 → **54.6** | 23.9 |
| [Kazakh](https://huggingface.co/AGmind/strizh-kk-retriever) | 25.5M | 65.6 → **71.6** | 84.0 | 40.8 → **64.3** | 66.4 |
| [Uzbek](https://huggingface.co/AGmind/strizh-uz-retriever) | 32.0M | 58.7 → **76.2** | 84.8 | 20.6 → **67.0** | 70.6 |

"Before" is multilingual-e5-small, 118M. "The way people type" is Latin letters for Armenian and Georgian, Russian letters only for Kazakh, Cyrillic for Uzbek. On the correct spelling bge-m3 stays ahead: with a graphics card take it. On eight processor threads the Armenian model reads 110 passages a second, bge-m3 6.5.

There is a second way for Armenian, Georgian and Uzbek: `typed.py` also turns the letters back. With this rule in front of the search bge-m3 is ahead on such questions too: in Armenian, where everyone types in their own way, 61.9% with the rule against 50.8% of our model without it. Kazakh has no such rule, one Russian letter stands for two or three Kazakh ones.

Scope: 26 December 2026, laptop RTX 5070 Ti with 12 GB, one run per language, 23–24 minutes of training. Models that other people made for these languages, tested next to ours: [Armenian](https://agmind.ai/reports/armenian-embedding-model/), [Georgian](https://agmind.ai/reports/georgian-embedding-model/), [Kazakh](https://agmind.ai/reports/kazakh-embedding-model/), [Uzbek](https://agmind.ai/reports/uzbek-embedding-model/). For Georgian and Uzbek there are ready models with a better score on the correct spelling, look at their licences first. Raw results: [agmind-lab](https://github.com/botAGI/agmind-lab/tree/main/experiments).

## Run it

```bash
pip install -r requirements.txt
python train_lang.py --lang hy get       # two models, one Wikipedia, the test
python train_lang.py --lang hy prep      # 200,000 pairs: a query and its paragraph
python train_lang.py --lang hy teach     # bge-m3 reads every text once
python train_lang.py --lang hy trim      # keep the word pieces of this language and Russian
python train_lang.py --lang hy train --layers 0,2,4,7,9,11 --typed 0.35 --name strizh-hy-retriever
python train_lang.py --lang hy dev  --path work/hy/strizh-hy-retriever   # choose variants by this score
python train_lang.py --lang hy test --path work/hy/strizh-hy-retriever   # look at this one once, at the end
```

A file for llama.cpp and its check:

```bash
python to_gguf.py <llama.cpp folder> work/hy/strizh-hy-retriever gguf
python check_gguf.py --lang hy <llama-server> gguf/strizh-hy-retriever.Q8_0.gguf work/hy/strizh-hy-retriever
```

## Your language

1. One line in `LANGS` of `train_lang.py`: the letters, the marks that end a sentence, a phrase to look at after trimming, the code of the language in Belebele.
2. If people type it in other letters, a table in `typed.py`: letter → usual spellings, added to `TABLES` under the code of the language. If not, leave `--typed` out.
3. Run `test` with `--path models/BAAI__bge-m3 --prefix "|"` first. On the correct spelling the student does not get further than its teacher. If bge-m3 is under 60%, we would start with collecting texts, not with training: that is our rule of thumb, not a measured border.

## How it works

- **Pairs.** A query is a sentence taken out of its paragraph, a few of its words, or the title with the heading.
- **Teacher.** [bge-m3](https://huggingface.co/BAAI/bge-m3) gives the vectors once. The student learns the order of the paragraphs inside a batch of 256, not the vectors themselves.
- **Dictionary.** [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) knows 250,002 word pieces, an Armenian text with some Russian needs 38,245, with the Latin spellings 46,170. The dictionary is most of the weight.
- **Layers.** Six of twelve stay. Four gave a model that is five points worse in Armenian.
- **Spelling.** Each query has a 35% chance to go in the letters people really use (in Uzbek that means Cyrillic with a 60% chance and Latin letters without the apostrophes with a 40% chance), the teacher's answer stays that of the correct spelling.

## Files

| File | What for |
|---|---|
| `train_lang.py` | all steps from the download to the final test |
| `typed.py`, `test_typed.py` | how people type, and its tests |
| `to_gguf.py`, `check_gguf.py` | a file for llama.cpp, and a check of how close its vectors are to the original |

The code is under the licence of this repository, the models are MIT. Inputs: multilingual-e5-small and bge-m3 (MIT), Wikipedia (CC BY-SA), Belebele and RuBQ (CC BY-SA, for the test and for the Russian dictionary).
