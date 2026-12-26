#!/usr/bin/env python3
"""A small search model for one language: trim the vocabulary, drop layers, retrain. One graphics card, nobody marks anything by hand.

  python train_lang.py --lang hy get       downloads: multilingual-e5-small, bge-m3, Wikipedia of the language, Russian paragraphs, Belebele
  python train_lang.py --lang hy prep      Wikipedia becomes pairs (query, paragraph): work/hy/pairs.jsonl, a dev set apart
  python train_lang.py --lang hy teach     bge-m3 reads every query and paragraph once: work/hy/teacher.npz
  python train_lang.py --lang hy trim      multilingual-e5-small keeps the word pieces of this language and Russian: work/hy/trimmed
  python train_lang.py --lang hy train --layers 0,2,4,7,9,11 --typed 0.35 --name strizh-hy-retriever
  python train_lang.py --lang hy dev --path work/hy/strizh-hy-retriever      score on 2,000 held-out pairs: choose variants by it
  python train_lang.py --lang hy test --path work/hy/strizh-hy-retriever     the final test on Belebele, only once

models/, data/ and work/ appear in the folder where you run it.
Another language is another line in LANGS. If people type it in their own way (Latin letters, a neighbour's keyboard), add a table to typed.py,
otherwise train without --typed.

Open inputs: intfloat/multilingual-e5-small (MIT), BAAI/bge-m3 (MIT), Wikipedia of 1 November 2023 (CC BY-SA 3.0), paragraphs of
mteb/RuBQRetrieval (CC BY-SA 4.0, only to see which Russian word pieces to keep), facebook/belebele (CC BY-SA 4.0, only for the test).
"""
import argparse
import collections
import json
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np

from typed import typed

H = Path.cwd()
LANG, W, ARM = "", H, None
BASE = H / "models/intfloat__multilingual-e5-small"
TEACHER = H / "models/BAAI__bge-m3"
# letters of the language, end of a sentence, a phrase to look at after trimming, the name of the language in Belebele
LANGS = {
    "hy": ("\u0531-\u0587", "։:", "Որտե՞ղ է գտնվում Երևանի պետական համալսարանը", "hye_Armn"),
    "ka": ("\u10a0-\u10ff", ".!?", "სად მდებარეობს თბილისის სახელმწიფო უნივერსიტეტი", "kat_Geor"),
    "kk": ("\u0400-\u04ff", ".!?", "Қазақ ұлттық университеті қай қалада орналасқан", "kaz_Cyrl"),
    "uz": ("A-Za-zʻʼ‘’'", ".!?", "Oʻzbekiston milliy universiteti qaysi shaharda joylashgan", "uzn_Latn"),
}


def use(lang):
    global LANG, W, ARM, SENT, PHRASE
    LANG, W = lang, H / "work" / lang
    letters, stops, PHRASE, _ = LANGS[lang]
    ARM, SENT = re.compile(f"[{letters}]"), re.compile(rf"(?<=[{re.escape(stops)}])\s+")


def get():
    """Everything the other steps read. About 2.8 GB of models and one Wikipedia, 0.2 to 0.5 GB for these four languages."""
    from huggingface_hub import snapshot_download
    small = ["*.json", "*.model", "1_Pooling/*"]
    snapshot_download("intfloat/multilingual-e5-small", local_dir=BASE, allow_patterns=small + ["model.safetensors"])
    snapshot_download("BAAI/bge-m3", local_dir=TEACHER, allow_patterns=small + ["pytorch_model.bin"])
    snapshot_download("wikimedia/wikipedia", repo_type="dataset", local_dir=H / "data/wikipedia", allow_patterns=[f"20231101.{LANG}/*"])
    snapshot_download("mteb/RuBQRetrieval", repo_type="dataset", local_dir=H / "data/RuBQRetrieval", allow_patterns=["corpus/*"])
    snapshot_download("facebook/belebele", repo_type="dataset", local_dir=H / "data/belebele", allow_patterns=[f"data/{LANGS[LANG][3]}.jsonl"])


def load_model(folder):
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(folder), device="cuda", model_kwargs={"dtype": torch.float16}, trust_remote_code=False)


def ranks(m, qp, dp, docs, qs, gold):
    """the place of the right passage for every question, exact search"""
    import torch
    enc = lambda x, p: m.encode([p + s for s in x], batch_size=128 if m.max_seq_length <= 512 else 24, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False, prompt="").float()
    s = enc(qs, qp) @ enc(docs, dp).T
    g = s[torch.arange(len(qs)), torch.as_tensor(gold, device=s.device)]
    return ((s > g[:, None]).sum(1) + 1).cpu().numpy()


def metrics(rank):
    m = lambda x: round(float(np.mean(x)), 4)
    return {"hit@1": m(rank == 1), "hit@10": m(rank <= 10), "ndcg@10": m(np.where(rank <= 10, 1 / np.log2(rank + 1), 0))}


def wiki(lang):
    import pyarrow.parquet as pq
    for f in sorted((H / f"data/wikipedia/20231101.{lang}").glob("*.parquet")):
        for r in pq.read_table(f, columns=["title", "text"]).to_pylist():
            yield r["title"], r["text"]


def prep(n_pairs, seed=7):
    rng, shapes, pairs, seen = random.Random(seed), collections.Counter(), [], 0
    for title, text in wiki(LANG):
        seen += 1
        head, n = "", 0
        paras = [p.strip() for p in text.split("\n") if p.strip()]
        for i, p in enumerate(paras):
            if len(p) < 60 and not re.search(r"[։:.,…]$", p):
                head = p  # a section heading is a short line without a full stop
                continue
            if not 140 <= len(p) <= 1500 or len(ARM.findall(p)) < 0.55 * len(p):
                continue
            w = p.split()
            shape = " ".join(x[-3:] for x in w[3:9])  # articles written by a bot repeat one phrase with other names
            shapes[shape] += 1
            if shapes[shape] > 8:
                continue
            s = [x for x in SENT.split(p) if x]
            kind, r = None, rng.random()
            if len(s) >= 3 and r < 0.45:
                k = rng.randrange(len(s))
                q, doc, kind = s[k], " ".join(s[:k] + s[k + 1:]), "sentence"
            elif r < 0.65:
                k = rng.randint(3, 7)
                j = sorted(rng.sample(range(len(w)), min(k, len(w))))
                q, doc, kind = " ".join(w[a].strip("«»(),.։՝՞") for a in j), p, "words"
            else:
                q, doc, kind = (f"{title} {head}".strip() if head else title), p, "title"
            if len(q) < 4 or len(doc) < 100:
                continue
            pairs.append({"q": q[:400], "d": doc, "kind": kind})
            n += 1
            if n >= 3:
                break
    rng.shuffle(pairs)
    W.mkdir(parents=True, exist_ok=True)
    dev, train = pairs[:2000], pairs[2000:2000 + n_pairs]
    extra = [p["d"] for p in pairs[2000 + n_pairs:2000 + n_pairs + 18000]] or [p["d"] for p in train[:18000]]
    for name, rows in (("dev", dev), ("pairs", train)):
        (W / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (W / "dev_extra.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in extra), encoding="utf-8")
    print("articles", seen, "| pairs made", len(pairs), "| train", len(train), collections.Counter(p["kind"] for p in train), "| dev", len(dev), "| extra passages for dev", len(extra))
    for p in train[:4]:
        print("  ", p["kind"], "|", p["q"][:110], "→", p["d"][:110])


def rows(name):
    return [json.loads(l) for l in (W / f"{name}.jsonl").open(encoding="utf-8")]


def teach():
    m = load_model(TEACHER)
    m.max_seq_length = 256
    p, t = rows("pairs"), time.perf_counter()
    enc = lambda x: m.encode(x, batch_size=256, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False, prompt="").half().cpu().numpy()
    q, d = enc([x["q"] for x in p]), enc([x["d"] for x in p])
    np.savez(W / "teacher.npz", q=q, d=d)
    print("teacher read", 2 * len(p), "texts in", round(time.perf_counter() - t), "s, dim", q.shape[1], "| mean similarity of a pair", round(float((q.astype(np.float32) * d.astype(np.float32)).sum(1).mean()), 3))


def trim(keep_min):
    """Keep only the vocabulary pieces that the texts of this language and Russian really use."""
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModel
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    tok.no_padding(), tok.no_truncation()
    cnt = collections.Counter()

    def feed(texts):
        for i in range(0, len(texts), 4000):
            for e in tok.encode_batch(texts[i:i + 4000]):
                cnt.update(e.ids)
    p, rng = rows("pairs"), random.Random(5)
    feed([x["q"] + " " + x["d"] for x in p])
    feed([typed(LANG, x["q"], rng) for x in p])  # the way people type it
    if LANG == "uz":
        feed([typed(LANG, x["d"]) for x in p[:60000]])
    own = len([1 for v in cnt.values() if v >= keep_min])
    rng = random.Random(3)
    import pyarrow.parquet as pq
    ru = [r["text"] for r in pq.read_table(H / "data/RuBQRetrieval/corpus/test-00000-of-00001.parquet", columns=["text"]).to_pylist()]
    feed(rng.sample(ru, 30000))
    d = json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = d["model"]["vocab"]
    special = {t["id"] for t in d["added_tokens"]}
    keep = [i for i, (piece, _) in enumerate(vocab) if i in special or cnt[i] >= keep_min or len(piece.lstrip("▁")) <= 1]
    new = {old: i for i, old in enumerate(keep)}
    d["model"]["vocab"] = [vocab[i] for i in keep]
    d["model"]["unk_id"] = new[d["model"]["unk_id"]]
    dropped = [t for t in d["added_tokens"] if t["id"] >= len(vocab) and t["content"] != "<mask>"]
    d["added_tokens"] = [dict(t, id=new[t["id"]] if t["id"] in new else len(keep)) for t in d["added_tokens"] if t not in dropped]
    pp = json.dumps(d["post_processor"])
    d["post_processor"] = json.loads(pp)
    for name, s in d["post_processor"].get("special_tokens", {}).items():
        s["ids"] = [new[i] for i in s["ids"]]
    out = W / "trimmed"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    m = AutoModel.from_pretrained(BASE)
    old = m.embeddings.word_embeddings.weight.data
    extra = [t for t in d["added_tokens"] if t["id"] == len(keep)]
    table = old[keep]
    if extra:
        mask_old = next(t["id"] for t in json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"] if t["content"] == extra[0]["content"])
        table = torch.cat([table, old[mask_old:mask_old + 1]])
    m.embeddings.word_embeddings = torch.nn.Embedding.from_pretrained(table, freeze=False, padding_idx=m.config.pad_token_id if m.config.pad_token_id in range(len(keep)) else None)
    m.config.vocab_size = table.shape[0]
    m.config.pad_token_id = new.get(m.config.pad_token_id, m.config.pad_token_id)
    m.save_pretrained(out)
    (out / "tokenizer.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    for f in ("tokenizer_config.json", "special_tokens_map.json", "modules.json", "sentence_bert_config.json"):
        if (BASE / f).exists():
            shutil.copy(BASE / f, out / f)
    shutil.copytree(BASE / "1_Pooling", out / "1_Pooling")
    if (BASE / "2_Normalize").exists():
        shutil.copytree(BASE / "2_Normalize", out / "2_Normalize")
    else:
        (out / "2_Normalize").mkdir(exist_ok=True)
    t2, s = Tokenizer.from_file(str(out / "tokenizer.json")), PHRASE
    print("pieces kept", len(keep), "of", len(vocab), "(from this language alone:", own, ") | parameters, M", round(sum(p.numel() for p in m.parameters()) / 1e6, 1))
    print("before:", Tokenizer.from_file(str(BASE / "tokenizer.json")).encode(s).tokens)
    print("after: ", t2.encode(s).tokens)


def dev_score(m, qp="query: ", dp="passage: "):
    d = rows("dev")
    docs = [x["d"] for x in d] + rows("dev_extra")
    one = lambda q: metrics(ranks(m, qp, dp, docs, q, np.arange(len(d))))
    return {"as written": one([x["q"] for x in d]), "as people type": one([typed(LANG, x["q"]) for x in d])}


def belebele(lang):
    """The same 900 questions in 122 languages, 488 to 500 passages in each: questions, passages, the number of the right passage"""
    r = [json.loads(l) for l in (H / f"data/belebele/data/{LANGS[lang][3]}.jsonl").open(encoding="utf-8")]
    r.sort(key=lambda x: (x["link"], int(x["question_number"])))
    docs = list(dict.fromkeys(x["flores_passage"] for x in r))
    at = {d: i for i, d in enumerate(docs)}
    return [x["question"] for x in r], docs, np.array([at[x["flores_passage"]] for x in r])


def test_score(m, qp="query: ", dp="passage: "):
    q, docs, gold = belebele(LANG)
    one = lambda q: metrics(ranks(m, qp, dp, docs, q, gold))
    return {"as written": one(q), "as people type": one([typed(LANG, x) for x in q])}


def train(layers, name, epochs, bs, lr, tau, seed=11, start="", share=0.0):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    src = Path(start) if start else W / "trimmed"
    tok, m = AutoTokenizer.from_pretrained(src), AutoModel.from_pretrained(src)
    if layers:
        m.encoder.layer = torch.nn.ModuleList([m.encoder.layer[i] for i in layers])
        m.config.num_hidden_layers = len(layers)
    torch.nn.Module.train(m.cuda())  # not m.train(): transformers 5.27 would fetch compiled kernels from the Hub there
    p = rows("pairs")
    z = np.load(W / "teacher.npz")
    Tq, Td = torch.from_numpy(z["q"]), torch.from_numpy(z["d"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, fused=True)
    steps = epochs * (len(p) // bs)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    print(name, "| layers", m.config.num_hidden_layers, "| parameters, M", round(sum(x.numel() for x in m.parameters()) / 1e6, 1), "| steps", steps, flush=True)

    def emb(texts, pre, cut):
        b = tok([pre + t for t in texts], padding=True, truncation=True, max_length=cut, return_tensors="pt", pad_to_multiple_of=8).to("cuda")
        h = m(**b).last_hidden_state
        k = b["attention_mask"].unsqueeze(-1)
        return F.normalize((h * k).sum(1).float() / k.sum(1), dim=-1)
    rng, spell, t0, n, ema = np.random.default_rng(seed), random.Random(seed), time.perf_counter(), 0, None
    # part of the questions goes in the way people type it; the teacher's vector stays that of the normal spelling
    ask = lambda t: typed(LANG, t, spell) if share and spell.random() < share else t
    read = lambda t: typed(LANG, t) if share and LANG == "uz" and spell.random() < share / 2 else t
    for ep in range(epochs):
        order = rng.permutation(len(p))
        for i in range(0, len(p) - bs + 1, bs):
            j = order[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q, d = emb([ask(p[k]["q"]) for k in j], "query: ", 96), emb([read(p[k]["d"]) for k in j], "passage: ", 256)
            jt = torch.as_tensor(j)
            tq, td = Tq[jt].cuda().float(), Td[jt].cuda().float()
            loss = 0.0
            for a, b, ta, tb in ((q, d, tq, td), (d, q, td, tq), (d, d, td, td)):
                S, T = a @ b.T / tau, ta @ tb.T / 0.02
                if a is b:  # a paragraph against the others: its own copy says nothing
                    eye = torch.eye(bs, dtype=torch.bool, device="cuda")
                    S, T = S.masked_fill(eye, -1e4), T.masked_fill(eye, -1e4)
                loss = loss + F.kl_div(F.log_softmax(S, -1), F.softmax(T, -1), reduction="batchmean") * (0.5 if a is b else 1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(), sch.step(), opt.zero_grad(set_to_none=True)
            n += 1
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        print(f"  epoch {ep + 1}/{epochs} step {n} loss {ema:.4f} {time.perf_counter() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    out = W / name
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out)
    m.half().save_pretrained(out)
    (out / "train.json").write_text(json.dumps({"name": name, "layers": layers, "epochs": epochs, "batch": bs, "lr": lr, "tau": tau, "seed": seed, "typed_share": share, "pairs": len(p), "steps": n,
                                                "seconds": round(time.perf_counter() - t0), "parameters": sum(x.numel() for x in m.parameters()), "start": str(src.name)}, indent=1), encoding="utf-8")
    # e5 itself ships without this file, so encode_query() and encode_document() of sentence-transformers add nothing there
    (out / "config_sentence_transformers.json").write_text(json.dumps({"model_type": "SentenceTransformer", "prompts": {"query": "query: ", "document": "passage: "}, "default_prompt_name": None, "similarity_fn_name": "cosine"}, indent=1) + "\n", encoding="utf-8")
    del m
    torch.cuda.empty_cache()
    print("  dev", dev_score(load_model(out)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--lang", required=True, choices=list(LANGS))
    a.add_argument("cmd", choices=["get", "prep", "teach", "trim", "train", "dev", "test"])
    a.add_argument("--pairs", type=int, default=200000)
    a.add_argument("--keep-min", type=int, default=12)
    a.add_argument("--layers", default="")
    a.add_argument("--name", default="model")
    a.add_argument("--epochs", type=int, default=6)
    a.add_argument("--bs", type=int, default=256)
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--tau", type=float, default=0.03)
    a.add_argument("--start", default="")
    a.add_argument("--typed", type=float, default=0.0, help="share of questions given the way people type them")
    a.add_argument("--path", default="")
    a.add_argument("--prefix", default="query: |passage: ")
    o = a.parse_args()
    use(o.lang)
    if o.cmd == "get":
        get()
    elif o.cmd == "prep":
        prep(o.pairs)
    elif o.cmd == "teach":
        teach()
    elif o.cmd == "trim":
        trim(o.keep_min)
    elif o.cmd == "train":
        train([int(x) for x in o.layers.split(",")] if o.layers else [], o.name, o.epochs, o.bs, o.lr, o.tau, start=o.start, share=o.typed)
    else:
        print(o.path, (dev_score if o.cmd == "dev" else test_score)(load_model(o.path), *o.prefix.split("|")))
