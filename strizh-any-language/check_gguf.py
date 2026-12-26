#!/usr/bin/env python3
"""The file for llama.cpp against the original weights: the same questions and passages, the vectors compared.

  python check_gguf.py --lang hy <llama-server> <file.gguf> work/hy/strizh-hy-retriever

A cosine of 1.000 for F16 and 0.999 or more for Q8_0 means that the file is right.
"""
import json
import subprocess
import sys
import time
import urllib.request

import numpy as np

import train_lang as T

PORT = 8097
URL = f"http://127.0.0.1:{PORT}"


def post(texts):
    r = urllib.request.Request(URL + "/v1/embeddings", data=json.dumps({"input": texts}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f:
        d = json.load(f)["data"]
    x = np.array([x["embedding"] for x in sorted(d, key=lambda x: x["index"])], np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


if __name__ == "__main__":
    assert sys.argv[1] == "--lang", __doc__
    lang, server, gguf, model = sys.argv[2:6]
    q, p, gold = T.belebele(lang)
    q, p = ["query: " + x for x in q], ["passage: " + x for x in p]
    s = subprocess.Popen([server, "-m", gguf, "--embedding", "--host", "127.0.0.1", "--port", str(PORT), "-t", "4", "-c", "4096", "-b", "4096", "-ub", "4096", "-np", "8"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(URL + "/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.2)
        Q = np.concatenate([post(q[i:i + 16]) for i in range(0, len(q), 16)])
        D = np.concatenate([post(p[i:i + 8]) for i in range(0, len(p), 8)])
    finally:
        s.terminate()
        s.wait(20)
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model, device="cpu", model_kwargs={"dtype": torch.float32})
    a, b = m.encode(q, normalize_embeddings=True, prompt=""), m.encode(p, normalize_embeddings=True, prompt="")
    hit = lambda x, y: float(np.mean((x @ y.T).argmax(1) == gold))
    cq, cp = (a * Q).sum(1), (b * D).sum(1)
    print(json.dumps({"file": gguf.split("/")[-1], "questions": len(q), "passages": len(p), "cosine mean": round(float(np.concatenate([cq, cp]).mean()), 4), "cosine min": round(float(min(cq.min(), cp.min())), 4),
                      "hit@1 original": round(hit(a, b), 4), "hit@1 gguf": round(hit(Q, D), 4)}))
