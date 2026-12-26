#!/usr/bin/env python3
"""The trained model as files for llama.cpp, F16 and Q8_0.

  python to_gguf.py <llama.cpp folder> work/hy/strizh-hy-retriever <out folder>

multilingual-e5-small is a BertModel with the tokenizer of XLM-RoBERTa. The converter knows this pair only under the name
XLMRobertaModel, and there it cuts the position table by pad_token_id + 1 rows. A plain BERT does not need the cut: with it every
position is shifted by one, nothing fails, and the vectors come out slightly wrong (cosine 0.998 instead of 1). So the config of a
temporary copy gets that name and an empty pad_token_id. The converter also wants the normalizer of tokenizer.json to be the
character map alone; e5 keeps it in a list together with a rule about double spaces, and llama.cpp has its own flag for those.
The weights are not touched. Checked with llama.cpp commit 1f1e6cb; compare your own file with check_gguf.py. The trap is known
to the project: issue #27277 and pull request #35696, still open on 26 December 2026. Once it is merged, the renaming is not needed.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    llama, model, out = (Path(p).absolute() for p in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t) / model.name
        t.mkdir()
        for p in model.iterdir():
            if p.name not in ("config.json", "train.json", "tokenizer.json"):
                (t / p.name).symlink_to(p)
        c = json.loads((model / "config.json").read_text(encoding="utf-8"))
        assert c["architectures"] == ["BertModel"], c["architectures"]
        c["architectures"] = ["XLMRobertaModel"]
        c["pad_token_id"] = None  # leaving the key out is not enough: the default 0 would come back and cut one row
        (t / "config.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
        k = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))
        if k["normalizer"]["type"] == "Sequence":
            k["normalizer"] = next(n for n in k["normalizer"]["normalizers"] if n["type"] == "Precompiled")
        (t / "tokenizer.json").write_text(json.dumps(k, ensure_ascii=False), encoding="utf-8")
        for kind in ("f16", "q8_0"):
            subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(t), "--outtype", kind, "--outfile", str(out / f"{model.name}.{kind.upper()}.gguf")],
                           check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
