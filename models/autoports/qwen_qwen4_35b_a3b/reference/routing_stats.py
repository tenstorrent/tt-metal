"""Expert routing statistics for the batch-32 DRAM floor.

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.routing_stats

(a) same text: from the 4096-token prefill goldens (goldens/prefill_S4096/layer_XX.pt, moe.topk_ids [4096, 8]) the
    number of distinct experts touched by 32 consecutive tokens, for every window start (stride 1), per layer:
    mean / min / max / p95 over windows. Also for 1 and 8 and 16 tokens for reference.
(b) 32 different texts: 32 texts of 160 tokens from 32 different source files (distinct packages and topics) are run
    through the model; per layer, the distinct experts touched by one token from each of the 32 texts, over 200 random
    draws (token index chosen uniformly in 64..159 per text, i.e. a decode-like position with context).
Writes /home/ubuntu/bringup/ref/routing_stats.json.
"""

import glob
import json
import os
import random

from .common import OUT, setup_torch

torch = setup_torch()

from . import model as M  # noqa: E402
from .texts import SITE  # noqa: E402
from .tokenizer import encode_chat  # noqa: E402
from .weights import Checkpoint  # noqa: E402

NE = 256


def distinct(ids_2d):
    return len(torch.unique(ids_2d))


def same_text(nlayers=40):
    res = {}
    for L in range(nlayers):
        t = torch.load(f"{OUT}/goldens/prefill_S4096/layer_{L:02d}.pt")["moe.topk_ids"]  # [4096, 8]
        S = t.shape[0]
        onehot = torch.zeros(S, NE, dtype=torch.int32)
        onehot.scatter_(1, t, 1)
        cs = torch.cat([torch.zeros(1, NE, dtype=torch.int32), onehot.cumsum(0)])
        row = {}
        for w in (1, 8, 16, 32):
            cnt = ((cs[w:] - cs[:-w]) > 0).sum(1).float()
            row[str(w)] = {
                "mean": cnt.mean().item(),
                "min": cnt.min().item(),
                "max": cnt.max().item(),
                "p95": torch.quantile(cnt, 0.95).item(),
            }
        res[L] = row
    return res


def texts_32(n=32, ntok=160):
    pkgs = sorted(glob.glob(f"{SITE}/*/"))
    files = []
    for p in pkgs:
        fs = sorted(glob.glob(p + "**/*.py", recursive=True), key=lambda f: (-os.path.getsize(f)))
        fs = [f for f in fs if os.path.getsize(f) > 4000]
        if fs:
            files.append(fs[len(fs) // 3])  # a mid-sized file from each package
    rnd = random.Random(0)
    rnd.shuffle(files)
    # fill up with more files if there are fewer than n packages
    allf = sorted(glob.glob(f"{SITE}/**/*.py", recursive=True))
    rnd.shuffle(allf)
    files = (files + [f for f in allf if f not in files and os.path.getsize(f) > 4000])[:n]
    out = []
    for f in files:
        src = open(f, encoding="utf-8", errors="replace").read()
        ids, _ = encode_chat(
            [{"role": "user", "content": f"Explain this code from {os.path.relpath(f, SITE)}:\n\n" + src[:6000]}],
            add_generation_prompt=True,
        )
        out.append((os.path.relpath(f, SITE), torch.tensor(ids[:ntok])))
    return out


def diff_texts(nlayers=40, draws=200):
    ckpt, cfg = Checkpoint(), M.Cfg()
    table, head = ckpt.ngram_table(), M.Head(cfg, ckpt)
    tx = texts_32()
    names = [n for n, _ in tx]
    ids = [t for _, t in tx]
    streams = [head.embed_stream(t) for t in ids]
    topk = {}
    for L in range(nlayers):
        W = ckpt.layer(L)
        ks = []
        for i, t in enumerate(ids):
            rec = {}
            streams[i] = M.run_layer(cfg, L, W, streams[i], t, 0, {}, table, rec=rec)
            ks.append(rec["moe"]["topk_ids"])
        topk[L] = ks
        print("layer", L, flush=True)
    rnd = random.Random(1)
    picks = [[rnd.randrange(64, len(ids[i])) for i in range(len(ids))] for _ in range(draws)]
    res = {}
    for L in range(nlayers):
        cnts = torch.tensor(
            [distinct(torch.stack([topk[L][i][p[i]] for i in range(len(ids))])) for p in picks], dtype=torch.float
        )
        res[L] = {
            "mean": cnts.mean().item(),
            "min": cnts.min().item(),
            "max": cnts.max().item(),
            "p95": torch.quantile(cnts, 0.95).item(),
        }
    return res, names, [len(i) for i in ids]


if __name__ == "__main__":
    a = same_text()
    b, names, lens = diff_texts()
    out = {
        "same_text_4096_distinct_experts_by_window": a,
        "different_texts_32_tokens_distinct_experts": b,
        "texts": names,
        "text_lens": lens,
        "num_experts": NE,
        "top_k": 8,
    }
    json.dump(out, open(f"{OUT}/routing_stats.json", "w"), indent=1)
    avg = lambda d, k: sum(d[L][k] for L in d) / len(d)
    print(
        "same text, 32 consecutive tokens: mean over layers of mean distinct", avg({L: a[L]["32"] for L in a}, "mean")
    )
    print("32 different texts: mean over layers of mean distinct", avg(b, "mean"), "(max possible 256)")
