"""Long fp32 reference: prompt of N tokens (chat template; real python source files + a question), chunked prefill,
then 256 model-written tokens (sampled, T=1 top_p .95 top_k 64) decoded with the cache. Saves logits for the 256 rows
positions N-1 .. N+254 (each row predicts the next token) and for a sparse sample of earlier positions per bucket.
Usage: python long_ref.py N out_prefix [chunk]"""
import glob
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from make_goldens import enc, sample, tok
from ref_model import *
from safetensors.torch import save_file

torch.set_num_threads(12)
N = int(sys.argv[1])
out = sys.argv[2]
CH = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
NGEN = 256
files = sorted(
    glob.glob("/usr/lib/python3*/*.py")
    + glob.glob(
        "/home/ttuser/bringup-gemma4-12b-p300/tt-metal/python_env/lib/python3.12/site-packages/torch/nn/modules/*.py"
    )
)
head = enc("<bos>" if False else "")
pre = tok.apply_chat_template(
    [
        {"role": "system", "content": "You are a senior Python engineer reviewing source files."},
        {"role": "user", "content": "@@@"},
    ],
    tokenize=False,
    add_generation_prompt=True,
).split("@@@")
q = "\n\nQuestion: Based on the code above, which module defines the most classes and what is the single biggest design weakness you can see? Answer concisely."
a = tok(pre[0], add_special_tokens=False).input_ids
b = tok(q + pre[1], add_special_tokens=False).input_ids
budget = N - len(a) - len(b)
body = []
for fn in files:
    try:
        t = "\n\n# ==== file: %s ====\n" % os.path.basename(fn) + open(fn, errors="ignore").read()
    except Exception:
        continue
    body += tok(t, add_special_tokens=False).input_ids
    if len(body) >= budget:
        break
assert len(body) >= budget, "not enough source"
ids = a + body[:budget] + b
assert len(ids) == N
rng = random.Random(0)
sample_rows = (
    sorted(
        set(
            rng.sample(range(0, 128), 8)
            + rng.sample(range(128, 512), 16)
            + rng.sample(range(512, 2048), 24)
            + rng.sample(range(2048, 8192), 32)
            + (rng.sample(range(8192, min(N, 32768) - 300), 40) if N > 8192 + 300 else [])
        )
    )
    if N > 2300
    else list(range(0, N - 1, max(1, N // 64)))
)
sample_rows = [r for r in sample_rows if r < N - 1] + [N - 1]
m = RefModel()
cache = m.new_cache(trim_sliding=True)
t0 = time.time()
saved = {}
torch.manual_seed(0)
sr = torch.tensor(sample_rows)
with torch.no_grad():
    for c0 in range(0, N, CH):
        x = torch.tensor(ids[c0 : c0 + CH])
        rows = sr[(sr >= c0) & (sr < c0 + len(x))] - c0
        lg, cache = m.forward(x, cache, c0, head_rows=rows)
        for r, l in zip(rows.tolist(), lg):
            saved[c0 + r] = l.clone()
        print("prefill", c0 + len(x), "%.0fs" % (time.time() - t0), flush=True)
    gen = torch.Generator().manual_seed(7)
    new = []
    dec_logits = [saved[N - 1]]
    t = sample(saved[N - 1], gen)
    for s in range(NGEN - 1):
        new.append(t)
        lg, cache = m.forward(torch.tensor([t]), cache, N + s)
        dec_logits.append(lg[0].clone())
        t = sample(lg[0], gen)
    new.append(t)
    print("decode done %.0fs" % (time.time() - t0), flush=True)
T = {
    "ids": torch.tensor(ids + new),
    "sample_pos": torch.tensor(sorted(k for k in saved if k != N - 1)),
    "sample_logits": torch.stack([saved[k] for k in sorted(k for k in saved if k != N - 1)]),
    "tail_logits": torch.stack(dec_logits),
}  # row j = logits at absolute position N-1+j
save_file(T, out + ".safetensors")
json.dump(
    {
        "n_prompt": N,
        "n_gen": NGEN,
        "tail_first_pos": N - 1,
        "seconds": time.time() - t0,
        "role": [0] * N + [1] * NGEN,
        "note": "tail_logits[j] is the next-token distribution at absolute position N-1+j; sample_logits rows at sample_pos",
    },
    open(out + ".json", "w"),
)
print("saved", out, "%.0fs" % (time.time() - t0))
