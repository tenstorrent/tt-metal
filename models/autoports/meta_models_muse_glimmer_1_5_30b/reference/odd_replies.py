# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Are odd looking served replies the model's own? Scores replies of a question eval with fp32 and asks whether the served tokens
are draws from fp32's distribution under the eval's sampling (temperature 1, top_k 64, top_p 0.95).
``python odd_replies.py EVAL LABEL SET TASK[:TOKENS] ...``: tokens = where to cut the text (default: 7600).
Per reply: z = (sum of -log p of the served tokens - the entropy fp32 expects) / its standard deviation, so |z| < 3 for a faithful
port and far above for a wrong one; the served tokens outside fp32's nucleus; both again for the tokens with "???" and for special
tokens. Writes the set (compare.py's format, up to 1200 positions per text) for tests/test_served_accuracy.py CUT SET.
"""
import glob
import json
import sys
import time
from pathlib import Path

import model as ref
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
import qa  # noqa: E402

name, label, setname, *tasks = [a for a in sys.argv[1:] if a != "--dry"]
torch.set_num_threads(8)
W = Path(__file__).resolve().parents[5] / "work"
W = W if W.exists() else Path.home() / "bringup-muse-opus56/work"
tok = AutoTokenizer.from_pretrained(sorted(glob.glob(f"{ref.HF_HOME}/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0])
template = (Path(__file__).parents[1] / "serve/chat_template.jinja").read_text()
tasks_json = json.loads((Path(qa.__file__).parent / "tasks.json").read_text())
asked = {q["id"]: q["messages"] for q in qa.questions(name, next(d for d in (W / "data", W / "evals/data") if d.exists()), tasks_json)}
rows = {str(r["task"]): r for r in map(json.loads, open(W / f"evals/results/{name}/{label}/replies.jsonl"))}
texts = []
for t in tasks:
    t, _, cut = t.partition(":")
    m, use = rows[t]["response"]["choices"][0]["message"], rows[t]["response"]["usage"]
    p = tok.apply_chat_template(asked[t], chat_template=template, tokenize=False, add_generation_prompt=True, reasoning_effort="xhigh")
    p = tok(p, add_special_tokens=False).input_ids
    o = " to=self<|message|>" + (m.get("reasoning") or "")
    if m.get("content"):
        o += "<|eom|><|start|>assistant to=user<|message|>" + m["content"] + "<|eot|>"
    o = tok(o, add_special_tokens=False).input_ids
    print(f"{t}: prompt {len(p)} tokens (served {use['prompt_tokens']}), reply {len(o)} (served {use['completion_tokens']})", flush=True)
    assert len(p) == use["prompt_tokens"]
    texts.append((t, (p + o)[: int(cut or 7600)], len(p)))
if "--dry" in sys.argv:
    sys.exit()
w = ref.Weights()
t0 = time.time()
hs = ref.run_layerwise([ids for _, ids, _ in texts], w, verbose=True)
print(f"fp32: {sum(len(i) for _, i, _ in texts)} tokens in {time.time() - t0:.0f} s", flush=True)
nw, head = w.final_norm(), w.lm_head()
out = W / "ref" / setname
out.mkdir(exist_ok=True)
index = []
for (t, ids, n), h in zip(texts, hs):
    pos = torch.arange(n - 1, len(ids) - 1)
    nxt = torch.tensor(ids)[pos + 1]
    nll, ent, var, p1, rank, inside = [], [], [], [], [], []
    for a in range(0, len(pos), 512):
        lp = ref.softcap(ref.raw_logits(h[pos[a : a + 512]], nw, head)).log_softmax(-1)
        s = nxt[a : a + 512]
        v, i = lp.topk(64)
        q = v.exp()
        keep = (q.cumsum(-1) - q) < 0.95 * q.sum(-1, keepdim=True)
        q = torch.where(keep, q, 0)
        q = q / q.sum(-1, keepdim=True)
        lq = torch.where(keep, q.clamp_min(1e-30).log(), 0)
        e = -(q * lq).sum(-1)
        hit = (i == s[:, None]) & keep
        ent.append(e), var.append((q * lq**2).sum(-1) - e**2), inside.append(hit.any(-1)), nll.append(-(lq * hit).sum(-1))
        p1.append(lp.gather(-1, s[:, None])[:, 0].exp()), rank.append((lp > lp.gather(-1, s[:, None])).sum(-1))
    nll, ent, var, p1, rank, inside = map(torch.cat, (nll, ent, var, p1, rank, inside))
    piece = tok.convert_ids_to_tokens(nxt.tolist())
    odd = torch.tensor(["???" in x for x in piece])
    special = torch.tensor([x.startswith("<|") for x in piece])

    def line(what, m):
        k = m & inside
        z = float((nll[k] - ent[k]).sum() / var[k].sum().clamp_min(1e-9).sqrt())
        print(f"  {what}: {int(m.sum())} tokens, outside the nucleus {int((m & ~inside).sum())}, nll {nll[k].mean():.3f} entropy {ent[k].mean():.3f} z {z:+.2f}")

    print(t)
    line("all", torch.ones_like(odd))
    for a in range(0, len(pos), 1500):
        m = torch.zeros_like(odd)
        m[a : a + 1500] = True
        line(f"reply tokens {a}..", m)
    if odd.any():
        line('"???"', odd)
    for j in (special | ~inside).nonzero()[:, 0].tolist()[:25]:
        print(f"    at {j}: {tok.decode(ids[n + j - 6 : n + j])!r} -> {piece[j]!r} p {p1[j]:.2e} rank {int(rank[j])}")
    pick = torch.unique(torch.cat([pos[-800:], pos[(odd | special).nonzero()[:, 0]][:400]]))
    lo = ref.softcap(ref.raw_logits(h[pick], nw, head))
    lse = lo.logsumexp(-1)
    save_file({"pos": pick, "logprobs": (lo - lse[:, None]).half().contiguous(), "lse": lse}, str(out / f"{t}.safetensors"))
    index.append({"name": t, "kind": "reply", "ids": ids, "kinds": []})
    sys.stdout.flush()
(out / "texts.json").write_text(json.dumps(index))
