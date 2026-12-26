# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""A served reply as a reference set (compare.py's format), to follow one suspicious reply through fp32, the format simulation
(quant.py --set NAME) and the device (tests/test_served_accuracy.py CUT NAME).
``python reply_set.py REPLY_LOG NAME``: the last baseline reply of the API suite's repeat_trap prompt.
Prints the places where fp32 does not agree with the served token, then the same margins under each format.
"""

import glob
import json
import sys
import time
from pathlib import Path

import model as ref
import quant
import torch
from compare import position_metrics
from safetensors.torch import save_file
from transformers import AutoTokenizer

log, name = sys.argv[1:3]
torch.set_num_threads(6)
out = quant.WORK / name
rows = [json.loads(line) for line in open(log)]
row = [r for r in rows if "chat" in r["path"] and r["request"].get("prompt_chars") == 63 and r["request"].get("temperature") == 0.1
       and not any("penalty" in k for k in r["request"]) and r["response"]][-1]  # fmt: skip
tok = AutoTokenizer.from_pretrained(
    sorted(glob.glob(f"{ref.HF_HOME}/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0]
)
template = (Path(__file__).parents[1] / "serve/chat_template.jinja").read_text()
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a very repetitive story."}], chat_template=template, tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)  # fmt: skip
p = tok(prompt, add_special_tokens=False).input_ids
o = tok(row["response"]["choices"][0]["message"]["content"], add_special_tokens=False).input_ids
ids, pos = p + o, torch.arange(len(p) - 1, len(p) + len(o) - 1)
nxt = torch.tensor(ids)[pos + 1]
W = ref.Weights()
base = None
for label, spec, mats in (
    ("fp32", "", "fp32"),
    ("bf16 activations", "", "bf16"),
    ("bfp8 weights", "all:bf8", "bf16"),
    ("bfp8 weights and KV", "all:bf8,kv:bf8", "bf16"),
):
    t = time.time()
    pick, kv = quant.parse(spec)
    cast = (lambda w: w.bfloat16()) if mats == "bf16" else (lambda w: w)
    kvf = (lambda c, x: quant.quantize(x, kv[c] + "/in") if c in kv else x) if kv else None
    fold = bool(spec)
    h = ref.run_layerwise(
        [ids], W, transform=lambda l, s, w: cast(quant.quantize(w, pick(l, s), l, s)), fold=fold, kv_transform=kvf
    )[0][pos]
    nw, head = W.final_norm(), W.lm_head()
    if fold:
        nw, head = torch.ones_like(nw), head * nw[None]
    x = ref.softcap(ref.raw_logits(h, nw, cast(quant.quantize(head, pick(-1, "lm_head"), -1, "lm_head"))))
    if base is None:
        lse = x.logsumexp(-1)
        base = x - lse[:, None]
        out.mkdir(exist_ok=True)
        (out / "texts.json").write_text(json.dumps([{"name": name, "kind": "reply", "ids": ids, "kinds": []}]))
        save_file({"pos": pos, "logprobs": base.half().contiguous(), "lse": lse}, str(out / f"{name}.safetensors"))
        bad = (base.argmax(-1) != nxt).nonzero()[:, 0].tolist()
        alt = base[bad].argmax(-1)
    m = position_metrics(base, x)
    r = torch.arange(len(bad))
    print(
        f"{label}: KL mean {m['kl'].mean():.4f} p95 {m['kl'].quantile(0.95):.4f} max {m['kl'].max():.3f} at {int(pos[m['kl'].argmax()])}, top-1 {100 * m['top1'].mean():.2f} ({time.time() - t:.0f} s)"
    )
    print(
        "   served - fp32's choice, in logits:",
        [
            (int(pos[b]), tok.decode([int(nxt[b])]), tok.decode([int(a)]), round(float(x[b, nxt[b]] - x[b, a]), 2))
            for b, a in zip(bad, alt)
        ],
        flush=True,
    )
