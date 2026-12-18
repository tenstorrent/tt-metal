#!/usr/bin/env python
"""Verify weights, write per-layer goldens for the short texts, cross-check chunked scoring against the one-shot logits
and measure the embed-scale (bf16 vs fp32) sensitivity.  Usage: python run_short.py"""
import json
import time

import fp32_ref as R
import torch

t0 = time.time()
model = R.load_model(threads=10)
print(f"[load] {time.time()-t0:.0f}s MemAvailable {R.mem_available_gb():.0f} GB", flush=True)
t1 = time.time()
v = R.verify_weights(model)
print(
    "[verify]",
    {k: (x if k != "layer_scalars" else [round(y, 4) for y in x]) for k, x in v.items()},
    f"{time.time()-t1:.0f}s",
    flush=True,
)
json.dump(v, open(R.GOLDENS / "weights_verify.json", "w"), indent=1)
names = ["reasoning", "code", "agentic"]
for nm in names:
    t = R.load_text(nm)
    meta = R.layer_goldens(model, t["ids"], R.GOLDENS / "short" / nm)
    print(
        nm,
        "S",
        meta["seq_len"],
        "max layer abs diff vs HF",
        meta["max_layer_abs_diff_vs_hf"],
        "max rel l2",
        max(r["rel_l2_diff_vs_hf"] for r in meta["layers"].values()),
        f"{meta['wall_s']:.0f}s",
        flush=True,
    )
# chunked scoring == one-shot logits ?
t = R.load_text("code")
g = torch.load(R.GOLDENS / "short" / "code" / "logits.pt")
pos = list(range(0, len(t["ids"]) - 1, 7))
r = R.score_sequence(model, t["ids"], pos, chunk=100)
a = g["logprobs_fp16"][torch.tensor(pos)].float()
b = r["logprobs"].float()
print(
    "[chunked vs one-shot] max |dlogprob| (fp16 stored)",
    (a - b).abs().max().item(),
    "top1 agree",
    (g["top1"][torch.tensor(pos)].int() == r["top1"]).float().mean().item(),
    flush=True,
)
# bf16 embed scale sensitivity
model.model.embed_tokens.embed_scale.fill_(float(torch.tensor(model.ref_embed_scale).bfloat16().float()))
r2 = R.score_sequence(model, t["ids"], pos, chunk=100)
p = r["logprobs"].float().exp()
kl = (p * (r["logprobs"].float() - r2["logprobs"].float())).sum(-1)
print(
    "[embed scale bf16 vs fp32] KL mean",
    kl.mean().item(),
    "max",
    kl.max().item(),
    "top1 agree",
    (r["top1"] == r2["top1"]).float().mean().item(),
    flush=True,
)
print("total", time.time() - t0)
