# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""What the storage formats alone cost behind a 32768-token context, on the CPU (REPORT.md, "Up to 525K"): the last stretch of the 32K set
from the fp32 K, V that long_context.py saved, with the weights, K and V rounded to the served formats, against the fp32 rows of the same positions.
The rounded weights act on these last tokens only: the K, V behind them were computed in fp32 and then rounded. python tail_formats.py"""
import json, sys, time

import model as ref
import torch
from bfp import bfp  # noqa: F401
from compare import position_metrics
from long_context import WORK, load_kv
from quant import parse, quantize
from safetensors.torch import load_file

CONFIGS = {"bf16 matmul inputs": "", "and weights bfp8": "all:bf8", "and K, V bfp8 (as served)": "all:bf8,kv:bf8"}

if __name__ == "__main__":
    d = WORK / "long32k"; ids = json.loads((d / "texts.json").read_text())[0]["ids"]; n = 32768
    r = load_file(str(d / "agent_32768.safetensors")); m = r["pos"] >= n; rows = r["pos"][m].long() - n; lp = r["logprobs"][m]
    W = ref.Weights(); kv = load_kv(d); got = {}
    with torch.no_grad():
        for name, spec in CONFIGS.items():
            t0 = time.time(); pick, kf = parse(spec); fold = bool(spec)
            tf = lambda layer, s, w: quantize(w, pick(layer, s), layer, s).bfloat16()  # noqa: E731,B023
            kt = (lambda c, x: quantize(x, "bf8/in")) if kf else None
            x = W.embed(torch.tensor(ids[n:]))
            for i in range(ref.CFG.n_layers):
                past = kv[i] if kt is None else (kt("k", kv[i][0].float()), kt("v", kv[i][1].float()), kv[i][2])
                x, _ = ref.decoder_layer(x, W.layer(i, tf, fold), i, q0=n, past=past, kv_transform=kt)
            nw, head = W.final_norm(), W.lm_head()
            if fold: nw, head = torch.ones_like(nw), quantize(head * nw[None], "bf8", -1, "lm_head")
            q = position_metrics(lp, ref.softcap(ref.raw_logits(x[rows], nw, head.bfloat16()))); got[name] = q
            print(f"{name}: n {len(rows)}, KL mean {q['kl'].mean():.5f}, p95 {q['kl'].quantile(.95):.5f}, top-1 {100 * q['top1'].mean():.2f} % ({time.time() - t0:.0f} s)", flush=True)
    if len(sys.argv) > 1: torch.save(got, sys.argv[1])
