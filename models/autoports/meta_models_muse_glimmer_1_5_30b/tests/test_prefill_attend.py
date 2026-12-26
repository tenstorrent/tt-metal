"""Attention of one global layer at late starts: time of the stage per half-chunk (256 tokens), by ablation. Usage: START[,START..] [VARIANT..]
The KV contents do not matter for the time (zeros). VARIANT = NAME:DBG:EXP, DBG as in compute.cpp, EXP 1: the cubic exp."""
import os, sys
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

VARIANTS = "full:0:0 cubic:0:1 no_exp:32:0 no_exp_scores:96:0 no_exp_values_sums:416:0 no_exp_scores_values_sums:480:0 receive_only:512:0"
starts = [int(x) for x in sys.argv[1].split(",")]
ck, mesh, l = L.Checkpoint(), open_mesh(), 3
try:
    N = max(starts) + 512
    w = {l: {k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"}}
    kv, emb, table = {l: KV.allocate(mesh, N // 1024 * 8 + 8)}, D.embed_tensors(mesh, ck), np.random.default_rng(0).permutation(N // 1024 * 8 + 8)
    for v in sys.argv[2:] or VARIANTS.split():
        name, dbg, ex = v.split(":")
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=N, fid={"DBG": int(dbg), "EXP": int(ex)})
        prog = pf.build(P.Plan(2, 2), prof=True)
        for s in starts:
            for _ in range(2):
                pf.run(prog, [(np.arange(512) + 1000, s, table)]); ttnn.synchronize_device(mesh)
            d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[0]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
            d = d[d[:, 16] > 0]; n = int(d[0, 16]); t = d[:, 256 : 256 + 2 * n].reshape(-1, n, 2)
            at = [i for i in range(n) if int(t[0, i, 0]) == 5]
            us = [((t[:, i, 1] - t[:, i - 1, 1]).float().median() / 1350).item() for i in at]
            blocks = s // 128
            print(f"ATTEND {name} start {s}: {us[0]:.0f} {us[1]:.0f} us per half; {us[0] / max(blocks, 1) * 1e3:.0f} ns and {us[0] / max(blocks, 1) * 1350:.0f} cycles per block, {us[0] / max(blocks, 1) * 1350 * 3 / 2:.0f} cycles per core's block and tile row", flush=True)
finally:
    close_mesh(mesh)
