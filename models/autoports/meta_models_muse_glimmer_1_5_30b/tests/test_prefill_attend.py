"""Attention of one global layer at late starts: time of the stage per half-chunk (256 tokens), by ablation. Usage: START[,START..] [VARIANT..]
The KV contents do not matter for the time (zeros). VARIANT = NAME:DBG:EXP[:KV_HALF[:R[:SCT[:CHAIN]]]], DBG as in compute.cpp, EXP 1: the short form of the exp, 2: the same in SFPLOADMACROs, same bits; KV_HALF: half the KV ring, blocks; R: tile rows per core; SCT: score tiles per DEST section; CHAIN: most KV blocks per multicast chain."""
import os, sys
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

VARIANTS = "full:0:1 exact_exp:0:0 ring4:0:1:2 no_exp:32:1 no_exp_scores:96:1 no_exp_values_sums:416:1 receive_only:512:1 compute_only:1024:1"
starts = [int(x) for x in sys.argv[1].split(",")]
ck, mesh, l = L.Checkpoint(), open_mesh(), 3
try:
    N = max(starts) + 512
    w = {l: {k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"}}
    kv, emb, table = {l: KV.allocate(mesh, N // 1024 * 8 + 8)}, D.embed_tensors(mesh, ck), np.random.default_rng(0).permutation(N // 1024 * 8 + 8)
    for v in sys.argv[2:] or VARIANTS.split():
        v = v.split(":")
        name, dbg, ex, half, R, sct, chain = v + ["1", "3", "2", "2", "1"][len(v) - 2 :]
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=N, fid={"DBG": int(dbg), "EXP": int(ex), "SCT": int(sct), "CHAIN": int(chain)})
        plan = P.Plan(int(R), 4 // int(R), kv_half=int(half), **({"in_slots": 2} if R == "4" else {}))
        prog = pf.build(plan, prof=True)
        for s in starts:
            for _ in range(2):
                pf.run(prog, [(np.arange(512) + 1000, s, table)]); ttnn.synchronize_device(mesh)
            d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[0]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
            d = d[d[:, 16] > 0]; n = int(d[0, 16]); t = d[:, 256 : 256 + 2 * n].reshape(-1, n, 2)
            t[:, :, 1] = (t[:, :, 1] - t[:, :1, 1]) & 0xFFFFFFFF  # the stamps are the low words of the cycle counter
            at = [i for i in range(n) if int(t[0, i, 0]) == 5]
            us = [((t[:, i, 1] - t[:, i - 1, 1]).float().median() / 1350).item() for i in at]
            blocks = s // 128
            us = [sum(us) / 2] * 2 if R == "2" else [us[0] / 2] * 2  # per 256 tokens
            print(f"ATTEND {name} R {R} start {s}: {us[0]:.0f} us per 256 tokens; {us[0] / max(blocks, 1) * 1e3:.0f} ns and {us[0] / max(blocks, 1) * 1350:.0f} cycles per block, {us[0] / max(blocks, 1) * 1350 * 3 / 2:.0f} cycles per core's block and tile row; layer {((t[:, -2, 1] - t[:, 1, 1]).float().median() / 1350).item():.0f} us, weight slots {plan.w_slots}", flush=True)
finally:
    close_mesh(mesh)
