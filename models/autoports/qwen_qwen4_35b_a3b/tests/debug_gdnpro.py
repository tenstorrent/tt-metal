#!/usr/bin/env python3
"""GDN prologue program (QWEN4_PF_GDNPRO) vs the ttnn chain on layer 0's real input: max |diff| of beta, g and the
scan output o (and the layer output). Run through tools/devjob.sh: python -u tests/debug_gdnpro.py [--t 300]"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import PrefillConvX, PrefillGdnPro, Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=300)
    a = ap.parse_args()
    toks = torch.load(GOLD)["tokens"].tolist()[: a.t]
    md = open_q4_mesh()
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    try:
        W = Qwen4Weights(md)
        W.load_all(verbose=False)
        st = Qwen4State(md, W.cfg, num_blocks=40, max_blocks_per_user=16)
        st.page_table[0] = np.arange(16)
        P = Qwen4Prefill(md, W, st)
        c = W.cfg
        nq, nv = c.lk_heads // 2 * c.lk_dim // 32, c.lv_heads // 2 * c.lv_dim // 32
        pro = PrefillGdnPro(md, nq, nv, c.lv_heads // 2, 2 * nq + 2 * nv)
        P._cx = P.convx or PrefillConvX(md)
        li = next(i for i, lw in W.layers.items() if lw.kind == "gdn")
        out = {}
        for mode in ("ttnn", "pro"):
            P.gdnpro = pro if mode == "pro" else None
            ctx = {}
            h = P.prepare(toks, 0, 0, ctx)
            for j in range(li):
                h = P.layer(j, h, ctx)
            P.dbg = {}
            dbg = {}
            y = P.layer(li, h, ctx, dbg)
            out[mode] = {k: host(P.dbg[k]) for k in ("gdn_g", "gdn_beta", "gdn_o")}
            out[mode]["attn_out"] = host(dbg["attn_out"])
            if mode == "ttnn":
                yh = host(P.dbg["gdn_y"])[0, 0]
                at = W.layers[li].attn
                dtb = host(at["dt_bias"])[0, :16].double()
                nega = host(at["neg_A"])[0, :16].double()
                ba = (2 * nq + 2 * nv) * 32
                aa = yh[:, ba + 16 : ba + 32].double()
                g_host = (torch.nn.functional.softplus(aa + dtb, beta=1.0, threshold=20.0) * nega).float()
            out[mode]["layer_out"] = host(y)
            P.dbg = None
        T = a.t
        for mode in ("ttnn", "pro"):
            gm = out[mode]["gdn_g"].reshape(-1, 16)[:T]
            d = (gm - g_host[:T]).abs()
            print(f"[gdnpro] {mode} g vs host fp64 from y: max |diff| {d.max().item():.3e}", flush=True)
        for k in out["ttnn"]:
            x, z = out["ttnn"][k], out["pro"][k]
            if k in ("gdn_g", "gdn_beta"):
                x, z = x.reshape(-1, x.shape[-1])[:T], z.reshape(-1, z.shape[-1])[:T]
            d = (x - z).abs()
            print(
                f"[gdnpro] L{li} {k} {tuple(x.shape)}: max |diff| {d.max().item():.3e} (max |ref| {x.abs().max().item():.3e}), "
                f"identical {bool((d == 0).all())}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
