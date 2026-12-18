#!/usr/bin/env python3
"""One QSA layer, one-shot on the long golden, context bucket 4096 vs fine (2560): compares the indexer inputs and
the sparse mask between the two (the region both cover) and the layer output vs the golden.
Run through tools/devjob.sh: python -u tests/debug_ctx_mask.py [--layer 3]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_prefill as tp  # noqa: E402

import ttnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    a = ap.parse_args()
    gold = torch.load(os.path.join(tp.GOLD, "long2304.pt"))
    toks = gold["tokens"].tolist()
    dump = gold["dump"]
    li = a.layer
    mesh = tp.open_mesh()
    try:
        W, st, P = tp.setup(mesh, [li], head=False)
        cap = {}
        orig = P._mask_from_keys

        def hook(iq, allc, a0, Sq, Lv, ctx):
            m = orig(iq, allc, a0, Sq, Lv, ctx)
            cap["allc"] = tp.host(ttnn.to_layout(allc, ttnn.TILE_LAYOUT), mesh)[0, 0].float()
            cap["iq"] = tp.host(iq, mesh)[0].float()
            cap["mask"] = tp.host(m, mesh)[0, 0].float()
            return m

        P._mask_from_keys = hook
        res = {}
        for fine in ("1", "0"):
            os.environ["QWEN4_PF_CTX_FINE"] = fine
            ctx = {}
            P.prepare(toks, 0, 0, ctx)
            T, Tp = ctx["T"], ctx["Tp"]
            xa = dump[f"L{li}.attn_in"].float()
            xa = torch.cat([xa, xa[-1:].repeat(Tp - T, 1)])
            xa_d = ttnn.typecast(P.up(xa.reshape(1, 1, Tp, -1), ttnn.float32), ttnn.bfloat16)
            ya = P.allreduce(P.qsa(li, W.layers[li].attn, xa_d, T, 0, st.page_table[0], ctx))
            y = tp.host(ya, mesh)[0, 0, :T].float()
            ref = dump[f"L{li}.attn_out"].float()
            pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
            res[fine] = dict(cap, y=y)
            print(
                f"[fine={fine}] Tp={Tp} mask {tuple(cap['mask'].shape)} allc {tuple(cap['allc'].shape)} pcc {pcc:.5f}"
            )
        f, c = res["1"], res["0"]
        T = len(toks)
        G = T // 4
        print("allc groups [0,G) max diff", (f["allc"][:G] - c["allc"][:G]).abs().max().item())
        print("iq rows [0,T) max diff", (f["iq"][:, :T] - c["iq"][:, :T]).abs().max().item())
        L = f["mask"].shape[1]
        d = f["mask"][:T, :L] != c["mask"][:T, :L]
        print(f"mask [0,T)x[0,{L}) differing entries {int(d.sum())}; rows with a difference {int(d.any(1).sum())}")
        causal = torch.arange(L)[None, :] <= torch.arange(T)[:, None]
        print("  of which causal (key <= query)", int((d & causal).sum()))
        rows = torch.nonzero(d.any(1)).flatten()[:5].tolist()
        for r in rows:
            cols = torch.nonzero(d[r]).flatten()[:8].tolist()
            print(f"  row {r}: cols {cols} fine {f['mask'][r, cols].tolist()} coarse {c['mask'][r, cols].tolist()}")
        print("y max diff", (f["y"] - c["y"]).abs().max().item())
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
