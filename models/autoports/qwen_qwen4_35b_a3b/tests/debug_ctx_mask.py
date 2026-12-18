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


def both(t):
    return torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])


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
            c_ = P.cfg
            R = c_.idx_ratio
            wts = ctx[("idx_w", Sq)]
            sblk = ttnn.to_layout(
                ttnn.experimental.indexer_score_dsa(
                    ttnn.typecast(iq, ttnn.bfloat16),
                    ttnn.to_layout(allc, ttnn.TILE_LAYOUT),
                    wts,
                    chunk_start_idx=a0,
                    key_compression_ratio=R,
                ),
                ttnn.TILE_LAYOUT,
            )
            k_top = c_.idx_budget // R
            vals, _ = ttnn.topk(sblk, k_top, dim=-1, largest=True, sorted=True)
            sb, vv = both(sblk)[:, 0, 0], both(vals)[:, 0, 0]
            T_ = len(toks)
            for ch in range(2):
                ref = torch.topk(sb[ch, :T_], k_top, dim=-1).values
                okv = (vv[ch, :T_] == ref) | (torch.isinf(vv[ch, :T_]) & torch.isinf(ref))
                print(
                    f"  [Lv={Lv}] chip{ch}: topk vals wrong in {int((~okv).any(1).sum())} rows; "
                    f"scores chip0 vs chip{ch} max diff {(sb[0, :T_] - sb[ch, :T_]).nan_to_num(0, 0, 0).abs().max().item()}",
                    flush=True,
                )
            cap.setdefault("sb", {})[Lv] = sb
            iqh, alh = both(iq)[:, 0], both(ttnn.to_layout(allc, ttnn.TILE_LAYOUT))[:, 0, 0]
            neq = (sb[0] != sb[1]) & ~(torch.isnan(sb[0]) & torch.isnan(sb[1]))
            print(
                f"  [Lv={Lv}] exact: scores chip0 != chip1 at {int(neq.sum())} (rows<T: {int(neq[:T_].sum())}); "
                f"nan per chip {[int(torch.isnan(sb[c_]).sum()) for c_ in range(2)]}, "
                f"-inf per chip {[int(torch.isneginf(sb[c_]).sum()) for c_ in range(2)]}, "
                f"+inf per chip {[int(torch.isposinf(sb[c_]).sum()) for c_ in range(2)]}; "
                f"iq chip0 vs chip1 {int((iqh[0] != iqh[1]).sum())}, allc chip0 vs chip1 {int((alh[0] != alh[1]).sum())}",
                flush=True,
            )
            if int(neq[:T_].sum()):
                r_, c2 = torch.nonzero(neq[:T_])[0].tolist()
                print(
                    f"    first: row {r_} col {c2}: chip0 {sb[0, r_, c2].item()} chip1 {sb[1, r_, c2].item()}",
                    flush=True,
                )
            thr = ttnn.to_layout(
                P.cols(ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT), k_top - 1, k_top), ttnn.TILE_LAYOUT
            )
            thr_min = ttnn.min(vals, dim=-1, keepdim=True)
            href = vv[:, :T_, k_top - 1]
            for nm_, t_ in (("thr_rmslice", thr), ("thr_min", thr_min)):
                b_ = both(t_)[:, 0, 0, :T_, 0]
                bad = ~((b_ == href) | (torch.isinf(b_) & torch.isinf(href)))
                print(f"  [Lv={Lv}] {nm_} vs host vals[:, k-1]: wrong rows per chip {bad.sum(1).tolist()}", flush=True)
            ge = ttnn.ge(sblk, thr)
            sel2 = ttnn.repeat_interleave(ge, R, dim=3)
            tail = ttnn.ge(
                ctx[("iota", Lv)],
                P.up(
                    (torch.floor((torch.arange(a0, a0 + Sq, dtype=torch.float64) + 1) / R) * R)
                    .float()
                    .reshape(1, 1, Sq, 1),
                    ttnn.float32,
                ),
            )
            allowed = ttnn.typecast(ttnn.logical_or(ttnn.typecast(sel2, ttnn.float32), tail), ttnn.float32)
            for nm, t in (("thr", thr), ("ge", ge), ("sel2", sel2), ("tail", tail), ("allowed", allowed), ("mask", m)):
                b2 = both(t)
                d = (b2[0] != b2[1]) & ~(torch.isnan(b2[0]) & torch.isnan(b2[1]))
                print(
                    f"  [Lv={Lv}] {nm} {tuple(b2.shape)} dtype {t.dtype}: chip0 != chip1 at {int(d.sum())}", flush=True
                )
            g2 = both(ge)[:, 0, 0]
            ref_ge = (sb >= both(thr)[:, 0, 0, :, :1]).float()
            print(
                f"  [Lv={Lv}] ge vs host per chip", [int((g2[ch] != ref_ge[ch]).sum()) for ch in range(2)], flush=True
            )
            s2 = both(sel2)[:, 0, 0]
            ref_s2 = torch.repeat_interleave(g2, R, dim=-1)
            print(
                f"  [Lv={Lv}] sel2 vs host repeat_interleave(ge) per chip",
                [int((s2[ch] != ref_s2[ch]).sum()) for ch in range(2)],
                flush=True,
            )
            tl, al, mm_ = both(tail)[:, 0, 0], both(allowed)[:, 0, 0], both(m)[:, 0, 0]
            ref_al = ((s2 != 0) | (tl != 0)).float()
            print(
                f"  [Lv={Lv}] allowed vs host or(sel2, tail) per chip",
                [int((al[ch] != ref_al[ch]).sum()) for ch in range(2)],
                flush=True,
            )
            ref_m = ((1 - al) * -1.0e4).bfloat16().float()
            print(
                f"  [Lv={Lv}] mask vs host from allowed per chip",
                [int((mm_[ch] != ref_m[ch]).sum()) for ch in range(2)],
                flush=True,
            )
            sbv = sb[:, :T_]
            hthr = torch.topk(sbv[0], k_top, dim=-1).values[:, -1:]
            hsel = torch.repeat_interleave((sbv[0] >= hthr).float(), R, dim=-1)
            for ch in range(2):
                print(
                    f"  [Lv={Lv}] chip{ch} sel2 vs pure-host sel (chip0 scores), causal-relevant cols "
                    f"{int((s2[ch, :T_, :T_] != hsel[:, :T_]).sum())}",
                    flush=True,
                )
            cap["allc"] = both(ttnn.to_layout(allc, ttnn.TILE_LAYOUT))[:, 0, 0]
            cap["iq"] = both(iq)[:, 0]
            cap["mask"] = both(m)[:, 0, 0]
            return m

        P._mask_from_keys = hook
        sd = ttnn.transformer.chunked_scaled_dot_product_attention_ext

        def sdpa_hook(q, k, v, pt, **kw):
            cap["sdpa"] = (q, k, v, pt, kw)
            o = sd(q, k, v, pt, **kw)
            cap["o"] = both(o)[:, 0]
            cap["qh"] = both(q)[:, 0]
            cap["kh"] = tp.host(k, mesh).float()
            return o

        ttnn.transformer.chunked_scaled_dot_product_attention_ext = sdpa_hook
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
        print("allc groups [0,G) max diff", (f["allc"][:, :G] - c["allc"][:, :G]).abs().max().item())
        print("iq rows [0,T) max diff", (f["iq"][:, :, :T] - c["iq"][:, :, :T]).abs().max().item())
        L = f["mask"].shape[-1]
        print("mask chip0 vs chip1 (fine) differing", int((f["mask"][0] != f["mask"][1]).sum()))
        d = (f["mask"][:, :T, :L] != c["mask"][:, :T, :L]).any(0)
        print(f"mask [0,T)x[0,{L}) differing entries {int(d.sum())}; rows with a difference {int(d.any(1).sum())}")
        causal = torch.arange(L)[None, :] <= torch.arange(T)[:, None]
        print("  of which causal (key <= query)", int((d & causal).sum()))
        rows = torch.nonzero(d.any(1)).flatten()[:5].tolist()
        for r in rows:
            cols = torch.nonzero(d[r]).flatten()[:8].tolist()
            print(
                f"  row {r}: cols {cols} fine {f['mask'][:, r, cols].tolist()} coarse {c['mask'][:, r, cols].tolist()}"
            )
        print("y max diff", (f["y"] - c["y"]).abs().max().item())
        ttnn.transformer.chunked_scaled_dot_product_attention_ext = sd
        q, k, v, ptf, kwf = f["sdpa"]
        _, _, _, ptc, kwc = c["sdpa"]
        T = len(toks)

        def run(pt, kw, mask):
            kw = dict(kw, attn_mask=mask)
            return tp.host(sd(q, k, v, pt, **kw), mesh)[0, :, :T].float()

        print("q fine vs coarse", (f["qh"] - c["qh"]).abs().max().item())
        print("K cache at fine-run time vs coarse-run time", (f["kh"] - c["kh"]).abs().max().item())
        print("in-run sdpa out fine vs coarse", (f["o"][:, :, :T] - c["o"][:, :, :T]).abs().max().item())
        print(
            "in-run sdpa out: nonfinite fine/coarse",
            int((~torch.isfinite(f["o"])).sum()),
            int((~torch.isfinite(c["o"])).sum()),
        )
        sf, sc_ = f["sb"][2560], c["sb"][4096]
        print(
            "scores fine vs coarse (first 640 groups), per chip",
            [(sf[ch, :T, :640] - sc_[ch, :T, :640]).nan_to_num(0, 0, 0).abs().max().item() for ch in range(2)],
        )
        for ch in range(2):
            print(f"chip{ch} in-run sdpa fine vs coarse", (f["o"][ch, :, :T] - c["o"][ch, :, :T]).abs().max().item())
        return
        o_f = run(ptf, kwf, kwf["attn_mask"])
        o_c = run(ptc, kwc, kwc["attn_mask"])
        mf = f["mask"]
        mpad = torch.cat([mf, torch.full((mf.shape[0], 4096 - mf.shape[1]), -1.0e4)], 1)
        o_cp = run(
            ptc,
            kwc,
            ttnn.from_torch(
                mpad.reshape(1, 1, *mpad.shape).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
        )
        o_cn = run(ptc, kwc, None)
        o_fn = run(ptf, kwf, None)
        print("sdpa fine vs coarse (own masks)", (o_f - o_c).abs().max().item())
        print(
            "replay vs in-run: fine",
            (o_f - f["o"][:, :T]).abs().max().item(),
            "coarse",
            (o_c - c["o"][:, :T]).abs().max().item(),
        )
        print("sdpa fine vs coarse pt + fine mask padded NEG", (o_f - o_cp).abs().max().item())
        print("sdpa no mask: fine pt vs coarse pt", (o_fn - o_cn).abs().max().item())
        print("pt fine", tp.host(ptf, mesh).flatten().tolist())
        print("pt coarse", tp.host(ptc, mesh).flatten().tolist())
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
