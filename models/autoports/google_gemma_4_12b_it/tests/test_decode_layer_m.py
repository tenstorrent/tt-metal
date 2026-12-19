# SPDX-License-Identifier: Apache-2.0
"""M-core engine of the fused decode layer vs an fp32 host reference on the real layer weights.

Attention output and x come from DRAM (random); checks q/k/v, x_next and xn_next. Run through scripts/devjob.sh.
  python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_layer_m --layers 0 5
"""
import argparse
import os
import time

import torch

import ttnn

from ..tt.decode_layer import NSL, DecodeLayerM, MBuffers
from ..tt.l1cfg import device_kwargs

TH = int(os.environ.get("GEMMA4_TH", "16"))
ACT_TILE = ttnn.Tile([TH, 32])
from ..tt.weights import Checkpoint, Gemma4Config, Gemma4Weights, layer_host_weights


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def retile(t16, th, ntiles):
    """L1 contents read back through a [16,32]-tiled view -> the first ntiles [th,32] tiles, as [th, ntiles*32]."""
    vals = []
    for k in range(t16.shape[1] // 32):
        blk = t16[:16, 32 * k : 32 * k + 32]
        vals.append(torch.cat([blk[:, :16].reshape(-1), blk[:, 16:].reshape(-1)]))
    raw = torch.cat(vals)
    out = torch.zeros(th, ntiles * 32)
    for k in range(ntiles):
        c = raw[k * th * 32 : (k + 1) * th * 32]
        out[:, 32 * k : 32 * k + 16] = c[: th * 16].reshape(th, 16)
        out[:, 32 * k + 16 : 32 * k + 32] = c[th * 16 :].reshape(th, 16)
    return out


def unpermute_hidden(xn_owner_major):
    """[TH, 16*8*32] owner-major -> [TH, 3840] logical."""
    out = torch.zeros(TH, 3840)
    for n in range(120):
        b, jj = n % 8, n // 8
        h = 1 if jj >= NSL else 0
        slot = (2 * b + h) * NSL + (jj - h * NSL)
        out[:, n * 32 : (n + 1) * 32] = xn_owner_major[:, slot * 32 : (slot + 1) * 32]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 5])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lmhead", action="store_true", help="after the last layer, run the LM head on its xn_next")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    cfg = Gemma4Config.from_snapshot()
    dev = ttnn.open_device(device_id=0, **device_kwargs())
    try:
        W = Gemma4Weights(dev, cfg, n_layers=max(args.layers) + 1, load_lm_head=args.lmhead)
        ck = Checkpoint()
        bufs = MBuffers.create(dev)
        eng = DecodeLayerM(dev, cfg, bufs)
        ok = True
        for li in args.layers:
            L = W.layers[li]
            hw = layer_host_weights(ck, cfg, li)
            full = cfg.is_full(li)
            n_attn_cols = 8192 if full else 4096
            x = torch.randn(TH, 3840) * 3.0
            attn = torch.randn(TH, n_attn_cols)
            # device inputs (bf16-rounded, so the reference uses the same inputs)
            x = x.bfloat16().float()
            attn = attn.bfloat16().float()
            tt = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ACT_TILE, device=dev)
            x_d, attn_d = tt(x), tt(attn)
            wv = eng.wv_tensor(L["post_attn"], L["post_ff"])
            qkv_cols = (8192 + 512) if full else (4096 + 2048 + 2048)
            dbg = tt(torch.zeros(TH, qkv_cols + (384 + 480) * 32))
            dbg_parts = ttnn.from_torch(
                torch.zeros(TH, 96 * 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, tile=ACT_TILE, device=dev
            )
            ts_t = ttnn.from_torch(
                torch.zeros(16, 512, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
            )
            kern, cbs, sems = eng.build(
                L,
                li,
                wv,
                x_from_dram=True,
                x_dram=x_d,
                attn_from_dram=True,
                attn_dram=attn_d,
                qkv_out=2,
                dbg=dbg,
                x_dbg=True,
                qkv_cols=qkv_cols,
                dbg_parts=dbg_parts,
                ts=ts_t,
            )
            pd = ttnn.ProgramDescriptor(kernels=kern, cbs=cbs, semaphores=sems)
            t0 = time.time()
            ttnn.generic_op([x_d, dbg], pd)
            ttnn.synchronize_device(dev)
            print(f"layer {li}: first run (incl. compile) {time.time() - t0:.1f}s", flush=True)

            # reference (fp32, folded weights; eps from config)
            eps = cfg.eps
            xn = rms(x, eps)
            q, k = xn @ hw["wq"], xn @ hw["wk"]
            v = xn @ hw["wv"] if not full else None
            o = attn @ hw["wo"]
            h = x + rms(o, eps) * hw["post_attn"]
            hn = rms(h, eps)
            act = torch.nn.functional.gelu(hn @ hw["wg"], approximate="tanh") * (hn @ hw["wu"])
            y = act @ hw["wd"]
            xnext = (h + rms(y, eps) * hw["post_ff"]) * hw["scalar"]
            xn_next = rms(xnext, eps)

            d = ttnn.to_torch(dbg).float()
            pairs = {}
            pairs["q"] = (d[:, : q.shape[1]], q)
            pairs["k"] = (d[:, q.shape[1] : q.shape[1] + k.shape[1]], k)
            if v is not None:
                pairs["v"] = (d[:, q.shape[1] + k.shape[1] : qkv_cols], v)
            xd = d[:, qkv_cols : qkv_cols + 3840]
            pairs["h"] = (d[:, qkv_cols + 128 * 32 : qkv_cols + 128 * 32 + 3840], h)
            pairs["y"] = (d[:, qkv_cols + 256 * 32 : qkv_cols + 256 * 32 + 3840], y)
            pairs["act"] = (d[:, qkv_cols + 384 * 32 : qkv_cols + 384 * 32 + 15360], act)
            pairs["x_next"] = (xd, xnext)
            xb = retile(ttnn.to_torch(bufs.xn).float()[:16], TH, 128)
            xnd = unpermute_hidden(xb)
            pairs["xn_next"] = (xnd, xn_next)
            res = {k_: pcc(a_, b_) for k_, (a_, b_) in pairs.items()}
            gains = {k_: ((a_ * b_).sum() / (b_ * b_).sum()).item() for k_, (a_, b_) in pairs.items()}
            rel = (xd - xnext).abs().max() / xnext.abs().max()
            print(
                f"layer {li} ({'full' if full else 'sliding'}): "
                + " ".join(f"{k}={v:.5f}" for k, v in res.items())
                + f" x_next max-rel={rel:.4f}"
                + " | gain "
                + " ".join(f"{k_}={v_:.4f}" for k_, v_ in gains.items()),
                flush=True,
            )
            torch.save(
                {
                    "parts": ttnn.to_torch(dbg_parts).float(),
                    "d": d,
                    "x": x,
                    "attn": attn,
                    "qkv_cols": qkv_cols,
                    "layer": li,
                },
                f"/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/mdump_l{li}.pt",
            )
            if min(res.values()) < 0.999:
                ok = False
                hd = d[:, qkv_cols + 128 * 32 : qkv_cols + 128 * 32 + 3840]
                dh, rh = (hd - x), (h - x)
                bad = []
                for n in range(120):
                    sl = slice(32 * n, 32 * n + 32)
                    e = ((dh[:, sl] - rh[:, sl]).norm() / rh[:, sl].norm()).item()
                    if e > 0.02:
                        bad.append((n, n % 8, n // 8, round(e, 3)))
                print(f"  h-x bad tiles (n, bank, jj, rel): {bad[:40]} (count {len(bad)})")
                print(
                    "  h-x rel err by row:",
                    [round(((dh[r] - rh[r]).norm() / rh[r].norm()).item(), 3) for r in range(TH)],
                )
                w = hw["post_attn"]
                print(
                    f"  post_attn |w| max {w.abs().max():.2f} mean {w.abs().mean():.3f}; |x| {x.abs().max():.1f};"
                    f" |rms(o)*w| max {rh.abs().max():.2f}; |h| max {h.abs().max():.2f}"
                )
                # per-stage localisation
                print("  q rows pcc:", [round(pcc(d[r, : q.shape[1]], q[r]), 4) for r in range(4)])
            # timing (no trace; includes enqueue)
            for _ in range(3):
                ttnn.generic_op([x_d, dbg], pd)
            ttnn.synchronize_device(dev)
            t0 = time.time()
            for _ in range(args.iters):
                ttnn.generic_op([x_d, dbg], pd)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / args.iters
            T = ttnn.to_torch(ts_t).to(torch.int64) & 0xFFFFFFFF
            torch.save(T, f"/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/ts_l{li}.pt")
            t0c = T[:, 0].min()
            rel_ = lambda col: ((T[:, col] - t0c) % (1 << 32)).tolist()
            print(f"  ts reader (owner 0): {[rel_(c)[0] for c in range(0, 8)]} drain {rel_(15)[0]}")
            for o_ in (0, 1):
                print(f"  ts writer owner {o_}: {[rel_(c)[o_] for c in range(31, 31 + 24)]}")
            nbytes = sum(hw[k].numel() for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd") if k in hw) * 1.0625
            print(
                f"layer {li}: {dt * 1e6:.0f} us/run (untraced), weights {nbytes / 1e6:.1f} MB -> {nbytes / dt / 1e9:.0f} GB/s",
                flush=True,
            )
        if args.lmhead:
            logits = ttnn.from_torch(
                torch.zeros(TH, 262144), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ACT_TILE, device=dev
            )
            kern, cbs, sems = eng.build_lmhead(W.lm_head, logits)
            pd = ttnn.ProgramDescriptor(kernels=kern, cbs=cbs, semaphores=sems)
            xin = unpermute_hidden(retile(ttnn.to_torch(bufs.xn).float()[:16], TH, 128))
            ttnn.generic_op([logits, logits], pd)
            ttnn.synchronize_device(dev)
            emb = ck.get("embed_tokens.weight").float()
            ref = xin @ (emb * W.final_norm[None, :]).T
            del emb
            ref = 30.0 * torch.tanh(ref / 30.0)
            got = ttnn.to_torch(logits).float()
            p_ = pcc(got, ref)
            top_agree = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
            print(f"lm_head: pcc={p_:.5f} top1-agree={top_agree:.3f} max|ref|={ref.abs().max():.2f}", flush=True)
            if p_ < 0.999:
                ok = False
            for _ in range(2):
                ttnn.generic_op([logits, logits], pd)
            ttnn.synchronize_device(dev)
            t0 = time.time()
            for _ in range(args.iters):
                ttnn.generic_op([logits, logits], pd)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / args.iters
            nb = 262144 * 3840 * 1.0625
            print(f"lm_head: {dt * 1e6:.0f} us/run (untraced) -> {nb / dt / 1e9:.0f} GB/s", flush=True)
        print("PASS" if ok else "FAIL")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
