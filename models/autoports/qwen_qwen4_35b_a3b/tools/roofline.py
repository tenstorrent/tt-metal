# SPDX-License-Identifier: Apache-2.0
"""Decode DRAM floor per chip (p300, TP=2) and prefill FPU floor.

Decode floor = bytes each chip must move per step / 512 GB/s. Counted per chip under the real sharding:
dense weights at their stored dtype (bfp8 = 1088 B per 32x32 tile, bf16 2048), the routed experts the batch
touches (expected union under uniform routing unless --experts gives a measured count), the shared expert, the
LM head, GDN state read + write, QSA KV + indexer reads at the context.
Usage: python tools/roofline.py [--measured-ms B:CTX:MS ...]
       python tools/roofline.py --prefill [--measured-s L:S ...] [--json]

Prefill floor per chip (busiest chip; both chips do the same work under TP=2) for a prompt of L tokens processed in
chunks of `--chunk` tokens: FPU floor = sum over parts of tile matmuls x FPU cycles per tile at the fidelity the
prefill uses / (110 matmul cores x AICLK); per chunk the floor is max(FPU, weight bytes read per chunk / 512 GB/s).
Parts (per chip): HC mixes (replicated, 2/layer + final on the last row), GDN qkvzab + out projections (TP split),
GDN chunked delta rule (c = 32, per local head), QSA q|gate|k|v|indexer + out projections, QSA indexer scores
(4 heads x 128 vs the compressed keys L/4, causal, replicated), sparse attention (8 local q heads, each query attends
min(p+1, 2048 + 3) keys: dense causal below 2048, top-512 groups x 4 above), MoE router (bf16, HiFi4), shared expert,
routed experts (T x top-8 rows; a row tile with < 32 rows costs max(rows, 8)/32), PLE projections (layer 1), LM
head on the last row. Fidelity: projections HiFi3 (bf16 x bfp8, tt/prefill.py), router / SDPA / GDN scan HiFi4.
AICLK 1343 MHz (UMD "AICLK settled at 1343 MHz" at every device open; hardware.md: read it from the device).
"""
import argparse
import json
import os

BFP8 = 1088 / 1024  # bytes per element
BF16 = 2.0
HERE = os.path.dirname(os.path.abspath(__file__))
BW = 512e9


def cfg():
    import sys

    sys.path.insert(0, os.path.join(HERE, "..", "reference"))
    from qwen4_ref import DEFAULT_CKPT, Cfg

    tc = json.load(open(os.path.join(DEFAULT_CKPT, "config.json")))
    tc = tc.get("text_config", tc)
    return Cfg.from_hf_text_config(tc)


def parts(c, B, ctx, experts_touched=None):
    """Bytes per chip per decode step, by part."""
    H = c.hidden
    hc_w = (c.hc * H * 288 + c.hc_lowrank * c.hc * H) * BFP8  # one HC mix (replicated)
    ngdn = sum(t == "linear_attention" for t in c.layer_types)
    nqsa = c.n_layers - ngdn
    p = {}
    p["hc_mix (2/layer + final)"] = (2 * c.n_layers + 1) * hc_w
    gdn_cols = (2 * c.lk_heads * c.lk_dim + 2 * c.lv_heads * c.lv_dim + 2 * c.lv_heads) // 2
    p["gdn proj+out"] = ngdn * (H * gdn_cols + (c.lv_heads * c.lv_dim // 2) * H) * BFP8
    p["gdn state r+w"] = ngdn * B * (c.lv_heads // 2) * c.lk_dim * c.lv_dim * 4 * 2
    qsa_cols = (c.n_heads // 2) * 2 * c.head_dim + 2 * c.head_dim + c.idx_heads * c.idx_dim + c.idx_dim
    p["qsa proj+out"] = nqsa * (H * qsa_cols + (c.n_heads // 2) * c.head_dim * H) * BFP8
    attended = min(ctx, c.idx_budget + c.idx_ratio)
    kv = attended * 2 * c.head_dim * BF16  # 1 local kv head, K + V
    idx = (ctx // c.idx_ratio) * c.idx_dim * BF16 if ctx > c.idx_budget else 0
    p["qsa kv+indexer"] = nqsa * B * (kv + idx)
    p["router+shared"] = c.n_layers * (H * 288 * BF16 + (H * c.shared_inter + (c.shared_inter // 2) * H) * BFP8 / 1)
    per_exp = (H * c.moe_inter + (c.moe_inter // 2) * H) * BFP8  # per chip: gate+up local 256 each, down 256 rows
    if experts_touched is None:
        experts_touched = c.n_experts * (1 - (1 - c.topk / c.n_experts) ** B)
    p["routed experts"] = c.n_layers * experts_touched * per_exp
    p["ple (split)"] = len(c.ple_layers) * (c.ple_embed_dim * (c.hc * H + H)) * BFP8 / 2
    p["lm head"] = H * (c.vocab_size // 2) * BFP8
    return p, experts_touched


def resident(c):
    """Weight bytes resident per chip."""
    H = c.hidden
    per_exp = (H * c.moe_inter + (c.moe_inter // 2) * H) * BFP8
    p, _ = parts(c, 1, 1)
    dense = sum(v for k, v in p.items() if k not in ("gdn state r+w", "qsa kv+indexer", "routed experts"))
    return dense + c.n_layers * c.n_experts * per_exp


# ---------------------------------------------------------------------------------------------------------------
# Prefill FPU floor
# ---------------------------------------------------------------------------------------------------------------
AICLK = 1.343e9
MM_CORES = 110
CYC = {"LoFi": 16, "HiFi2": 32, "HiFi3": 48, "HiFi4": 64}


def _t(m, k, n):
    """tile matmuls of an [m, k] x [k, n] matmul (m may be fractional rows/32 down to 8 rows)."""
    return (m / 32) * (k / 32) * (n / 32)


def prefill_chunk_parts(c, T, p0, proj_fid="HiFi3"):
    """{part: (tile_matmuls, fidelity, weight_bytes)} per chip for one chunk of T tokens at positions p0..p0+T-1."""
    H = c.hidden
    ngdn = sum(t == "linear_attention" for t in c.layer_types)
    nqsa = c.n_layers - ngdn
    Tp = -(-T // 32) * 32
    P = {}
    hc_t = _t(Tp, c.hc * H, 288) + _t(Tp, c.hc_lowrank, c.hc * H)
    hc_w = (c.hc * H * 288 + c.hc_lowrank * c.hc * H) * BFP8
    P["hc_mix"] = (
        2 * c.n_layers * hc_t + _t(32, c.hc * H, 288) + _t(32, c.hc_lowrank, c.hc * H),
        proj_fid,
        (2 * c.n_layers + 1) * hc_w,
    )
    gcols = (2 * c.lk_heads * c.lk_dim + 2 * c.lv_heads * c.lv_dim + 2 * c.lv_heads) // 2
    vd = c.lv_heads * c.lv_dim // 2
    P["gdn_proj"] = (ngdn * (_t(Tp, H, gcols) + _t(Tp, vd, H)), proj_fid, ngdn * (H * gcols + vd * H) * BFP8)
    # chunked delta rule, chunk 32, per chip: 8 k heads (KK^T, QK^T), 16 v heads (W, U, W.S, Q.S, A.V', K^T.V')
    ch = Tp / 32
    dk, dv = c.lk_dim, c.lv_dim
    per_k = 2 * _t(32, dk, 32)
    per_v = _t(32, 32, dk) + _t(32, 32, dv) + _t(32, dk, dv) + _t(32, dk, dv) + _t(32, 32, dv) + _t(dk, 32, dv)
    P["gdn_scan"] = (ngdn * ch * (c.lk_heads // 2 * per_k + c.lv_heads // 2 * per_v), "HiFi4", 0)
    nq = c.n_heads // 2
    qcols = nq * 2 * c.head_dim + 2 * c.head_dim + c.idx_heads * c.idx_dim + c.idx_dim
    P["qsa_proj"] = (
        nqsa * (_t(Tp, H, qcols) + _t(Tp, nq * c.head_dim, H)),
        proj_fid,
        nqsa * (H * qcols + nq * c.head_dim * H) * BFP8,
    )
    # indexer: per query row tile, causal over compressed keys (positions / ratio), 4 heads x 128
    idx_t = 0.0
    att_t = 0.0
    for r0 in range(p0, p0 + Tp, 32):
        ncomp = (r0 + 32) / c.idx_ratio
        idx_t += c.idx_heads * _t(32, c.idx_dim, -(-ncomp // 32) * 32)
        keys = min(r0 + 32, c.idx_budget + c.idx_ratio)
        keys = -(-keys // 32) * 32
        att_t += nq * (_t(32, c.head_dim, keys) + _t(32, keys, c.head_dim))
    P["qsa_indexer"] = (nqsa * idx_t, "HiFi4", 0)
    P["qsa_attention"] = (nqsa * att_t, "HiFi4", 0)
    P["moe_router"] = (c.n_layers * _t(Tp, H, 288), "HiFi4", c.n_layers * H * 288 * BF16)
    Is = c.shared_inter // 2
    P["moe_shared"] = (
        c.n_layers * (_t(Tp, H, 2 * Is) + _t(Tp, Is, H)),
        proj_fid,
        c.n_layers * (H * 2 * Is + Is * H) * BFP8,
    )
    Ie = c.moe_inter // 2
    touched = c.n_experts * (1 - (1 - c.topk / c.n_experts) ** T)
    rows = T * c.topk / touched  # rows per touched expert
    eff_rows = touched * max(rows, 8)  # sub-8-row tiles cost as 8 rows
    P["moe_routed"] = (
        c.n_layers * (_t(eff_rows, H, 2 * Ie) + _t(eff_rows, Ie, H)),
        proj_fid,
        c.n_layers * touched * (H * 2 * Ie + Ie * H) * BFP8,
    )
    npl = len(c.ple_layers)
    P["ple"] = (
        npl * (_t(Tp, c.ple_embed_dim, c.hc * H) + _t(Tp, c.ple_embed_dim, H)),
        proj_fid,
        npl * c.ple_embed_dim * (c.hc * H + H) * BFP8,
    )
    P["lm_head"] = (_t(32, H, c.vocab_size // 2), proj_fid, H * (c.vocab_size // 2) * BFP8)
    return P


def prefill_floor(c, L, chunk=4096, proj_fid="HiFi3"):
    """(floor_s, per-part FPU seconds summed over chunks, per-chunk details)."""
    tot = 0.0
    parts = {}
    chunks = []
    for p0 in range(0, L, chunk):
        T = min(chunk, L - p0)
        P = prefill_chunk_parts(c, T, p0, proj_fid)
        if p0 + chunk < L:  # LM head only on the last chunk
            P.pop("lm_head")
        fpu = 0.0
        wb = 0.0
        for k, (tiles, fid, wbytes) in P.items():
            s = tiles * CYC[fid] / (MM_CORES * AICLK)
            parts[k] = parts.get(k, 0.0) + s
            fpu += s
            wb += wbytes
        dram = wb / BW
        tot += max(fpu, dram)
        chunks.append(dict(p0=p0, T=T, fpu_s=fpu, dram_s=dram))
    return tot, parts, chunks


def kv_bytes_per_token(c):
    """Per chip: K + V of the local kv head, raw indexer key (replicated), compressed key (16 of 32 TILE rows)."""
    nqsa = sum(t != "linear_attention" for t in c.layer_types)
    return nqsa * (2 * c.head_dim * BF16 + c.idx_dim * BF16 + 2 * c.idx_dim * BF16 / c.idx_ratio)


def main_prefill(a, c):
    meas = {}
    for m in a.measured_s:
        L, s = m.split(":")
        meas[int(L)] = float(s)
    out = {}
    for L in (128, 4096, 32768, 1048576):
        fl, parts, chunks = prefill_floor(c, L, a.chunk)
        out[L] = dict(
            floor_s=fl,
            parts=parts,
            fpu_s=sum(ch["fpu_s"] for ch in chunks),
            dram_s=sum(ch["dram_s"] for ch in chunks),
            kv_gib=L * kv_bytes_per_token(c) / 2**30,
        )
        if L in meas:
            out[L]["measured_s"] = meas[L]
            out[L]["fpu_util"] = fl / meas[L]
    if a.json:
        print(json.dumps({str(k): v for k, v in out.items()}))
        return
    print(f"prefill floor per chip: {MM_CORES} cores x {AICLK/1e9:.3f} GHz, chunk {a.chunk}")
    for L, r in out.items():
        line = (
            f"L={L:8d}: floor {r['floor_s']*1e3:10.1f} ms (FPU {r['fpu_s']*1e3:9.1f} ms, weights/chunk "
            f"{r['dram_s']*1e3:7.1f} ms)  KV {r['kv_gib']:.2f} GiB/chip  {L/r['floor_s']:9.0f} tok/s"
        )
        if "measured_s" in r:
            line += f" | measured {r['measured_s']:.3f} s util {r['fpu_util']:.3f}"
        print(line)
        if L in (4096, 32768):
            for k, v in sorted(r["parts"].items(), key=lambda kv: -kv[1]):
                print(f"    {k:16s} {v*1e3:9.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", action="store_true", help="prefill FPU floor per length")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--measured-s", nargs="*", default=[], help="L:S (prefill)")
    ap.add_argument("--measured-ms", nargs="*", default=[], help="B:CTX:MS")
    ap.add_argument("--experts", type=float, default=None, help="measured experts touched per layer")
    ap.add_argument("--json", action="store_true", help='print {"B:ctx": floor_ms} only')
    a = ap.parse_args()
    c = cfg()
    if a.prefill:
        return main_prefill(a, c)
    if a.json:
        out = {}
        for B in (1, 32):
            for ctx in (4096, 32768, 1048576):
                p, _ = parts(c, B, ctx, a.experts)
                out[f"{B}:{ctx}"] = sum(p.values()) / BW * 1e3
        print(json.dumps(out))
        return
    meas = {}
    for m in a.measured_ms:
        b, ctx, ms = m.split(":")
        meas[(int(b), int(ctx))] = float(ms)
    print(f"resident weights per chip: {resident(c)/1e9:.2f} GB")
    for B in (1, 32):
        for ctx in (4096, 32768, 1048576):
            p, et = parts(c, B, ctx, a.experts)
            tot = sum(p.values())
            fl = tot / BW * 1e3
            line = f"B={B:2d} ctx={ctx:8d}: {tot/1e9:6.3f} GB/chip/step -> floor {fl:6.3f} ms (experts/layer {et:.0f})"
            if (B, ctx) in meas:
                line += f" | measured {meas[(B, ctx)]:.3f} ms util {fl/meas[(B, ctx)]:.3f}"
            print(line)
            if ctx == 32768:
                for k, v in p.items():
                    print(f"    {k:26s} {v/1e6:9.1f} MB  {v/BW*1e6:8.1f} us")


if __name__ == "__main__":
    main()
