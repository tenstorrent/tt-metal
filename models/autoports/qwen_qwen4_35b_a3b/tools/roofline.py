# SPDX-License-Identifier: Apache-2.0
"""Decode DRAM floor per chip (p300, TP=2) and prefill FPU floor.

Decode floor = bytes each chip must move per step / 512 GB/s. Counted per chip under the real sharding:
dense weights at their stored dtype (bfp8 = 1088 B per 32x32 tile, bf16 2048), the routed experts the batch
touches (expected union under uniform routing unless --experts gives a measured count), the shared expert, the
LM head, GDN state read + write, QSA KV + indexer reads at the context.
Usage: python tools/roofline.py [--measured-ms B:CTX:MS ...]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured-ms", nargs="*", default=[], help="B:CTX:MS")
    ap.add_argument("--experts", type=float, default=None, help="measured experts touched per layer")
    ap.add_argument("--json", action="store_true", help='print {"B:ctx": floor_ms} only')
    a = ap.parse_args()
    c = cfg()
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
