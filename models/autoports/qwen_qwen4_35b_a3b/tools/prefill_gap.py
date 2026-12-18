#!/usr/bin/env python3
"""Per-part prefill gap table: measured (tests/time_prefill.py --breakdown JSON, synchronized timers) vs each
part's own floor (tools/roofline.py --prefill, max(FPU, weights / 512 GB/s) per part, per chip).
    python tools/prefill_gap.py logs/pf_time_X.json [--len 4096]      (host only, no device)"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roofline  # noqa: E402

# measured timer names -> roofline part
MAP = {
    "hc_mix": ["attn_hc", "mlp_hc", "combine", "hc_norm", "hc_Wd", "hc_Wu", "hc_prod", "hc_combine"],
    "gdn_proj": ["gdn_proj", "gdn_post"],
    "gdn_scan": ["gdn_core"],
    "qsa_proj": ["qsa"],
    "qsa_indexer": ["qsa_indexer"],
    "qsa_attention": ["qsa_sdpa"],
    "moe_router+shared": ["moe_router_shared"],
    "moe_routed": [
        "moe_experts",
        "moe_e_kernel",
        "moe_e_weight_gather",
        "moe_e_sum",
        "moe_post",
        "moe_e_gu",
        "moe_e_act",
        "moe_e_down",
        "moe_e_upload_sparsity",
    ],
    "ple": ["ple"],
    "lm_head": ["head"],
    "(no floor) all-reduce": ["attn_allreduce", "moe_allreduce"],
    "(no floor) host": ["moe_route_host", "ple_host", "embed_host", "upload"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("measured")
    ap.add_argument("--len", type=int, default=4096)
    a = ap.parse_args()
    m = json.load(open(a.measured))
    parts = m[f"breakdown{a.len}"]["parts"]
    meas = {k: (v["s"] if isinstance(v, dict) else v) for k, v in parts.items()}
    c = roofline.cfg()
    fparts = {}
    for p0 in range(0, a.len, 4096):  # per part: max(FPU, own weight bytes / BW), summed over chunks
        for k, (tiles, fid, wbytes) in roofline.prefill_chunk_parts(c, min(4096, a.len - p0), p0).items():
            f = max(tiles * roofline.CYC[fid] / (roofline.MM_CORES * roofline.AICLK), wbytes / roofline.BW)
            fparts[k] = fparts.get(k, 0.0) + f
    fparts["moe_router+shared"] = fparts.pop("moe_router", 0) + fparts.pop("moe_shared", 0)
    used = set()
    print(f"{'part':24s} {'measured ms':>12s} {'floor ms':>9s} {'gap ms':>8s}")
    tot_m = tot_f = 0.0
    for p, names in MAP.items():
        ms = sum(meas.get(n, 0.0) for n in names) * 1e3
        used |= set(names)
        f = fparts.get(p, 0.0) * 1e3
        tot_m += ms
        tot_f += f
        print(f"{p:24s} {ms:12.1f} {f:9.2f} {ms - f:8.1f}")
    rest = sum(v for k, v in meas.items() if k not in used) * 1e3
    print(f"{'other':24s} {rest:12.1f}")
    print(f"{'total (synchronized)':24s} {tot_m + rest:12.1f} {tot_f:9.2f}")


if __name__ == "__main__":
    main()
