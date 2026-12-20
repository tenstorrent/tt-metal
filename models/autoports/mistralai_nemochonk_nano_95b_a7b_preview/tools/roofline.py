"""Decode DRAM floor and prefill FPU floor for NemoChonk-Nano on QB2 (1x4, TP=4).

Byte counts come from the checkpoint's tensor shapes (consolidated.safetensors.index.json + headers) and the
dtype each weight is stored in on device (DTYPES below; keep in sync with tt/weights.py).

  python roofline.py decode --batch 1 --ctx 32768 [--ms 7.5] [--routes routes.npy]
  python roofline.py prefill --len 4096 [--s 1.2]
"""
import argparse
import json
import math
import os
import re
import struct

CKPT = os.environ.get(
    "NEMOCHONK_CKPT",
    "/home/ttuser/bringup-nemochonk-claude/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "734979ee6f2e51b194a223139ce58b00f7a6dde2",
)
CHIPS = 4
DRAM_BW = 512e9  # nominal per chip
BYTES = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024, "fp32": 4.0}

# device dtype per weight class (decode path)
DTYPES = {
    "gdp_proj": "bfp8",
    "gdp_wo": "bfp8",
    "mqa_proj": "bfp8",
    "indexer": "bf16",
    "dense_ffn": "bfp8",
    "shared_expert": "bfp8",
    "latent_proj": "bf16",
    "gate": "bf16",
    "experts": "bfp8",
    "lm_head": "bfp8",
}


def shapes():
    idx = json.load(open(os.path.join(CKPT, "consolidated.safetensors.index.json")))["weight_map"]
    out = {}
    for f in sorted(set(idx.values())):
        with open(os.path.join(CKPT, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                out[k] = (v["dtype"], v["shape"])
    return out


def classify(name):
    if name.startswith(("mm_", "vision", "patch_merger", "pre_mm", "mtp_")):
        return None
    if name == "output.weight":
        return "lm_head"
    if name == "tok_embeddings.weight":
        return "embed"
    m = re.match(r"layers\.\d+\.(.*)", name)
    if not m:
        return "small"
    r = m.group(1)
    if r.endswith(("qscale_weight", "_logit", "router_biases")) or "norm" in r or "conv1d" in r or "decay." in r:
        return "small"
    if r.startswith("experts."):
        return "experts"
    if r.startswith("attention.indexer."):
        return "indexer"
    if r.startswith("attention.w"):
        return "gdp_or_mqa"
    if r.startswith("ffn.ffn."):
        return "dense_ffn"
    if r.startswith("shared_experts."):
        return "shared_expert"
    if r.startswith("routed_expert_"):
        return "latent_proj"
    if r.startswith("gate."):
        return "gate"
    return "other:" + r


def per_step_weights(sh):
    """bytes per chip per decode step for weights read whatever the routes (TP=4 split), and per-expert bytes."""
    sh = {k: v for k, v in sh.items() if k.startswith("layers.") or not k.startswith("mtp_")}
    mqa_layers = {int(re.match(r"layers\.(\d+)\.", k).group(1)) for k in sh if k.startswith("layers.") and ".attention.indexer." in k}
    first_moe = min(int(re.match(r"layers\.(\d+)\.", k).group(1)) for k in sh if k.startswith("layers.") and ".experts.0.w1.weight" in k)
    tot = {}
    expert_bytes = 0
    n_experts = 0
    for k, (dt, shp) in sh.items():
        c = classify(k)
        if c in (None, "embed", "small"):
            continue
        if c == "experts":
            if k.endswith("weight_scale"):
                continue
            # packed mxfp4: [rows, cols/2] uint8 -> logical rows x cols
            rows, cols = shp[0], shp[1] * 2
            if k.startswith(f"layers.{first_moe}.experts.0."):
                expert_bytes += rows * cols * BYTES[DTYPES["experts"]]
            continue
        if c == "gdp_or_mqa":
            lay = int(re.match(r"layers\.(\d+)\.", k).group(1))
            if lay in mqa_layers:
                c = "mqa_proj"
            else:
                c = "gdp_wo" if ".wo." in k else "gdp_proj"
        if c.startswith("other"):
            print("unclassified", k, shp)
            continue
        numel = math.prod(shp)
        tot[c] = tot.get(c, 0) + numel * BYTES[DTYPES[c]]
    n_moe = len({k for k in sh if k.startswith("layers.") and k.endswith(".experts.0.w1.weight")})
    return tot, expert_bytes, n_moe, mqa_layers


def decode(args):
    sh = shapes()
    tot, expert_bytes, n_moe, mqa = per_step_weights(sh)
    # replicated vs split: gate and latent projections replicated in the first design; the rest TP-split
    replicated = {"gate", "latent_proj", "indexer"}
    per_chip = {}
    for c, b in tot.items():
        per_chip[c] = b if c in replicated else b / CHIPS
    # routed experts: union over the batch; uniform-random estimate unless routes given
    E, k = 512, 10
    if args.routes:
        import numpy as np

        routes = np.load(args.routes)  # [layers, batch, k]
        uniq = sum(len(set(routes[l].ravel().tolist())) for l in range(routes.shape[0])) / routes.shape[0]
    else:
        uniq = E * (1 - (1 - k / E) ** args.batch)
    per_chip["experts"] = n_moe * uniq * expert_bytes / CHIPS
    # state / KV
    gdp_layers = 32
    state = gdp_layers * 24 * 64 * 128 * 4 * 2 * args.batch / CHIPS  # fp32 read+write, heads split
    ctx = args.ctx
    idx_key_bytes = 128 * 2  # bf16 indexer key per token
    kv_bytes = (256 + 256) * 2  # bf16 K and V per token (MQA, 1 head)
    sel = min(ctx, 2048)
    kv = len(mqa) * args.batch * (ctx * idx_key_bytes + sel * kv_bytes)
    per_chip["gdp_state"] = state
    if args.kv_replicated:  # the first design's model (floors quoted before the final tables)
        per_chip["kv+indexer(repl)"] = kv
    else:  # as built (tt/mqa/cache.py): KV and indexer keys sharded by sequence, each chip scans its quarter
        per_chip["kv+indexer(seq/4)"] = kv / CHIPS
    total = sum(per_chip.values())
    t = total / DRAM_BW
    print(f"decode batch={args.batch} ctx={ctx}: unique experts/layer={uniq:.1f}, MoE layers={n_moe}")
    for c, b in sorted(per_chip.items(), key=lambda x: -x[1]):
        print(f"  {c:18s} {b/1e6:9.1f} MB/chip  {b/DRAM_BW*1e6:8.1f} us")
    print(f"  TOTAL              {total/1e6:9.1f} MB/chip  floor {t*1e3:.3f} ms  ({1/t:.0f} tok/s/user)")
    if args.ms:
        print(f"  measured {args.ms:.3f} ms -> DRAM utilization {t*1e3/args.ms:.3f}")


def prefill(args):
    """FPU floor: tile matmuls on the busiest chip x cycles/tile / (cores x clock)."""
    sh = shapes()
    L = args.len
    cyc = {"lofi": 16, "hifi2": 32, "hifi3": 48, "hifi4": 64}[args.fidelity]
    cores, clk = 110, args.aiclk * 1e6
    tiles = 0.0
    Lt = math.ceil(L / 32)
    tot, expert_bytes, n_moe, mqa = per_step_weights(sh)
    for kname, (dt, shp) in sh.items():
        c = classify(kname)
        if c in (None, "embed", "small", "experts"):
            continue
        if c == "lm_head":
            continue  # last token only
        K, N = shp[1], shp[0]
        t = Lt * math.ceil(K / 32) * math.ceil(N / 32)
        tiles += t / (CHIPS if c not in ("gate", "latent_proj", "indexer") else 1)
    # routed experts: each token 10 experts, 768->4096->768, split over 4 chips
    tiles += n_moe * Lt * 10 * (24 * 128 + 128 * 24) / CHIPS
    # MQA attention, 16 heads x 256, sparse top-2048 (dense below 2048); 4 heads per chip
    att = 0
    for _ in mqa:
        keys = min(L, 2048)
        att += 4 * Lt * (256 / 32) * math.ceil(keys / 32) * 2  # QK^T and PV (upper bound when L>2048: top-k)
        att += 4 * Lt * (128 / 32) * Lt * 0.5 * 32 / 32  # indexer scores over causal L^2/2 (4 heads,128)
    tiles += att
    # GDP chunked: ~ per chunk of 64, (3 sub-steps) -> approx 6 matmuls of [64x128]x[128x64] per head-chunk
    gdp = 32 * 6 * (3 * L / 64) * (2 * 4 * 2) * 6 / 1  # rough: layers x heads/chip x chunks x tiles
    tiles += gdp
    t = tiles * cyc / (cores * clk)
    print(f"prefill L={L}: tile-matmuls/chip {tiles:.3e}, FPU floor {t:.3f} s at {args.fidelity}, {clk/1e6:.0f} MHz")
    wbytes = sum(tot.values()) / CHIPS + n_moe * 512 * expert_bytes / CHIPS
    print(f"  weight bytes/chip if every expert touched {wbytes/1e9:.2f} GB -> {wbytes/DRAM_BW:.3f} s")
    if args.s:
        print(f"  measured {args.s:.3f} s -> FPU utilization {t/args.s:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--batch", type=int, default=1)
    d.add_argument("--ctx", type=int, default=32768)
    d.add_argument("--ms", type=float)
    d.add_argument("--routes")
    d.add_argument("--kv-replicated", action="store_true", help="KV/indexer bytes replicated per chip (old model)")
    p = sub.add_parser("prefill")
    p.add_argument("--len", type=int, default=4096)
    p.add_argument("--s", type=float)
    p.add_argument("--fidelity", default="hifi2")
    p.add_argument("--aiclk", type=float, default=950)  # measured AICLK under full-grid matmul (probe RESULTS.md)
    a = ap.parse_args()
    decode(a) if a.cmd == "decode" else prefill(a)
