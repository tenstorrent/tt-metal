# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill weight cache (v0): per-chip weights in STANDARD ttnn layouts (TILE, DRAM interleaved) for the ttnn-op
prefill path (tt/prefill.py). Sharding as doc/MK_DESIGN.md (TP=4): GDN heads / MoE intermediate / LM head vocab
split per chip; GR, router, shared-expert gate replicated.

NOTE (doc/PREFILL.md "DRAM"): the served config holds ONE copy of every weight; this cache is the v0 path (correct
first). The target is prefill kernels reading the decode layouts (tt/weight_cache.py).

    # once, through tools/devjob.sh (importing ttnn opens the boards):
    python -m models.autoports.qwen_qwen4_35b_a3b.tt.prefill_weights build --layers 0-39 --head
    pw = load(mesh, L)            # dict name -> mesh tensor (+ "small": torch dict)

Files: <root>/layer_XX/<name>.<chip|rep>.tensorbin, manifest.json, small.pt.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.common import cache_dir as _cache_dir  # noqa: E402

ROOT = _cache_dir("qwen4_prefill_v0", "/home/ubuntu/bringup/cache/qwen4_prefill_v0")
NCHIP = 4
H = 2048
QSA_LAYERS = tuple(range(3, 40, 4))
VERSION = 1

# Routed experts (xp_gu / xp_dn, ~32 of the cache's ~36 GB) are left out of the build when the served prefill reads
# the decode stack's expert banks (QWEN4_PREFILL_XP=kernel with QWEN4_PREFILL_XP_FROM_DECODE=1, the defaults): then
# nothing loads them. QWEN4_PREFILL_CACHE_XP=1 / 0 forces them in / out. The manifest lists what was left out, and
# load() refuses a run that needs it.
XP_ITEMS = ("xp_gu", "xp_dn")


def cache_xp() -> bool:
    env = os.environ.get("QWEN4_PREFILL_CACHE_XP")
    if env is not None:
        return env == "1"
    shared = os.environ.get("QWEN4_PREFILL_XP", "kernel") == "kernel" and os.environ.get(
        "QWEN4_PREFILL_XP_FROM_DECODE", "1") == "1"  # fmt: skip
    return not shared


# dtype names -> ttnn dtypes (resolved lazily: no ttnn import at module load)
PREC = dict(dense="bf8", gr="bf16", router="bf16", experts="bf8", lm_head="bf8", ple="bf8")


def _tt():
    import ttnn

    return ttnn


def _dt(name):
    ttnn = _tt()
    return {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32, "bf4": ttnn.bfloat4_b}[name]


def pad_to(t, n, dim=-1):
    if t.shape[dim] == n:
        return t
    pad = list(t.shape)
    pad[dim] = n - t.shape[dim]
    return torch.cat([t, t.new_zeros(pad)], dim=dim)


def gr_tensors(W: dict, pre: str, inject: bool = True) -> dict:
    """GatedResidual -> {wdi [8192, 288] (W_down^T | W_inj^T | 0), wu [256, 8192]} (replicated) + small (1 + w) [4, 2048]"""
    wd = W[pre + "input_mix_weight_down.weight"].float()  # [256, 8192]
    wu = W[pre + "input_mix_weight_up.weight"].float()  # [8192, 256]
    cols = [wd.t()]
    if inject:
        cols.append(W[pre + "block_inject_weight.weight"].float().t())  # [8192, 4]
    wdi = pad_to(torch.cat(cols, 1), 288)
    return dict(wdi=wdi, wu=wu.t().contiguous())


def gdn_chip(W: dict, c: int) -> dict:
    p = "linear_attn."
    qkv = W[p + "in_proj_qkv.weight"].float()
    z = W[p + "in_proj_z.weight"].float()
    a = W[p + "in_proj_a.weight"].float()
    b = W[p + "in_proj_b.weight"].float()
    rows = torch.cat([qkv[512 * c : 512 * c + 512], qkv[2048 + 512 * c : 2048 + 512 * c + 512],
                      qkv[4096 + 1024 * c : 4096 + 1024 * c + 1024], z[1024 * c : 1024 * c + 1024],
                      a[8 * c : 8 * c + 8], b[8 * c : 8 * c + 8]])  # fmt: skip
    w_in = pad_to(rows.t().contiguous(), 3104)  # [2048, 3104]: q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8 | 0
    w_out = W[p + "out_proj.weight"].float()[:, 1024 * c : 1024 * c + 1024].t().contiguous()  # [1024, 2048]
    cw = W[p + "conv1d.weight"].float().reshape(-1, 4)
    ch = torch.cat([torch.arange(512 * c, 512 * c + 512), torch.arange(2048 + 512 * c, 2048 + 512 * c + 512),
                    torch.arange(4096 + 1024 * c, 4096 + 1024 * c + 1024)])  # fmt: skip
    taps = cw[ch].t().contiguous()  # [4, 2048]
    return dict(w_in=w_in, w_out=w_out, taps=taps)


def moe_chip(W: dict, c: int) -> dict:
    p = "mlp."
    gu = W[p + "experts.gate_up_proj"]  # [256, 1024, 2048] (bf16 as stored)
    dn = W[p + "experts.down_proj"]  # [256, 2048, 512]
    s = slice(128 * c, 128 * c + 128)
    gu_c = torch.cat([gu[:, s], gu[:, 512 + 128 * c : 512 + 128 * c + 128]], 1)  # [256, 256, 2048] gate | up
    xp_gu = gu_c.transpose(1, 2).contiguous()  # [256, 2048, 256]
    xp_dn = dn[:, :, s].transpose(1, 2).contiguous()  # [256, 128, 2048]
    se = p + "shared_expert."
    sh_gu = torch.cat([W[se + "gate_proj.weight"][s], W[se + "up_proj.weight"][s]], 0).float().t().contiguous()
    sh_dn = W[se + "down_proj.weight"][:, s].float().t().contiguous()  # [128, 2048]
    return dict(xp_gu=xp_gu, xp_dn=xp_dn, sh_gu=sh_gu, sh_dn=sh_dn)


def layer_items(W: dict, L: int, xp: bool = True):
    """-> list of (name, per-chip list of torch tensors | single replicated tensor, dtype name), small dict.
    xp=False leaves the routed experts out (XP_ITEMS)."""
    items = []
    small = {}
    for gname, pre in (("attn", "attn_hyper_connection."), ("mlp", "mlp_hyper_connection.")):
        g = gr_tensors(W, pre)
        items += [(f"{gname}_wdi", g["wdi"], PREC["gr"]), (f"{gname}_wu", g["wu"], PREC["gr"])]
        small[f"{gname}_hcw"] = W[pre + "hc_norm.weight"].float()
    if L not in QSA_LAYERS and L != 40:  # 40: the MTP drafter's attention layer (tt/spec_mtp.py)
        chips = [gdn_chip(W, c) for c in range(NCHIP)]
        items += [("gdn_in", [d["w_in"] for d in chips], PREC["dense"]),
                  ("gdn_out", [d["w_out"] for d in chips], PREC["dense"]),
                  ("gdn_taps", [d["taps"] for d in chips], "bf16")]  # fmt: skip
        p = "linear_attn."
        small["gdn_A_log"] = W[p + "A_log"].float()
        small["gdn_dt_bias"] = W[p + "dt_bias"].float()
        small["gdn_norm"] = W[p + "norm.weight"].float()
    m = [moe_chip(W, c) for c in range(NCHIP)]
    items += [("router", pad_to(W["mlp.gate.weight"].float().t().contiguous(), 256), PREC["router"]),
              ("sh_gate", pad_to(W["mlp.shared_expert_gate.weight"].float().t().contiguous(), 32), PREC["router"]),
              ("sh_gu", [d["sh_gu"] for d in m], PREC["dense"]), ("sh_dn", [d["sh_dn"] for d in m], PREC["dense"])]  # fmt: skip
    if xp:
        items += [("xp_gu", [d["xp_gu"] for d in m], PREC["experts"]),
                  ("xp_dn", [d["xp_dn"] for d in m], PREC["experts"])]  # fmt: skip
    del m
    if L == 1:
        p = "ple."
        items += [("ple_key", W[p + "key_proj.weight"].float().t().contiguous(), PREC["ple"]),
                  ("ple_val", W[p + "value_proj.weight"].float().t().contiguous(), PREC["ple"])]  # fmt: skip
        for k in ("norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight",
                  "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets",
                  "ple_embedding.ngram_heads_vocab_sizes"):  # fmt: skip
            small["ple." + k] = W[p + k]
    return items, small


def head_items(ck):
    items = []
    small = {}
    mix = {k: ck.text("hyper_connection_mixer." + k) for k in
           ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")}  # fmt: skip
    g = gr_tensors(mix, "", inject=False)
    items += [("mix_wdi", g["wdi"], PREC["gr"]), ("mix_wu", g["wu"], PREC["gr"])]
    small["mix_hcw"] = mix["hc_norm.weight"].float()
    lm = ck.get("lm_head.weight")  # [248320, 2048] bf16
    V = lm.shape[0] // NCHIP
    items.append(("lm_head", [lm[V * c : V * (c + 1)].float().t().contiguous() for c in range(NCHIP)], PREC["lm_head"]))
    return items, small


def _to4(t):
    while t.dim() < 4:
        t = t[None]
    return t


def dump_items(items, small, ldir, log=print, omitted=()):
    ttnn = _tt()
    os.makedirs(ldir, exist_ok=True)
    man = {}
    for name, val, dt in items:
        t0 = time.time()
        per = isinstance(val, list)
        vals = val if per else [val]
        files = []
        for c, v in enumerate(vals):
            h = ttnn.from_torch(_to4(v.to(torch.float32) if dt != "bf16" else v.to(torch.bfloat16)),
                                dtype=_dt(dt), layout=ttnn.TILE_LAYOUT)  # fmt: skip
            fn = f"{name}.{c if per else 'rep'}.tensorbin"
            ttnn.dump_tensor(os.path.join(ldir, fn), h)
            files.append(fn)
        man[name] = dict(files=files, rep=not per, dtype=dt, shape=list(_to4(vals[0]).shape))
        log(f"  {name} {dt} {list(vals[0].shape)} x{len(vals)} {time.time() - t0:.1f}s")
    torch.save(small, os.path.join(ldir, "small.pt"))
    json.dump(dict(version=VERSION, items=man, prec=PREC, omitted=list(omitted)),
              open(os.path.join(ldir, "manifest.json"), "w"), indent=1)  # fmt: skip


def build(layers, head: bool, root: str = ROOT, force: bool = False, xp: bool | None = None, ck=None):
    """xp: build the routed experts too (default cache_xp()). ck: a checkpoint proxy (spec_mtp.MtpCheckpoint for
    layer 40)"""
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

    ck = ck or Checkpoint()
    xp = cache_xp() if xp is None else xp
    for L in layers:
        ldir = os.path.join(root, f"layer_{L:02d}")
        if not force and os.path.exists(os.path.join(ldir, "manifest.json")):
            print(f"layer {L}: present, skipped")
            continue
        t0 = time.time()
        W = ck.layer(L, dtype=None)
        items, small = layer_items(W, L, xp=xp)
        dump_items(items, small, ldir, omitted=() if xp else XP_ITEMS)
        print(f"layer {L} done {time.time() - t0:.0f}s", flush=True)
    if head:
        ldir = os.path.join(root, "head")
        if force or not os.path.exists(os.path.join(ldir, "manifest.json")):
            items, small = head_items(ck)
            dump_items(items, small, ldir)
            emb = ck.text("embed_tokens.weight", dtype=None).to(torch.bfloat16)
            torch.save(emb, os.path.join(ldir, "embed.pt"))
            print("head done", flush=True)


def load(mesh, L, root: str = ROOT, names=None, pool=None, skip=()):
    """-> dict name -> mesh tensor (DRAM interleaved) + 'small' (torch dict). L: int or 'head'. skip: item names
    not loaded (served: weights read from the decode copy)."""
    ttnn = _tt()
    ldir = os.path.join(root, L if isinstance(L, str) else f"layer_{L:02d}")
    man = json.load(open(os.path.join(ldir, "manifest.json")))
    assert man["version"] == VERSION, (ldir, man["version"])
    pool = pool or ThreadPoolExecutor(8)
    nd = mesh.get_num_devices()
    need = [k for k in man.get("omitted", []) if (names is None or k in names) and k not in skip]
    if need:
        raise RuntimeError(f"{ldir} was built without {need} (QWEN4_PREFILL_CACHE_XP); this run reads them: serve with "
                           f"QWEN4_PREFILL_XP=kernel QWEN4_PREFILL_XP_FROM_DECODE=1 or rebuild the layer with them")  # fmt: skip
    want = {k: it for k, it in man["items"].items() if (names is None or k in names) and k not in skip}
    futs = {k: [pool.submit(ttnn.load_tensor, os.path.join(ldir, f)) for f in it["files"]] for k, it in want.items()}
    out = {}
    for k, fs in futs.items():
        hs = [f.result() for f in fs]
        if want[k]["rep"]:
            hs = hs * nd
        out[k] = ttnn.to_device(ttnn.from_host_shards(hs, mesh.shape), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out["small"] = torch.load(os.path.join(ldir, "small.pt"))
    return out


def _parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--layers", default="")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(16)
    build(_parse_layers(a.layers) if a.layers else [], a.head, force=a.force)


if __name__ == "__main__":
    main()
