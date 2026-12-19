# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill tests (device): per-layer goldens, full-model logits vs fp32, resumed prefill, speed.

Run through the device queue, e.g.
  scripts/devjob.sh 900 LOG -- python -m models.autoports.google_gemma_4_12b_it.tests.test_prefill layers --n 6
Modes:
  layers  : each layer alone on its fp32 golden input (PCC, least-squares gain of output, K and V in the cache)
  model   : whole model on the short texts: per-layer PCC/gain of the residual stream, logits KL / top-1 vs fp32
  resume  : prefill split at unaligned positions equals one prefill (logits and cache)
  perf    : seconds, tokens/s, FPU utilization per prompt length (+ per-op breakdown with --ops)
  trace   : traced prefill (tt/prefill_trace.py) against the eager pass, bit for bit (logits and cache), per case
            "L@start" (unaligned starts, several passes, first use = eager on device inputs + capture, then replay)
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.kv_layout import allocate_shared_kv, standalone_layout
from models.autoports.google_gemma_4_12b_it.tt.l1cfg import device_kwargs
from models.autoports.google_gemma_4_12b_it.tt.prefill import Gemma4Prefill, Segment, contiguous_page_tables
from models.autoports.google_gemma_4_12b_it.tt.weights import Gemma4Config, Gemma4Weights

GOLD = os.environ.get("GEMMA4_GOLDENS", "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short")
OUT = os.environ.get("GEMMA4_PREFILL_OUT", "/home/ttuser/bringup-gemma4-12b-p150/work/prefill")
REF_DIR = os.path.join(os.path.dirname(__file__), "..", "reference")


def log(*a):
    print(*a, flush=True)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def gain(tt, ref):
    """Least-squares gain g minimising |tt - g*ref|."""
    tt, ref = tt.double().flatten(), ref.double().flatten()
    return float((tt @ ref) / (ref @ ref + 1e-30))


def open_dev():
    # GEMMA4_TRACE_REGION: trace region bytes (0: traces allocated in DRAM on demand)
    return ttnn.open_device(
        device_id=0,
        **device_kwargs(l1_small_size=24576, trace_region_size=int(os.environ.get("GEMMA4_TRACE_REGION", "0"))),
    )


def make_kv(dev, cfg, n_layers, max_len, rows=1, ring=0):
    """Standalone KV pool and contiguous page tables. ring > 0: sliding groups reuse a ring of blocks holding `ring`
    tokens (as vLLM frees out-of-window blocks); it must cover window + chunk + 128."""
    layout = standalone_layout(num_blocks=1, max_seq_len=max_len)
    tables, nb = contiguous_page_tables(rows, max_len, layout)
    if ring:
        R = -(-ring // 32)
        for g, grp in enumerate(layout.groups):
            if grp.kind != "sliding":
                continue
            t = tables[g]
            for r in range(rows):
                t[r] = nb + (torch.arange(t.shape[1]) % R)
                nb += R
        # compact: renumber used blocks
        used = torch.unique(torch.cat([t.flatten() for t in tables]))
        remap = torch.zeros(int(used.max()) + 1, dtype=torch.int32)
        remap[used.long()] = torch.arange(1, used.numel() + 1, dtype=torch.int32)
        tables = [remap[t.long()] for t in tables]
        nb = used.numel() + 1
    layout = standalone_layout(num_blocks=nb, max_seq_len=max_len)
    # KV cache dtype as Gemma4Core allocates it (bf16 by default; GEMMA4_KV_DTYPE=bfp8 for the old cache)
    kv_dtype = ttnn.bfloat8_b if os.environ.get("GEMMA4_KV_DTYPE", "bf16") == "bfp8" else ttnn.bfloat16
    kv, bufs = allocate_shared_kv(dev, layout, kv_dtype, layers=range(n_layers))
    return layout, tables, kv, bufs


def read_kv(kv_i, table_row, n, heads, hd):
    """Cached K or V [heads, n, hd] of positions 0..n-1 through a page table row."""
    t = ttnn.to_torch(kv_i).float()  # [nb, h, bs, d]
    bs = t.shape[2]
    nblk = -(-n // bs)
    blocks = t[table_row[:nblk].long()]  # [nblk, h, bs, d]
    return blocks.permute(1, 0, 2, 3).reshape(heads, nblk * bs, hd)[:, :n]


def load_gold(text, name):
    return torch.load(os.path.join(GOLD, text, name), weights_only=False)


# ------------------------------------------------------------------ layers
VARIANTS = {
    "base": {},
    "sdpa4": dict(sdpa_fidelity=ttnn.MathFidelity.HiFi4, sdpa_fp32_acc=True),
    "sdpa2acc": dict(sdpa_fp32_acc=True),
    "sdpa2noacc": dict(sdpa_fp32_acc=False),
    "mm4": dict(mm_fidelity=ttnn.MathFidelity.HiFi4),
    "mm4sdpa4": dict(mm_fidelity=ttnn.MathFidelity.HiFi4, sdpa_fidelity=ttnn.MathFidelity.HiFi4, sdpa_fp32_acc=True),
    "lofi": dict(mm_fidelity=ttnn.MathFidelity.LoFi),
    "gelu_exact": dict(gelu_approx=False),
    "gelu_approx": dict(gelu_approx=True),
    "qkv16": dict(qkv_fp32=False),
    "qkv32": dict(qkv_fp32=True),
    "qsplit0": dict(env={"GEMMA4_PREFILL_SL_QSPLIT": "0"}),
    "qsplit256": dict(env={"GEMMA4_PREFILL_SL_QSPLIT": "256"}),
    "fa256x64": dict(env={"GEMMA4_PREFILL_FA_CHUNKS": "256x64"}),
    "gelu_unfused": dict(env={"GEMMA4_PREFILL_GELU_FUSED": "0"}),
    "res16": dict(residual_fp32=False),
    "sdpaacc": dict(sdpa_fp32_acc=True),
    "sdpanoacc": dict(sdpa_fp32_acc=False),
    "accfull": dict(sdpa_fp32_acc="full"),
    "accslide": dict(sdpa_fp32_acc="sliding"),
    "sl128": dict(env={"GEMMA4_PREFILL_SL_CHUNKS": "128x128"}),
    "mmauto": dict(env={"GEMMA4_PREFILL_MM_AUTO": "1"}),
    "sl128acc": dict(sdpa_fp32_acc=True, env={"GEMMA4_PREFILL_SL_CHUNKS": "128x128"}),
    "expapprox": dict(env={"GEMMA4_PREFILL_EXP_APPROX": "1"}),
    "noshift": dict(env={"GEMMA4_PREFILL_SL_SHIFT": "0"}),
}


class PartialWeights:
    """Device weights of selected layers only (others None), at a given precision; no embedding / LM head."""

    def __init__(self, dev, cfg, layers, precision):
        from models.autoports.google_gemma_4_12b_it.tt import weights as W

        self.cfg = cfg
        self.precision = precision
        ck = W.Checkpoint()
        cd = W.cache_dir()
        self.layers = [None] * (max(layers) + 1)
        for i in layers:
            hw = W.layer_host_weights(ck, cfg, i)
            L = {}
            for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                if k in hw:
                    L[k] = W._to_dev(hw[k], W.DT[precision[k]], dev, os.path.join(cd, f"l{i}_{k}_{precision[k]}"))
            for k in ("q_norm", "k_norm", "post_attn", "post_ff", "scalar"):
                L[k] = hw[k]
            self.layers[i] = L
        self.embed = self.lm_head = None


def make_pre(dev, w, cfg, var, **kw):
    """Gemma4Prefill for a variant; a variant's env settings stay applied until the next make_pre call."""
    v = dict(VARIANTS[var])
    env = v.pop("env", {})
    for k in list(os.environ):
        if k.startswith("GEMMA4_PREFILL_") and k not in _BASE_ENV:
            del os.environ[k]
    os.environ.update(env)
    return Gemma4Prefill(dev, w, cfg, **v, **kw)


_BASE_ENV = {k for k in os.environ if k.startswith("GEMMA4_PREFILL_")}


def run_layers(args):
    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(args.n))
    nl = max(layers) + 1
    if args.precision:
        from models.autoports.google_gemma_4_12b_it.tt.weights import DEFAULT_PRECISION

        prec = dict(DEFAULT_PRECISION)
        prec.update(json.loads(args.precision))
        log(f"precision {prec}")
        w = PartialWeights(dev, cfg, layers, prec)
    else:
        w = Gemma4Weights(dev, cfg, n_layers=nl, load_lm_head=False)
    text = args.text
    ids = load_gold(text, "ids.pt")
    n = ids.shape[0]
    P = -(-n // 128) * 128
    layout, tables, kv, _ = make_kv(dev, cfg, nl, P)
    seg = Segment(row=0, c0=0, P=P, start=0, end=n, off=0, last=True)
    allres = {}
    golds = {i: load_gold(text, f"layer_{i:02d}.pt") for i in layers}
    for var in args.variants.split(","):
        pre = make_pre(dev, w, cfg, var)
        res = {}
        for i in layers:
            g = golds[i]
            x = torch.zeros(1, 1, P, cfg.hidden)
            x[0, 0, :n] = g["input"]
            x_tt = ttnn.from_torch(
                x, dtype=pre.res_dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            y = pre.run_pass(None, [seg], tables, kv, layout, layers=[i], x_in=x_tt)
            yt = ttnn.to_torch(y).float()[0, 0, :n]
            ttnn.deallocate(y)
            ref = g["output"]
            hd, nkv = cfg.head_dim(i), cfg.kv_heads(i)
            grp = layout.layer_group[i]
            kc = read_kv(kv[i][0], tables[grp][0], n, nkv, hd)
            vc = read_kv(kv[i][1], tables[grp][0], n, nkv, hd)
            # error relative to what the layer adds (output - input), not to the residual magnitude
            dref = ref - g["input"] * g["layer_scalar"]
            dtt = yt - g["input"] * g["layer_scalar"]
            r = dict(
                pcc=pcc(yt, ref),
                gain=gain(yt, ref),
                delta_pcc=pcc(dtt, dref),
                delta_gain=gain(dtt, dref),
                k_pcc=pcc(kc, g["k"]),
                k_gain=gain(kc, g["k"]),
                v_pcc=pcc(vc, g["v"]),
                v_gain=gain(vc, g["v"]),
            )
            res[i] = r
            log(
                f"[{var}] layer {i:2d} {cfg.layer_types[i][:4]}: out pcc {r['pcc']:.6f} gain {r['gain']:.5f} | "
                f"delta pcc {r['delta_pcc']:.6f} gain {r['delta_gain']:.5f} | "
                f"K pcc {r['k_pcc']:.6f} gain {r['k_gain']:.5f} | V pcc {r['v_pcc']:.6f} gain {r['v_gain']:.5f}"
            )
        allres[var] = res
        worst = min(res.items(), key=lambda kv_: kv_[1]["delta_pcc"])
        log(
            f"[{var}] SUMMARY mean out pcc {sum(r['pcc'] for r in res.values()) / len(res):.6f} "
            f"min delta pcc {worst[1]['delta_pcc']:.5f} (layer {worst[0]}) mean delta pcc "
            f"{sum(r['delta_pcc'] for r in res.values()) / len(res):.6f}"
        )
    os.makedirs(OUT, exist_ok=True)
    json.dump(allres, open(os.path.join(OUT, f"layers_{text}{args.tag}.json"), "w"), indent=1)
    ttnn.close_device(dev)


# ------------------------------------------------------------------ model
def full_logits(pre, x, n):
    """Softcapped logits of all n positions from the final residual x [1,1,M,H] (test only)."""
    outs = []
    for s in range(0, n, 256):
        e = min(n, s + 256)
        rows = -(-(e - s) // 32) * 32
        h = pre.select_rows(x, [(j, s + j) for j in range(e - s)], rows)
        lg = pre.head(h)
        outs.append(ttnn.to_torch(lg).float()[0, 0, : e - s])
        ttnn.deallocate(h)
        ttnn.deallocate(lg)
    return torch.cat(outs)


def run_model(args):
    sys.path.insert(0, REF_DIR)
    from kl import per_position

    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    t0 = time.time()
    w = Gemma4Weights(dev, cfg)
    log(f"weights loaded {time.time() - t0:.1f}s")
    summary = {}
    for var, text in [(v, t) for v in args.variants.split(",") for t in args.texts.split(",")]:
        pre = make_pre(dev, w, cfg, var)
        ids = load_gold(text, "ids.pt")
        n = ids.shape[0]
        P = -(-n // 128) * 128
        layout, tables, kv, bufs = make_kv(dev, cfg, cfg.n_layers, max(P, 2048))
        tokens = ids[None].to(torch.int32)
        if args.chunk:  # chunked prefill through forward() (several passes), sliding blocks on a ring
            layout2, tables2, kv2, bufs2 = make_kv(
                dev, cfg, cfg.n_layers, max(P, 2048), ring=cfg.window + args.chunk + 256
            )
            pre_c = make_pre(dev, w, cfg, var, chunk=args.chunk)
            lgc = ttnn.to_torch(pre_c.forward(tokens, [0], [n], tables2, kv2, layout2)).float()[0, 0, 0]
            del kv2
            for b in bufs2.values():
                for t in b:
                    ttnn.deallocate(t)
        else:
            lgc = None
        # last-token logits through the interface
        lg = pre.forward(tokens, [0], [n], tables, kv, layout)
        last = ttnn.to_torch(lg).float()[0, 0, 0]
        ref_last = load_gold(text, "logits_last8_raw_softcapped_fp32.pt")[-1]
        # per-layer residual and all-position logits
        lay = {}

        def tap(i, x):
            if os.path.exists(os.path.join(GOLD, text, f"layer_{i:02d}.pt")):
                yt = ttnn.to_torch(x).float()[0, 0, :n]
                ref = load_gold(text, f"layer_{i:02d}.pt")["output"]
                lay[i] = (pcc(yt, ref), gain(yt, ref))

        seg = Segment(row=0, c0=0, P=P, start=0, end=n, off=0, last=True)
        x = pre.run_pass(tokens, [seg], tables, kv, layout, taps=tap)
        logits = full_logits(pre, x, n)
        ttnn.deallocate(x)
        ref = load_gold(text, "logits.pt")
        kl, agree, _ = per_position(ref["logprobs_fp16"], {"logits": logits})
        lp_last = torch.log_softmax(last, -1)
        lr_last = torch.log_softmax(ref_last, -1)
        kl_last = float((lr_last.exp() * (lr_last - lp_last)).sum())
        s = dict(
            n=n,
            kl_mean=float(kl.mean()),
            kl_p95=float(torch.quantile(kl, 0.95)),
            kl_max=float(kl.max()),
            top1=float(agree.float().mean()),
            last_kl=kl_last,
            last_top1_match=bool(last.argmax() == ref_last.argmax()),
            last_vs_allpos_maxdiff=float((last - logits[-1]).abs().max()),
            chunked_last_maxdiff=None if lgc is None else float((lgc - last).abs().max()),
            chunked_last_kl=None
            if lgc is None
            else float((lr_last.exp() * (lr_last - torch.log_softmax(lgc, -1))).sum()),
            layers={i: dict(pcc=p, gain=g) for i, (p, g) in lay.items()},
        )
        top = torch.topk(kl, 5)
        s["worst_positions"] = [(int(p_), round(float(k_), 3), int(ids[p_])) for k_, p_ in zip(top.values, top.indices)]
        summary[f"{var}/{text}"] = s
        worst = min(lay.items(), key=lambda kv_: kv_[1][0])
        log(
            f"[{var}] {text}: n={n} KL mean {s['kl_mean']:.5f} p95 {s['kl_p95']:.5f} max {s['kl_max']:.4f} "
            f"top1 {s['top1']:.4f} | last-token KL {kl_last:.5f} top1 match {s['last_top1_match']} "
            f"| worst layer {worst[0]} pcc {worst[1][0]:.5f} gain {worst[1][1]:.4f} | final layer pcc "
            f"{lay[cfg.n_layers - 1][0]:.5f} gain {lay[cfg.n_layers - 1][1]:.4f} | chunked({args.chunk}) "
            f"last KL vs fp32 {s['chunked_last_kl']} max|d| vs one-pass {s['chunked_last_maxdiff']}"
        )
        log(f"   worst positions (pos, KL, token): {s['worst_positions']}")
        if args.verbose:
            for i in sorted(lay):
                log(f"   layer {i:2d} pcc {lay[i][0]:.6f} gain {lay[i][1]:.5f}")
        del kv
        for b in bufs.values():
            for t in b:
                ttnn.deallocate(t)
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT, f"model{args.tag}.json"), "w"), indent=1)
    ttnn.close_device(dev)


# ------------------------------------------------------------------ resume
def run_resume(args):
    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    nl = args.n or cfg.n_layers
    w = Gemma4Weights(dev, cfg, n_layers=nl)
    pre = Gemma4Prefill(dev, w, cfg, chunk=args.chunk)
    text = args.text
    ids = load_gold(text, "ids.pt")
    n = ids.shape[0]
    tokens = ids[None].to(torch.int32)
    splits = [[int(x) for x in s.split(":")] for s in args.splits.split(",")]
    golds = [load_gold(text, f"layer_{i:02d}.pt") for i in range(nl)]
    ok = True
    base = None

    def read_all(kv, layout, tables):
        out = []
        for i in range(nl):
            grp = layout.layer_group[i]
            out.append(tuple(read_kv(kv[i][j], tables[grp][0], n, cfg.kv_heads(i), cfg.head_dim(i)) for j in (0, 1)))
        return out

    def vs_gold(caches):
        return [(pcc(c[0], g["k"]), pcc(c[1], g["v"])) for c, g in zip(caches, golds)]

    for sp in [[]] + splits:
        layout, tables, kv, bufs = make_kv(dev, cfg, nl, -(-n // 128) * 128 + 256)
        bounds = [0] + sp + [n]
        t0 = time.time()
        for a, b in zip(bounds[:-1], bounds[1:]):
            lg = pre.forward(tokens, [a], [b], tables, kv, layout)
        last = ttnn.to_torch(lg).float()[0, 0, 0]
        caches = read_all(kv, layout, tables)
        if base is None:
            base = (last, caches, vs_gold(caches))
            log(f"one prefill 0..{n}: top1 {int(last.argmax())} ({time.time() - t0:.2f}s)")
            # restore check: prefill again from an unaligned start over the filled cache; rows below it must not move
            for s0 in (301, 129):
                pre.forward(tokens, [s0], [n], tables, kv, layout)
                again = read_all(kv, layout, tables)
                dprefix = max(
                    max(float((a_[j][:, :s0] - b_[j][:, :s0]).abs().max()) for j in (0, 1))
                    for a_, b_ in zip(again, caches)
                )
                exact = dprefix == 0.0
                ok &= exact
                log(
                    f"re-prefill from {s0} over the filled cache: cached rows below {s0} max|d| {dprefix} -> "
                    f"{'OK (bit-exact)' if exact else 'FAIL'}"
                )
        else:
            d_logit = float((last - base[0]).abs().max())
            g_res = vs_gold(caches)
            # resumed cache must be as close to fp32 as the one-pass cache, layer by layer
            worst = min(range(nl), key=lambda i: min(g_res[i][0] - base[2][i][0], g_res[i][1] - base[2][i][1]))
            dworst = min(g_res[worst][0] - base[2][worst][0], g_res[worst][1] - base[2][worst][1])
            kmin = min(min(pcc(c[0], b[0]), pcc(c[1], b[1])) for c, b in zip(caches, base[1]))
            lp, lb = torch.log_softmax(last, -1), torch.log_softmax(base[0], -1)
            kl = float((lb.exp() * (lb - lp)).sum())
            match = int(last.argmax()) == int(base[0].argmax())
            kmaxd = max(max(float((c[j] - b[j]).abs().max()) for j in (0, 1)) for c, b in zip(caches, base[1]))
            exact = kmaxd == 0.0 and d_logit == 0.0
            good = match and kl < 2e-3 and dworst > -0.002 and exact
            ok &= good
            log(
                f"split {sp}: bit-exact {exact} (cache max|d| {kmaxd}) | top1 match {match} | logits vs one-pass max|d| "
                f"{d_logit:.4f} KL {kl:.2e} | cache vs "
                f"one-pass min PCC {kmin:.5f} | cache vs fp32: worst layer {worst} PCC {min(g_res[worst]):.5f} "
                f"(one-pass {min(base[2][worst]):.5f}, delta {dworst:+.5f}) -> {'OK' if good else 'FAIL'}"
            )
        del kv
        for b in bufs.values():
            for t in b:
                ttnn.deallocate(t)
    log("RESUME", "PASS" if ok else "FAIL")
    ttnn.close_device(dev)


# ------------------------------------------------------------------ perf
def tile_mms(cfg, L, n_layers=None, start=0):
    """Tile matmuls (32x32x32) of a prefill of L tokens from position `start`, attention included (causal, sliding
    window limited), per op kind. LM head for one 32-row tile."""
    T = lambda m, k, n: (m / 32) * (k / 32) * (n / 32)
    h, f, nq = cfg.hidden, cfg.inter, cfg.n_heads
    out = {}
    nl = n_layers or cfg.n_layers
    for i in range(nl):
        full = cfg.is_full(i)
        hd, nkv = cfg.head_dim(i), cfg.kv_heads(i)
        add = lambda k_, v_: out.__setitem__(k_, out.get(k_, 0) + v_)
        add("qkv_mm", T(L, h, nq * hd) + T(L, h, nkv * hd) * (1 if full else 2))
        add("o_mm", T(L, nq * hd, h))
        add("gate_up_mm", 2 * T(L, h, f))
        add("down_mm", T(L, f, h))
        # attention: keys per query = min(p+1, window); QK^T and PV
        if full:
            keys = L * (L + 1) / 2 + L * start
        elif start:
            keys = sum(min(p + 1, cfg.window) for p in range(start, start + L))
        else:
            W = cfg.window
            keys = sum(min(p + 1, W) for p in range(0, L, 1)) if L <= 4 * W else W * (W + 1) / 2 + (L - W) * W
        add(
            "sdpa_full" if full else "sdpa_sliding", 2 * nq * keys * hd / (32**3)
        )  # QK^T and PV: sum over queries of keys*hd/32^3 tiles per head
    out["lm_head"] = T(32, h, cfg.vocab)
    return out


def aiclk_sampler(stop, samples):
    while not stop.is_set():
        try:
            r = subprocess.run(["tt-smi", "-s"], capture_output=True, text=True, timeout=30)
            j = json.loads(r.stdout)
            for d in j.get("device_info", []):
                tel = d.get("telemetry", {})
                if "aiclk" in tel:
                    samples.append(float(str(tel["aiclk"]).split()[0]))
                    break
        except Exception as e:  # noqa: BLE001
            samples.append(f"err {e}")
        stop.wait(2.0)


def run_perf(args):
    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    nl = args.n or cfg.n_layers
    w = Gemma4Weights(dev, cfg, n_layers=nl)
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    log(f"DRAM after weights ({nl} layers): " + str({k: getattr(mv, k) for k in dir(mv) if not k.startswith("_")}))
    pre = Gemma4Prefill(dev, w, cfg, chunk=args.chunk)
    lengths = [int(x) for x in args.lengths.split(",")]
    cyc = {
        ttnn.MathFidelity.LoFi: 16,
        ttnn.MathFidelity.HiFi2: 32,
        ttnn.MathFidelity.HiFi3: 48,
        ttnn.MathFidelity.HiFi4: 64,
    }[pre.mm_fidelity]
    results = {}
    for L in lengths:
        ring = (cfg.window + pre.chunk + 256) if L > 8192 else 0
        layout, tables, kv, bufs = make_kv(dev, cfg, nl, L + 128, ring=ring)
        mvk = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        log(f"L={L}: KV pool {layout.num_blocks} blocks; DRAM free per bank {mvk.total_bytes_free_per_bank}")
        tokens = torch.randint(10, 200000, (1, L), dtype=torch.int32)
        reps = args.reps if L <= 32768 else 1
        times = []
        stop, samples = threading.Event(), []
        th = None
        for r in range(reps + (1 if L <= 32768 else 0)):
            if r == reps + (1 if L <= 32768 else 0) - 1:
                th = threading.Thread(target=aiclk_sampler, args=(stop, samples), daemon=True)
                th.start()
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            lg = pre.forward(tokens, [0], [L], tables, kv, layout)
            ttnn.synchronize_device(dev)
            times.append(time.perf_counter() - t0)
            ttnn.deallocate(lg)
            log(f"  L={L} run {r}: {times[-1]:.3f}s")
        stop.set()
        if th:
            th.join()
        t = min(times[1:]) if len(times) > 1 else times[0]
        mm = tile_mms(cfg, L, nl)
        clk = [s for s in samples if isinstance(s, float)]
        aiclk = max(clk) if clk else 1350.0
        floor = {k: v * cyc / (110 * aiclk * 1e6) for k, v in mm.items()}
        ftot = sum(floor.values())
        results[L] = dict(
            seconds=t,
            tok_s=L / t,
            fpu_floor_s=ftot,
            fpu_util=ftot / t,
            aiclk_mhz=aiclk,
            aiclk_samples=samples[:20],
            floor_by_op=floor,
            all_times=times,
        )
        log(
            f"L={L}: {t:.3f}s {L / t:.0f} tok/s | FPU floor {ftot:.3f}s (AICLK {aiclk:.0f} MHz, {cyc} cyc/tile) "
            f"util {ftot / t:.3f} | aiclk samples {samples[:6]}"
        )
        if args.ops and (L <= 32768 or args.ops_long):
            acc = {}
            last = [None]

            def timer(name):
                ttnn.synchronize_device(dev)
                now = time.perf_counter()
                if last[0] is not None:
                    acc[name] = acc.get(name, 0.0) + now - last[0]
                last[0] = now

            pre.timer = timer
            ttnn.synchronize_device(dev)
            last[0] = time.perf_counter()
            t0 = last[0]
            lg = pre.forward(tokens, [0], [L], tables, kv, layout)
            timer("lm_head_select")
            tot = time.perf_counter() - t0
            pre.timer = None
            ttnn.deallocate(lg)
            fl = dict(floor)
            fl["lm_head_select"] = fl.pop("lm_head")
            log(f"  per-op (synchronized, total {tot:.3f}s):")
            for k, v in sorted(acc.items(), key=lambda kv_: -kv_[1]):
                f_ = fl.get(k, 0.0)
                log(f"    {k:16s} {v * 1e3:9.1f} ms  floor {f_ * 1e3:8.1f} ms  util {f_ / v if v else 0:.3f}")
            results[L]["ops"] = {k: dict(ms=v * 1e3, floor_ms=fl.get(k, 0.0) * 1e3) for k, v in acc.items()}
        del kv
        for b in bufs.values():
            for t_ in b:
                ttnn.deallocate(t_)
    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, f"perf{args.tag}.json"), "w"), indent=1, default=str)
    ttnn.close_device(dev)


WEIGHT_BYTES = None


def run_short(args):
    """Short chunks, as served prompts and cached-prefix agent turns look: chunk L at position `start` ("L@start").
    Wall time (synced, best of reps), host enqueue time (forward returns, before sync), floors: FPU (tile matmuls at
    HiFi2) and weight read (every weight byte once from DRAM at 512 GB/s)."""
    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    nl = args.n or cfg.n_layers
    w = Gemma4Weights(dev, cfg, n_layers=nl)
    wbytes = 0
    for L_ in w.layers:
        for k, t in L_.items():
            if hasattr(t, "volume") and k.startswith("w"):
                wbytes += t.volume() * (1088 / 1024 if t.dtype == ttnn.bfloat8_b else t.element_size())
    if getattr(w, "lm_head", None) is not None:
        wbytes += w.lm_head.volume() * 1088 / 1024
    wfloor = wbytes / 512e9
    log(f"weight bytes read per pass {wbytes / 1e9:.2f} GB -> floor {wfloor * 1e3:.1f} ms")
    pre = Gemma4Prefill(dev, w, cfg, chunk=args.chunk)
    cases = [(int(a), int(b)) for a, b in (c.split("@") for c in args.cases.split(","))]
    maxlen = max(L + s0 for L, s0 in cases) + 256
    ring = (cfg.window + pre.chunk + 256) if maxlen > 8192 else 0
    layout, tables, kv, bufs = make_kv(dev, cfg, nl, maxlen, ring=ring)
    res = {}
    for L, s0 in cases:
        tokens = torch.randint(10, 200000, (1, s0 + L), dtype=torch.int32)
        walls, hosts = [], []
        for r in range(args.reps + 1):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            lg = pre.forward(tokens, [s0], [s0 + L], tables, kv, layout)
            t1 = time.perf_counter()
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            ttnn.deallocate(lg)
            if r:
                walls.append(t2 - t0)
                hosts.append(t1 - t0)
        mm = tile_mms(cfg, L, nl, start=s0)
        ffl = sum(mm.values()) * 32 / (110 * 1350e6)
        fl = max(ffl, wfloor)
        t = min(walls)
        res[f"{L}@{s0}"] = dict(wall=t, host=min(hosts), fpu_floor=ffl, weight_floor=wfloor, walls=walls)
        log(
            f"L={L} start={s0}: {t * 1e3:.1f} ms (host enqueue {min(hosts) * 1e3:.1f} ms) | floors FPU "
            f"{ffl * 1e3:.1f} ms, weight read {wfloor * 1e3:.1f} ms -> util {fl / t:.3f} | tok/s {L / t:.0f}"
        )
    with open(os.path.join(OUT, f"short{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    ttnn.close_device(dev)


def run_trace(args):
    """Traced vs eager prefill, bit for bit. Both engines share the weights; each has its own KV pool with the same
    page tables; a case's prefix is written by the eager engine into both pools first."""
    from models.autoports.google_gemma_4_12b_it.tt.prefill_trace import PrefillTracer

    dev = open_dev()
    cfg = Gemma4Config.from_snapshot()
    w = Gemma4Weights(dev, cfg)
    pre_e = Gemma4Prefill(dev, w, cfg, chunk=args.chunk)
    pre_t = Gemma4Prefill(dev, w, cfg, chunk=args.chunk)
    if pre_t.tracer is None:
        pre_t.tracer = PrefillTracer(pre_t)
    tr = pre_t.tracer
    log(f"buckets {tr.buckets} sdpa widths {tr.width}")
    cases = [(int(a), int(b)) for a, b in (c.split("@") for c in args.cases.split(","))]
    maxlen = max(L + s0 for L, s0 in cases) + 256
    lay_a, tables, kv_a, bufs_a = make_kv(dev, cfg, cfg.n_layers, maxlen)
    lay_b, tables_b, kv_b, bufs_b = make_kv(dev, cfg, cfg.n_layers, maxlen)
    check_layers = [int(x) for x in args.layers.split(",")] if args.layers else [0, 5, 11, 29, 47]

    def dram_used():
        mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        return mv.total_bytes_allocated_per_bank * mv.num_banks

    if args.warmup:
        u0 = dram_used()
        t0 = time.time()
        pre_t.warmup(kv_b, lay_b, capture_now=True)
        log(
            f"warmup (capture {len(tr.buckets)} lengths + head) {time.time() - t0:.1f}s; DRAM +{(dram_used() - u0) / 1e6:.1f} MB"
        )
    ok = True
    for L, s0 in cases:
        tokens = torch.randint(10, 200000, (1, s0 + L), dtype=torch.int32)
        if s0:
            for kv_, lay_ in ((kv_a, lay_a), (kv_b, lay_b)):
                ttnn.deallocate(pre_e.forward(tokens[:, :s0], [0], [s0], tables, kv_, lay_))
        le = ttnn.to_torch(pre_e.forward(tokens, [s0], [s0 + L], tables, kv_a, lay_a)).float()[0, 0, 0]
        outs = []
        for rep_ in range(2):
            u0 = dram_used()
            st0 = dict(tr.stats)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            lt = pre_t.forward(tokens, [s0], [s0 + L], tables, kv_b, lay_b)
            t1 = time.perf_counter()
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            outs.append(ttnn.to_torch(lt).float()[0, 0, 0])
            ttnn.deallocate(lt)
            dst = {k: v - st0.get(k, 0) for k, v in tr.stats.items() if v != st0.get(k, 0)}
            log(
                f"  {L}@{s0} traced run {rep_}: wall {(t2 - t0) * 1e3:.1f} ms host {(t1 - t0) * 1e3:.1f} ms {dst} "
                f"DRAM +{(dram_used() - u0) / 1e6:.1f} MB"
            )
        dl = [float((o - le).abs().max()) for o in outs]
        n = s0 + L
        dk = 0.0
        for i in check_layers:
            grp = lay_a.layer_group[i]
            for j in (0, 1):
                a_ = read_kv(kv_a[i][j], tables[grp][0], n, cfg.kv_heads(i), cfg.head_dim(i))
                b_ = read_kv(kv_b[i][j], tables[grp][0], n, cfg.kv_heads(i), cfg.head_dim(i))
                dk = max(dk, float((a_ - b_).abs().max()))
        good = dl == [0.0, 0.0] and dk == 0.0
        ok &= good
        log(
            f"{L}@{s0}: logits max|d| traced-vs-eager {dl}, cache max|d| (layers {check_layers}) {dk} -> {'OK' if good else 'FAIL'}"
        )
    log("TRACE", "PASS" if ok else "FAIL", tr.stats)
    tr.release()
    ttnn.close_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["layers", "model", "resume", "perf", "short", "trace"])
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--cases", default="128@0,256@0,512@0,512@4096,2048@4096,512@32768,2048@32768")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--layers", default="")
    ap.add_argument("--text", default="agentic")
    ap.add_argument("--texts", default="agentic,code,reasoning")
    ap.add_argument("--splits", default="301,128:200,33:64:400")
    ap.add_argument("--lengths", default="128,4096,32768")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ops", action="store_true")
    ap.add_argument("--ops-long", action="store_true", help="per-op breakdown also above 32768 (one extra pass)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", default="base")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--precision", default="", help='weights precision override, e.g. {"wg":"bf16"}')
    args = ap.parse_args()
    if args.mode == "layers" and not args.n and not args.layers:
        args.n = 6
    modes = {"layers": run_layers, "model": run_model, "resume": run_resume, "perf": run_perf, "short": run_short}
    modes["trace"] = run_trace
    modes[args.mode](args)


if __name__ == "__main__":
    main()
