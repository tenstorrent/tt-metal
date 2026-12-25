# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device profiler for the text forward (bench path: m.prepare(features, "document") -> m(...)).

    python tests/perf/profile_forward.py --batch 16 --isl 512

Run it without TT_METAL_DEVICE_PROFILER=1: with it the GDN kernels' profiler zones overflow the kernel config
buffer. This tool uses the real-time profiler, which needs no env and no kernel instrumentation: every program's
device start/end timestamps and kernel source paths, keyed by runtime id.

Phases (one process, one device):
  1. build TtPplxContextualEmbedder(device, with_vision=False) with DEVICE_PARAMS and synthetic documents of
     about --isl tokens (several chunks each) prepared by HF's own prepare_inputs, as in tests/perf/bench.py;
  2. --warmup forwards (compile + program cache);
  3. WALL: --wall-iters plain forwards (prepare untimed, forward + synchronize timed, like the bench); the RT records
     of the last one give the sum of program device time, the device busy span (first program start -> last program
     end) and the idle time inside the span (= dispatch / host gaps between programs);
  4. ATTRIB (skip with --no-attrib): one more forward with the ttnn callables wrapped (outermost call) to synchronize
     and wait for the RT records after every top-level ttnn op, so each program is attributed to (op name, module
     context). Wall time of this forward is meaningless (syncs); device times are not affected.
Printed: per op type (count, programs, total µs, %, achieved io GB/s = (input+output tensor bytes) / time, matmul
TF/s), per subsystem, per layer, and the wall vs device summary. A JSON with everything goes to --json (default
./profile_<B>x<S>.json).

Subsystems (innermost module context wins; contexts come from wrapping module methods, see CONTEXT_WRAPS):
  gdn.recurrence  ttnn.transformer.chunk_gated_delta_rule (or anything inside GatedDeltaNet.recurrence if defined)
  gdn.rest        all other ops inside GatedDeltaNet (projections, conv, gates, norm, out proj)
  attn.core       scaled_dot_product_attention and GatedAttention._attention_matmul
  attn.rest       other ops inside GatedAttention (qkv/gate/out proj, q/k norm, rope)
  mlp             ops inside MLP.forward
  norm            ops inside RMSNorm.forward (input/post/final norms)
  residual        other ops of DecoderLayer (the residual adds)
  embed / rope / head / other   embedding lookup, cos/sin gather, pooling + projection + quantize, rest
Program device time = (end - start) / frequency of the RT profiler record (dispatch-observed program duration).
"by kernel" groups programs by their compute kernel source basename (useful for generic_op kernels).
"""

import argparse
import json
import os
import random
import sys
import time
import types
from collections import defaultdict

import torch  # noqa: E402

import ttnn  # noqa: E402


WORDS = (
    "the of and to in is for on that with as by at from this be are or an it was which not have has but "
    "their more were can its also other these into between than over after under system model data design "
    "process energy market policy research network memory signal device report water city history group "
    "results analysis method structure value change local global early modern public private science field "
    "theory practice support level growth course source light power order point state form world"
).split()


# ------------------------------------------------------------------------------------------------ inputs
def make_docs(prep, batch, isl, seed=0):
    """batch documents of ~isl-22 tokens (HF-prepared length; padded rows of 490 / 1002 / 2026 for isl 512 / 1024 /
    2048), 3-8 chunks each, slightly ragged."""
    rng = random.Random(seed)
    docs = []
    for b in range(batch):
        target = isl - 22 - (0 if b == 0 else rng.randint(0, max(1, isl // 100)))
        n_chunks = rng.randint(3, 8)
        words = max(8, int(target / 1.3))
        for _ in range(6):
            per = max(1, words // n_chunks)
            doc = [" ".join(rng.choice(WORDS) for _ in range(per)) + "." for _ in range(n_chunks)]
            n = int(prep.prepare_inputs([doc], "document")["attention_mask"].sum())
            if abs(n - target) <= 4:
                break
            words = max(n_chunks, int(words * target / max(n, 1)))
        docs.append(doc)
    return docs


# ------------------------------------------------------------------------------------------------ contexts
_CTX = []


def _wrap(cls, name, tag_fn):
    fn = getattr(cls, name, None)
    if fn is None or getattr(fn, "_profiler_wrapped", False):
        return False
    if isinstance(cls.__dict__.get(name), staticmethod):
        raw = fn

        def static_wrapper(*a, **k):
            _CTX.append(tag_fn(None))
            try:
                return raw(*a, **k)
            finally:
                _CTX.pop()

        static_wrapper._profiler_wrapped = True
        setattr(cls, name, staticmethod(static_wrapper))
        return True

    def wrapper(self, *a, **k):
        _CTX.append(tag_fn(self))
        try:
            return fn(self, *a, **k)
        finally:
            _CTX.pop()

    wrapper._profiler_wrapped = True
    setattr(cls, name, wrapper)
    return True


def install_contexts(model):
    from models.demos.pplx_embed_v2_context.tt import (
        attention,
        decoder_layer,
        gated_deltanet,
        mlp,
        pooling,
        rms_norm,
    )

    wraps = [
        (decoder_layer.DecoderLayer, "forward", lambda s: f"L{s.layer_idx}"),
        (gated_deltanet.GatedDeltaNet, "forward", lambda s: "gdn"),
        (gated_deltanet.GatedDeltaNet, "recurrence", lambda s: "gdn.recurrence"),
        (attention.GatedAttention, "forward", lambda s: "attn"),
        (attention.GatedAttention, "_attention_matmul", lambda s: "attn.core"),
        (mlp.MLP, "forward", lambda s: "mlp"),
        (rms_norm.RMSNorm, "forward", lambda s: "norm"),
        (pooling.EmbeddingHead, "pool", lambda s: "head"),
        (pooling.EmbeddingHead, "project", lambda s: "head"),
        (pooling.EmbeddingHead, "quantize", lambda s: "head"),
        (pooling.EmbeddingHead, "normalize", lambda s: "head"),
    ]
    done = [f"{c.__name__}.{n}" for c, n, t in wraps if _wrap(c, n, t)]
    # instance-level: rope gather and token embedding are callables held by the model
    for obj, tag in ((model.rope, "rope"), (model.text_model.embedding, "embed")):
        _wrap(type(obj), "forward", lambda s, tag=tag: tag)
    return done


def subsystem(op, ctx):
    tags = [c for c in ctx if not c.startswith("L")]
    inner = tags[-1] if tags else ""
    if "chunk_gated_delta_rule" in op or "gdn.recurrence" in tags:
        return "gdn.recurrence"
    if inner == "norm":
        return "norm"
    if inner == "mlp":
        return "mlp"
    if "attn.core" in tags or ("attn" in tags and ("scaled_dot_product_attention" in op or "sdpa" in op)):
        return "attn.core"
    if "attn" in tags:
        return "attn.rest"
    if "gdn" in tags:
        return "gdn.rest"
    if inner in ("head", "rope", "embed"):
        return inner
    if any(c.startswith("L") for c in ctx):
        return "residual"
    return "other"


def layer_of(ctx):
    for c in ctx:
        if c.startswith("L"):
            return int(c[1:])
    return -1


# ------------------------------------------------------------------------------------------------ profiler
REC = []  # dict per program: rid, start, end (raw ticks), freq (cycles/ns), kernel label
DROPPED = [0]


def _label(srcs):
    names = [os.path.basename(x) for x in srcs]
    comp = [n for n, x in zip(names, srcs) if "compute" in x]
    return (comp or names or ["?"])[0]


def rt_callback(batch):
    for r in batch.records:
        REC.append(
            {
                "rid": r.runtime_id,
                "start": r.start_timestamp,
                "end": r.end_timestamp,
                "freq": r.frequency,
                "kern": _label(r.kernel_sources),
            }
        )
    DROPPED[0] += batch.dropped


def settle(quiet=0.003, cap=1.0):
    """Wait until no RT record arrived for `quiet` s (records stream in from a host thread)."""
    n, t0 = len(REC), time.perf_counter()
    last = t0
    while True:
        time.sleep(0.0005)
        now = time.perf_counter()
        if len(REC) != n:
            n, last = len(REC), now
        elif now - last > quiet or now - t0 > cap:
            return n


_SKIP_PREFIX = ("register_", "get_", "set_", "is_", "open_", "close_", "Read", "Dump", "dump_", "load_", "manage_")
_SKIP = {"deallocate", "synchronize_device", "device", "to_torch", "from_torch", "Tensor", "tracer", "CONFIG"}


_DT_BYTES = {
    "BFLOAT16": 2,
    "FLOAT32": 4,
    "BFLOAT8_B": 1.0625,
    "BFLOAT4_B": 0.5625,
    "UINT32": 4,
    "INT32": 4,
    "UINT16": 2,
    "UINT8": 1,
}


def _tensors(x):
    if isinstance(x, ttnn.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _tensors(v)]
    return []


def _tbytes(t):
    try:
        n = 1
        for d in tuple(t.shape):
            n *= int(d)
        return n * _DT_BYTES.get(str(t.dtype).split(".")[-1], 2)
    except Exception:  # noqa: BLE001
        return 0


def io_cost(name, a, k, out):
    """(DRAM-ish bytes = all input + output tensor bytes, matmul FLOPs) of one op call (approximate)."""
    ins = _tensors(list(a) + list(k.values()))
    outs = _tensors(out)
    nbytes = sum(_tbytes(t) for t in ins + outs)
    flops = 0
    if name.split(".")[-1] in ("linear", "matmul", "minimal_matmul") and ins and outs:
        a0 = ins[0]
        kdim = int(tuple(a0.shape)[-1])
        if isinstance(a[0], (list, tuple)):  # fused concat over K
            kdim = sum(int(tuple(t.shape)[-1]) for t in a[0])
        nout = 1
        for d in tuple(outs[0].shape):
            nout *= int(d)
        flops = 2 * nout * kdim * (2 if k.get("fuse_swiglu") else 1)
    return nbytes, flops


LEDGER = {"persist": set()}  # buffer addresses of tensors held by the model (weights, constants)


def _loc(t):
    try:
        bt = str(t.memory_config().buffer_type)
        return "L1" if "L1" in bt else ("DRAM" if "DRAM" in bt else bt)
    except Exception:  # noqa: BLE001
        return "?"


def _addr(t):
    try:
        return int(t.buffer_address())
    except Exception:  # noqa: BLE001
        return -1


def _tdesc(t):
    """(bytes, 'L1'|'DRAM'|'?', buffer address, persistent) of one tensor."""
    ad = _addr(t)
    return (int(_tbytes(t)), _loc(t), ad, ad in LEDGER["persist"] and ad >= 0)


def collect_persistent(root, max_depth=6):
    """Buffer addresses of every device tensor reachable from the model object (weights, rope tables, constants)."""
    seen, out = set(), set()

    def walk(o, d):
        if id(o) in seen or d > max_depth:
            return
        seen.add(id(o))
        if isinstance(o, ttnn.Tensor):
            ad = _addr(o)
            if ad >= 0:
                out.add(ad)
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, d + 1)
        elif isinstance(o, (list, tuple, set)):
            for v in o:
                walk(v, d + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, (type, types.ModuleType)):
            for v in vars(o).values():
                walk(v, d + 1)

    walk(root, 0)
    return out


def _fidelity(k):
    ck = (k or {}).get("compute_kernel_config")
    try:
        return str(ck.math_fidelity).split(".")[-1]
    except Exception:  # noqa: BLE001
        return ""


def _sdpa_flops(a, k):
    ts = _tensors(list(a) + list((k or {}).values()))
    if len(ts) < 2:
        return 0
    q, kk = tuple(ts[0].shape), tuple(ts[1].shape)
    if len(q) != 4 or len(kk) != 4:
        return 0
    return 4 * q[0] * q[1] * q[2] * kk[2] * q[3]  # QK^T + PV


def patch_ttnn(pre, post):
    """Wrap the public callables of ttnn / ttnn.transformer / ttnn.experimental (fast runtime mode has no op hooks).
    Only the outermost call is reported. Returns a restore() function."""
    saved, depth = [], [0]
    mods = [ttnn] + [getattr(ttnn, n) for n in ("transformer", "experimental") if hasattr(ttnn, n)]
    for parent in list(mods[1:]):  # one level deeper: ttnn.experimental.kda, ttnn.transformer.*, ...
        for n in dir(parent):
            sub = getattr(parent, n, None)
            if isinstance(sub, types.ModuleType) and sub.__name__.startswith("ttnn") and sub not in mods:
                mods.append(sub)
    for mod in mods:
        for name in dir(mod):
            if name.startswith("_") or name in _SKIP or name.startswith(_SKIP_PREFIX):
                continue
            obj = getattr(mod, name, None)
            if obj is None or isinstance(obj, (types.ModuleType, type)) or not callable(obj):
                continue
            qual = f"{mod.__name__}.{name}"

            def make(obj=obj, qual=qual):
                def w(*a, **k):
                    depth[0] += 1
                    try:
                        if depth[0] == 1:
                            pre(qual, a, k)
                        out = obj(*a, **k)
                        if depth[0] == 1:
                            post(qual, a, k, out)
                        return out
                    finally:
                        depth[0] -= 1

                return w

            setattr(mod, name, make())
            saved.append((mod, name, obj))

    def restore():
        for mod, name, obj in saved:
            setattr(mod, name, obj)

    return restore


def dur_ns(p):
    return (p["end"] - p["start"]) / p["freq"]


def span_stats(progs):
    good = sorted((p for p in progs if p["end"] > p["start"]), key=lambda p: p["start"])
    if not good:
        return None
    f = good[0]["freq"]
    span = (max(p["end"] for p in good) - good[0]["start"]) / f
    busy, cur_s, cur_e, gaps = 0.0, good[0]["start"], good[0]["end"], []
    for p in good[1:]:
        if p["start"] > cur_e:
            busy += cur_e - cur_s
            gaps.append((p["start"] - cur_e) / f)
            cur_s, cur_e = p["start"], p["end"]
        else:
            cur_e = max(cur_e, p["end"])
    busy = (busy + cur_e - cur_s) / f
    gaps.sort(reverse=True)
    return {
        "freq_cyc_per_ns": f,
        "span_us": span / 1e3,
        "busy_us": busy / 1e3,
        "idle_us": (span - busy) / 1e3,
        "n_gaps": len(gaps),
        "median_gap_us": gaps[len(gaps) // 2] / 1e3 if gaps else 0.0,
        "top_gaps_us": [round(g / 1e3, 1) for g in gaps[:5]],
    }


def ledger(records, calls):
    """Per-call DRAM/L1 bytes split into persistent (weights/constants) reads, activation reads, writes; printed
    per layer type (op sequence averaged over the layers of that type) and returned for the JSON."""
    op_recs = [r for r in records if not r[0].startswith("<")]
    if len(op_recs) != len(calls):
        print(f"[ledger] WARNING records {len(op_recs)} != calls {len(calls)}", flush=True)
    rows = []
    for (name, ctx, progs, _nb, _fl), (_n2, _c2, ins, outs, fid, fl) in zip(op_recs, calls):
        us = sum(dur_ns(p) for p in progs) / 1e3
        out_addr = {o[2] for o in outs if o[2] >= 0}
        gen = "generic_op" in name
        rd_w = rd_a = l1_r = 0
        seen = set()
        for b, loc, ad, pers in ins:
            if ad >= 0 and ad in seen:
                continue
            seen.add(ad)
            if gen and ad in out_addr:
                continue  # pre-allocated output of a generic_op: written, not read
            if loc == "L1":
                l1_r += b
            elif pers:
                rd_w += b
            else:
                rd_a += b
        wr = sum(b for b, loc, *_ in outs if loc != "L1")
        l1_w = sum(b for b, loc, *_ in outs if loc == "L1")
        lay = layer_of(ctx)
        rows.append(
            {
                "op": name.replace("ttnn.", ""),
                "sub": subsystem(name, ctx),
                "layer": lay,
                "us": us,
                "rd_w": rd_w,
                "rd_a": rd_a,
                "wr": wr,
                "l1_r": l1_r,
                "l1_w": l1_w,
                "flops": fl,
                "fid": fid,
            }
        )
    # group per layer type, by ordinal within the layer
    per_layer = defaultdict(list)
    for r in rows:
        per_layer[r["layer"]].append(r)
    out = {"rows": rows, "types": {}}
    for tname, layers in (
        ("gdn", [l for l in per_layer if l >= 0 and l % 2 == 0]),
        ("attn", [l for l in per_layer if l >= 0 and l % 2 == 1]),
    ):
        if not layers:
            continue
        seqs = [per_layer[l] for l in sorted(layers)]
        n = len(seqs[0])
        if any(len(q) != n or [x["op"] for x in q] != [x["op"] for x in seqs[0]] for q in seqs):
            print(
                f"[ledger] {tname}: op sequences differ across layers; using layer {sorted(layers)[-1]} only",
                flush=True,
            )
            seqs = [per_layer[sorted(layers)[-1]]]
            n = len(seqs[0])
        agg = []
        for i in range(n):
            col = [q[i] for q in seqs]
            a = {k: sum(c[k] for c in col) / len(col) for k in ("us", "rd_w", "rd_a", "wr", "l1_r", "l1_w", "flops")}
            a.update(op=col[0]["op"], sub=col[0]["sub"], fid="/".join(sorted({c["fid"] for c in col if c["fid"]})))
            agg.append(a)
        out["types"][tname] = {"layers": sorted(layers), "ops": agg}
        print(
            f"[ledger] {tname} layer (avg of {len(seqs)}): i op sub µs | DRAM MB rd_w rd_act wr | L1 MB r w | GFLOP fid"
        )
        for i, a in enumerate(agg):
            print(
                f"[ledger] {tname} {i:2d} {a['op'][:34]:34s} {a['sub']:14s} {a['us']:7.1f} | {a['rd_w'] / 1e6:6.2f} "
                f"{a['rd_a'] / 1e6:7.2f} {a['wr'] / 1e6:7.2f} | {a['l1_r'] / 1e6:6.2f} {a['l1_w'] / 1e6:6.2f} | "
                f"{a['flops'] / 1e9:7.1f} {a['fid']}"
            )
    top = [r for r in rows if r["layer"] < 0]
    print(
        "[ledger] outside layers: "
        + " ; ".join(
            f"{r['op'][:28]}({r['sub']}) {r['us']:.0f}µs rdw{r['rd_w'] / 1e6:.1f} rda{r['rd_a'] / 1e6:.1f} wr{r['wr'] / 1e6:.1f}MB"
            for r in top
        ),
        flush=True,
    )
    tot = {k: sum(r[k] for r in rows) for k in ("us", "rd_w", "rd_a", "wr", "flops")}
    print(
        f"[ledger] TOTAL {tot['us'] / 1e3:.2f} ms | DRAM rd weights/const {tot['rd_w'] / 1e9:.3f} GB, rd act "
        f"{tot['rd_a'] / 1e9:.3f} GB, wr {tot['wr'] / 1e9:.3f} GB | {tot['flops'] / 1e12:.2f} TFLOP",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--isl", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--wall-iters", type=int, default=3)
    ap.add_argument("--no-attrib", action="store_true")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--json", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trace", action="store_true", help="WALL pass eager too (model.use_trace = False)")
    a = ap.parse_args()

    import models.demos.pplx_embed_v2_context.demo.embedding_model as em

    params = dict(getattr(em, "DEVICE_PARAMS", {}) or {})
    device = ttnn.open_device(device_id=0, **params)
    handle = None
    try:
        g = device.compute_with_storage_grid_size()
        print(f"[prof] grid {g.x}x{g.y} ({g.x * g.y} cores), device params {params}", flush=True)
        t0 = time.perf_counter()
        emb = em.TtPplxContextualEmbedder(device, with_vision=False)
        m = emb.model
        if a.no_trace and hasattr(m, "use_trace"):
            m.use_trace = False
        print(f"[prof] WALL pass trace: {getattr(m, 'use_trace', False)}", flush=True)
        prep = emb.inputs
        docs = make_docs(prep, a.batch, a.isl, a.seed)
        feats = prep.prepare_inputs(docs, "document")
        ntok = int(feats["attention_mask"].sum())
        print(
            f"[prof] setup {time.perf_counter() - t0:.1f}s; B={a.batch} ISL={a.isl}: padded len "
            f"{feats['input_ids'].shape[1]}, valid tokens {ntok}, chunks {int(feats['chunk_mask'].sum())}",
            flush=True,
        )

        def fwd():
            inputs = m.prepare(feats, "document")
            ttnn.synchronize_device(device)
            t = time.perf_counter()
            vec, proj = m(inputs, return_projected=True)
            ttnn.synchronize_device(device)
            dt = time.perf_counter() - t
            ttnn.deallocate(vec)
            ttnn.deallocate(proj)
            inputs.deallocate()
            return dt

        rt_active = bool(ttnn.device.IsProgramRealtimeProfilerActive())
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(rt_callback)
        print(f"[prof] realtime profiler active: {rt_active}", flush=True)
        for i in range(a.warmup):
            t = time.perf_counter()
            fwd()
            print(f"[prof] warmup {i}: {time.perf_counter() - t:.2f}s", flush=True)

        walls = []
        for i in range(a.wall_iters):
            settle(0.2, 5.0)
            first = len(REC)
            walls.append(fwd())
        settle(0.3, 10.0)
        wall_progs = REC[first:]
        wall = min(walls)
        sum_k = sum(dur_ns(p) for p in wall_progs) / 1e3
        sp = span_stats(wall_progs)
        print(
            f"[prof] WALL B={a.batch} S={a.isl}: forward {wall * 1e3:.2f} ms (min of {[round(w * 1e3, 1) for w in walls]})"
            f" = {ntok / wall:,.0f} tok/s | last forward: {len(wall_progs)} programs, sum device {sum_k / 1e3:.2f} ms"
            f" (dropped records so far {DROPPED[0]})",
            flush=True,
        )
        if sp:
            print(
                f"[prof] device span {sp['span_us'] / 1e3:.2f} ms, busy {sp['busy_us'] / 1e3:.2f} ms, idle-in-span "
                f"{sp['idle_us'] / 1e3:.2f} ms over {sp['n_gaps']} gaps (median {sp['median_gap_us']:.1f} µs, top "
                f"{sp['top_gaps_us']} µs); last wall - span = {(walls[-1] * 1e3 - sp['span_us'] / 1e3):.2f} ms",
                flush=True,
            )
        result = {
            "batch": a.batch,
            "isl": a.isl,
            "tokens": ntok,
            "wall_ms": wall * 1e3,
            "walls_ms": [w * 1e3 for w in walls],
            "programs": len(wall_progs),
            "sum_device_ms": sum_k / 1e3,
            "span": sp,
            "grid": [g.x, g.y],
        }

        if not a.no_attrib:
            if hasattr(m, "use_trace"):
                m.use_trace = False  # attribution needs the eager forward (per-op sync)
            wrapped = install_contexts(m)
            print(f"[prof] contexts: {', '.join(wrapped)}", flush=True)
            state = {"busy": False}
            skip = {"ttnn.deallocate"}
            records = []  # (op, ctx tuple, programs)
            calls = []  # per call: (op, ctx, ins, outs, fidelity, flops), parallel to the non-gap records
            LEDGER["persist"] = collect_persistent(m)
            print(f"[prof] ledger: {len(LEDGER['persist'])} persistent device buffers", flush=True)

            mark = {"n": 0}

            def pre_hook(name, a=(), k=None):
                if state["busy"] or name in skip:
                    return None
                state["busy"] = True
                try:
                    mark["ins"] = [_tdesc(t) for t in _tensors(list(a) + list((k or {}).values()))]
                    mark["fid"] = _fidelity(k)
                    ttnn.synchronize_device(device)
                    mark["n"] = settle(0.003, 0.5)
                    if mark["n"] > mark.get("last_end", mark["n"]):
                        records.append(("<between ops>", tuple(_CTX), REC[mark["last_end"] : mark["n"]], 0, 0))
                finally:
                    state["busy"] = False
                return None

            def post_hook(name, a=(), k=None, out=None):
                if state["busy"] or name in skip:
                    return None
                state["busy"] = True
                try:
                    ttnn.synchronize_device(device)
                    n = settle(0.004, 0.5)
                    if n > mark["n"]:
                        nb, fl = io_cost(name, a, k or {}, out)
                        if "scaled_dot_product_attention" in name:
                            fl = _sdpa_flops(a, k)
                        outs = [_tdesc(t) for t in _tensors(out)]
                        calls.append((name, tuple(_CTX), mark.get("ins", []), outs, mark.get("fid", ""), fl))
                        records.append((name, tuple(_CTX), REC[mark["n"] : n], nb, fl))
                    mark["last_end"] = n
                finally:
                    state["busy"] = False
                return None

            inputs = m.prepare(feats, "document")
            ttnn.synchronize_device(device)
            mark["last_end"] = settle(0.2, 5.0)
            start_attr = mark["last_end"]
            restore = patch_ttnn(pre_hook, post_hook)
            try:
                vec, proj = m(inputs, return_projected=True)
            finally:
                restore()
            ttnn.synchronize_device(device)
            end_attr = settle(0.3, 10.0)
            if end_attr > mark["last_end"]:
                records.append(("<unattributed tail>", (), REC[mark["last_end"] : end_attr], 0, 0))
            ttnn.deallocate(vec)
            ttnn.deallocate(proj)
            inputs.deallocate()
            by_kern = defaultdict(lambda: [0, 0.0])
            for p in REC[start_attr:end_attr]:
                by_kern[p["kern"]][0] += 1
                by_kern[p["kern"]][1] += dur_ns(p) / 1e3

            by_op = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])  # calls, programs, us, bytes, flops
            by_sub = defaultdict(lambda: [0, 0.0])
            by_layer = defaultdict(float)
            by_sub_op = defaultdict(float)
            total = 0.0
            for name, ctx, progs, nb, fl in records:
                us = sum(dur_ns(p) for p in progs) / 1e3
                total += us
                short = name.replace("ttnn.", "")
                by_op[short][0] += 1
                by_op[short][1] += len(progs)
                by_op[short][2] += us
                by_op[short][3] += nb
                by_op[short][4] += fl
                s = subsystem(name, ctx)
                by_sub[s][0] += len(progs)
                by_sub[s][1] += us
                by_sub_op[(s, short)] += us
                by_layer[layer_of(ctx)] += us
            print(
                f"[prof] ATTRIB device kernel total {total / 1e3:.2f} ms in {sum(v[1] for v in by_op.values())} "
                f"programs ({len(records)} op calls)",
                flush=True,
            )
            print(f"{'op':44s} {'calls':>6s} {'progs':>6s} {'total_µs':>11s} {'%':>6s} {'io_GB/s':>8s} {'TF/s':>6s}")
            for op, (c, n, us, nb, fl) in sorted(by_op.items(), key=lambda kv: -kv[1][2])[: a.top]:
                gbs = nb / (us * 1e3) if us > 0 else 0.0
                tfs = fl / (us * 1e6) if us > 0 and fl else 0.0
                print(f"{op[:44]:44s} {c:6d} {n:6d} {us:11.1f} {100 * us / total:6.2f} {gbs:8.0f} {tfs:6.1f}")
            print(f"{'subsystem':20s} {'progs':>6s} {'total_µs':>11s} {'%':>6s}   top ops")
            for s, (n, us) in sorted(by_sub.items(), key=lambda kv: -kv[1][1]):
                tops = sorted(((o, v) for (ss, o), v in by_sub_op.items() if ss == s), key=lambda kv: -kv[1])[:4]
                tops_s = ", ".join(f"{o} {v / 1e3:.2f}ms" for o, v in tops)
                print(f"{s:20s} {n:6d} {us:11.1f} {100 * us / total:6.2f}   {tops_s}")
            print(f"{'by compute kernel':44s} {'progs':>6s} {'total_µs':>11s} {'%':>6s}")
            for k, (n, us) in sorted(by_kern.items(), key=lambda kv: -kv[1][1])[: a.top // 2]:
                print(f"{k[:44]:44s} {n:6d} {us:11.1f} {100 * us / total:6.2f}")
            print("per layer (ms): " + " ".join(f"{k}:{v / 1e3:.2f}" for k, v in sorted(by_layer.items())))
            result.update(
                {
                    "attrib_total_ms": total / 1e3,
                    "by_op": {
                        k: {"calls": v[0], "programs": v[1], "us": v[2], "io_bytes": v[3], "flops": v[4]}
                        for k, v in by_op.items()
                    },
                    "by_subsystem": {k: {"programs": v[0], "us": v[1]} for k, v in by_sub.items()},
                    "by_subsystem_op": {f"{s}|{o}": v for (s, o), v in by_sub_op.items()},
                    "by_layer_us": {str(k): v for k, v in by_layer.items()},
                    "by_kernel": {k: {"programs": v[0], "us": v[1]} for k, v in by_kern.items()},
                }
            )
            result["ledger"] = ledger(records, calls)
        path = a.json or f"profile_{a.batch}x{a.isl}.json"
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        print(f"[prof] json -> {os.path.abspath(path)}", flush=True)
    finally:
        try:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        except Exception:  # noqa: BLE001
            pass
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
