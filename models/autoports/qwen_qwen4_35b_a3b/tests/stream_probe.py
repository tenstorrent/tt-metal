# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Residual stream at the last K positions of the 32K `long` prompt, prefill-built vs decode-built (B 1, slot 0, the
served generator path), per layer and stage, against the fp32 reference of tests/stream_probe_ref.py: where the two
builds separate.

prefill-built (pf): the served prefill (1024-token chunks); in the final chunk every GR call is followed by a readback
of r (updated in place: the attn GR's r = the layer's input incl. the previous layer's deferred MoE inject and the PLE;
the mlp GR's r = after the attention / GDN inject) and of the GR output x; the layer's output = the next layer's input
(PLE layer: the flush before the PLE; last layer: the final flush). No change to the ops or their order (rec=None).
decode-built (dec): prefill --build-p0 tokens, then teacher-forced decode (device sampling, traced) up to P - K; the
steps at P - K .. P - 1 run the same layer programs one at a time (DecodeStack.run order) with the stream read after
each program (chip 0, row 0).
  SNAPSHOT=1 tools/devjob.sh stream_probe 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.stream_probe \
     --out /home/ubuntu/bringup/ref/stream_probe/dev_long_K16.pt
"""

import argparse
import time
import types

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_accuracy import MAXB, Row, load_ref, prefill_row
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import rows_of

P = 32768


def hook_prefill(pf, K, out):
    """instance-level wrappers: readbacks in the chunk that ends at P (out[L][stage] = [K, W])"""
    ctx = types.SimpleNamespace(on=False, S=0, L=None, prev=None)
    o_layer, o_gr, o_flush = pf.layer, pf.gr, pf.flush_inject

    def put(L, k, v):
        out.setdefault(L, {})[k] = v[-K:].clone()

    def layer(L, r, ids, S, pos0, carry, slot=0, rec=None):
        ctx.on, ctx.S, ctx.L = pos0 + S == P, S, L
        return o_layer(L, r, ids, S, pos0, carry, slot=slot, rec=rec)

    def gr(r, key, *a, **k):
        x, c = o_gr(r, key, *a, **k)
        if ctx.on and isinstance(key, tuple):
            L, kind = key
            ttnn.synchronize_device(pf.mesh)
            put(L, "in" if kind == "attn" else "mid", pf.stream_rows(r, ctx.S))
            put(L, "attn_x" if kind == "attn" else "mlp_x", rows_of(x, ctx.S))
        return x, c

    def flush(r):
        had = getattr(pf, "_pend", None) is not None
        r = o_flush(r)
        if ctx.on and had:  # the deferred MoE inject of the layer before (PLE layer or after the last layer)
            ttnn.synchronize_device(pf.mesh)
            put(ctx.L if ctx.L == max(pf.layers) else ctx.L - 1, "out_flush", pf.stream_rows(r, ctx.S))
        return r

    pf.layer, pf.gr, pf.flush_inject = layer, gr, flush


def hook_decode(ds, out):
    """ds.replay -> the programs one at a time with a stream readback after each while out['on'] is set"""
    o_replay = ds.replay

    def replay(blocking=False):
        if not out.get("on"):
            return o_replay(blocking=blocking)
        p = out["pos"]
        for (kind, L), prog in zip(ds.keys, ds.programs):
            prog.run()
            ttnn.synchronize_device(ds.mesh)
            out.setdefault((kind, L), {})[p] = ds.stream.get(0)[0].clone()

    ds.replay = replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--builds", default="pf,dec")
    ap.add_argument("--build-p0", type=int, default=16)
    a = ap.parse_args()
    ids, pos, p0 = load_ref("long")
    assert p0 == P
    maxlen = max(len(ids), max(GC.PREFILL_BUCKETS))
    nvb = -(-(maxlen + 64) // GC.VB) + 8
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    res = dict(K=a.K, P=P)
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=-(-(maxlen + 64) // GC.VB) * GC.VB)
        gen.allocate(specs(nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[probe] generator ready in {time.time() - t0:.0f} s", flush=True)
        for build in a.builds.split(","):
            t1 = time.time()
            row = Row("long", ids, pos, P, Alloc(nvb))
            if build == "pf":
                pfo = {}
                hook_prefill(gen.pf, a.K, pfo)
                prefill_row(gen, 1, row, 0, P)
                res["pf"] = pfo
                print(f"[probe] pf: {len(pfo)} layers, stages {sorted({k for v in pfo.values() for k in v})} "
                      f"({time.time() - t1:.0f} s)", flush=True)  # fmt: skip
                gen.pf.layer = type(gen.pf).layer.__get__(gen.pf)  # unhook
                gen.pf.gr = type(gen.pf).gr.__get__(gen.pf)
                gen.pf.flush_inject = type(gen.pf).flush_inject.__get__(gen.pf)
                continue
            dec = {}
            hook_decode(gen.ds, dec)
            prefill_row(gen, 1, row, 0, a.build_p0)
            sp = types.SimpleNamespace(temperature=[0.0], top_k=[1], top_p=[1.0], seed=[1])
            pt = torch.zeros(1, MAXB, dtype=torch.int32)
            pt[0] = row.pt[0]
            for p in range(a.build_p0, P):
                dec["on"], dec["pos"] = p >= P - a.K, p
                tok = torch.tensor([[ids[p]]], dtype=torch.int64)
                gen.decode(tok, torch.tensor([p]), pt, sp, reload_inputs=True, reload_page_table=p == a.build_p0,
                           reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
                if (p - a.build_p0) % 4000 == 0:
                    print(f"[probe] dec step at {p} ({time.time() - t1:.0f} s)", flush=True)
            ttnn.synchronize_device(mesh)
            dec.pop("on"), dec.pop("pos")
            res["dec"] = {k: torch.stack([v[p] for p in range(P - a.K, P)]) for k, v in dec.items()}
            gen.ds.replay = type(gen.ds).replay.__get__(gen.ds)
            print(f"[probe] dec: {len(res['dec'])} programs ({time.time() - t1:.0f} s)", flush=True)
        torch.save(res, a.out)
        print(f"[probe] wrote {a.out}", flush=True)
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)


if __name__ == "__main__":
    main()
