# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC PACK gate on ONE chip (via chips.sh): the packed all-reduce payload (``ttnn/fused/ar_pack``) end to end WITHOUT a ring.

For every B in ``--users``:
  1. producer: a stock DRAM-sharded dense (``qsa_stock.Dense``, the out-projection form of the GDN / QSA mixers) with and without
     ``pack`` -> the packed payload must equal ``pack_torch`` of the unpacked output BIT for BIT (pack is a pure copy);
  2. consumers: ``gr_write`` and the absorbed ``gr_read`` on the packed payload must equal the same programs on the unpacked partial whose
     dead rows (>= B) are zero, bit for bit, ALL rows (the packed consumer zeroes the dead rows);
  3. timing (trace replay, one JSON line): dense + trailing copy vs dense + pack_copy, gr_write unpacked vs packed, absorbed read unpacked vs
     packed (the consumer's gather cost against the all-reduce saving, which needs the ring: ``ring_ar_scaling.py``).
Lone smokes, one new kernel at a time: ``--users 4 --steps 1 --no-perf --stage producer`` (pack_copy), then ``--stage write`` (+ the packed gr_write
reader), then ``--stage read`` (+ the packed absorbed gr_read).  Env: QWEN4_HC_WDTYPE (default bf8).
"""

import argparse
import json
import os
import signal

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"))
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--users", default="4,2,8,16")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--secs", type=float, default=2.0)
ap.add_argument("--no-perf", action="store_true")
ap.add_argument(
    "--stage", default="read", choices=["producer", "write", "read"], help="run the gate up to this consumer"
)
ap.add_argument("--save-pt", default=None, help="dir: save every case's packed payload and consumer outputs as .pt")
ap.add_argument(
    "--compare-pt",
    default=None,
    help="dir of a --save-pt run (the sim): torch.equal of this run's tensors vs the saved ones",
)
stage_n = {"producer": 1, "write": 2, "read": 3}
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev()
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
up = lambda t, shape: ttnn.from_torch(  # noqa: E731
    t.reshape(*shape).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM
)
host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
fo = open(args.out, "a") if args.out else None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


def case_pt(users, step, **t):
    """--save-pt / --compare-pt, one file per (users, step); returns {name: torch.equal vs saved} (None = not comparing)."""
    t = {k: v.bfloat16().contiguous() for k, v in t.items()}
    f = lambda d: os.path.join(d, f"pack_L{args.layer}_u{users}_{args.stage}_s{step}.pt")  # noqa: E731
    if args.save_pt:
        os.makedirs(args.save_pt, exist_ok=True)
        torch.save(t, f(args.save_pt))
    if args.compare_pt:
        ref = torch.load(f(args.compare_pt))
        return {k: torch.equal(v, ref[k]) for k, v in t.items()}
    return None


layout = grr.Layout(dev)
sa = grr.prepare(dev, prepare_from(load_hc_weights(args.layer, "attn")), args.wdtype)
sm = grr.prepare(dev, prepare_from(load_hc_weights(args.layer, "mlp")), args.wdtype)
g0 = torch.Generator().manual_seed(11)
dense = qs.Dense(dev, (torch.randn(2048, 2048, generator=g0) * 0.02).bfloat16(), "bf8", 2, 32)
for users in [int(x) for x in args.users.split(",")]:
    eq = dict(producer=True)
    if stage_n[args.stage] >= 2:
        eq.update(write=True)
    if stage_n[args.stage] >= 3:
        eq.update(read_R=True, read_block=True, read_coef=True)
    vs_ref = {}
    for step in range(args.steps):
        g = torch.Generator().manual_seed(9000 + 100 * users + step)
        x = (torch.randn(1, 1, 32, 2048, generator=g)).bfloat16()
        R = make_residual(3000 + step)
        Rd, xd = up(R, (1, 4, 32, 2048)), up(x, (1, 1, 32, 2048))
        _blk, coef = grr.gr_read(Rd, sa, layout=layout)
        dense.pack = None
        ref = dense(xd)  # unpacked partial [1,1,32,2048] DRAM
        dense.pack = users
        pk = dense(xd)  # packed payload [1,1,32,64 B] DRAM
        dense.pack = None
        ref_h, pk_h = host(ref), host(pk)
        eq["producer"] &= torch.equal(pk_h.bfloat16(), ar_pack.pack_torch(ref_h.bfloat16(), users))
        saved = dict(packed=pk_h, unpacked=ref_h)
        zeroed = ref_h.clone()
        zeroed[:, :, users:] = 0  # what a packed consumer sees
        zd = up(zeroed.bfloat16(), (1, 1, 32, 2048))
        if stage_n[args.stage] >= 2:
            w_ref, w_pk = gr_write(zd, Rd, coef, memory_config=DRAM), gr_write(pk, Rd, coef, memory_config=DRAM)
            eq["write"] &= torch.equal(host(w_ref), host(w_pk))
            saved["write_packed"] = host(w_pk)
        if stage_n[args.stage] >= 3:
            blk_ref, coef_ref, R_ref = grr.gr_read(Rd, sm, layout=layout, absorb=(zd, coef))
            blk, coef2, R_pk = grr.gr_read(Rd, sm, layout=layout, absorb=(pk, coef))
            eq["read_R"] &= torch.equal(host(R_ref), host(R_pk))
            eq["read_block"] &= torch.equal(host(blk_ref), host(blk))
            eq["read_coef"] &= torch.equal(host(coef_ref), host(coef2))
            saved.update(read_R=host(R_pk), read_block=host(blk), read_coef=host(coef2))
        e = case_pt(users, step, **saved)
        if e is not None:
            vs_ref[f"s{step}"] = e
    r = dict(users=users, wdtype=args.wdtype, steps=args.steps, bit_equal=eq, ok=all(eq.values()))
    if args.compare_pt:
        r.update(vs_saved_equal=all(all(v.values()) for v in vs_ref.values()), vs_saved=vs_ref)
    if not args.no_perf and args.stage == "read":
        kw = dict(reps=5, secs=args.secs, min_windows=6, replays=3)

        def t(fn):
            res = trace_time(dev, fn, **kw)
            return res["median_us"], res["min_us"]

        def dense_plain():
            dense.pack = None
            return dense(xd)

        def dense_packed():
            dense.pack = users
            return dense(xd)

        a, b = t(dense_plain), t(dense_packed)
        dense.pack = None
        c, d = t(lambda: gr_write(zd, Rd, coef, memory_config=DRAM)), t(
            lambda: gr_write(pk, Rd, coef, memory_config=DRAM)
        )
        e, f = (
            t(lambda: grr.gr_read(Rd, sm, layout=layout, absorb=(zd, coef))),
            t(lambda: grr.gr_read(Rd, sm, layout=layout, absorb=(pk, coef))),
        )
        r.update(
            dense_copy_us=a[0], dense_pack_us=b[0], dense_copy_min=a[1], dense_pack_min=b[1],
            write_us=c[0], write_packed_us=d[0], absorbed_read_us=e[0], absorbed_read_packed_us=f[0],
            absorbed_read_min=e[1], absorbed_read_packed_min=f[1],
        )  # fmt: skip
    emit(**r)
ttnn.close_mesh_device(dev)
