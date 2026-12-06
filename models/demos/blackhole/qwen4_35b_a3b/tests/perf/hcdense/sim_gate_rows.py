# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC HC-read step 1, row-limited gate (``QWEN4_HC_GATE_ROWS``, ``gr_read(..., gate_rows=n)``) on ONE device (the ttsim simulator or a chip).

For real layer weights, live-row counts n (a prefix of the 32-row tile) and two kinds of dead rows (random: adversarial, or zero: what the MTP V2 round carries), the plain read and the
absorbed read run with ``gate_rows=None`` (full tile: the reference) and ``gate_rows=n`` and are compared bit for bit:

  live rows   block[:n] and coef[:, :n] equal (torch.equal)      <- the gate;  R' equal on ALL rows (R' does not depend on the gate)
  dead rows   block[n:] and coef[:, n:] FINITE (the 0/1 shift / perm / fill matmuls read dead rows with coefficient 0: a NaN / Inf there would poison live rows); their magnitude vs the
              full-tile gate is reported (max |.|): the limited gate leaves the matmul PRE-ACTIVATION there (no sigmoid), the full gate leaves sigmoid(.) * nws
  poison      ``--poison``: before every kernel launch the whole free L1 of every bank is filled with NaN (a freed pad buffer), so any CB page / DST row the kernels read without having
              written would turn the output into NaN; the limited and the full read must both stay finite on every row (finite dead rows = never stale)

    PYTHONPATH=<worktree> bin/sim.sh run b2-hcdense -t 3000 -- python sim_gate_rows.py --rows 4,8,16,17 [--poison] [--out X.jsonl]
Exit 1 if any live row differs, any dead row is non-finite, or R' differs."""
import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="20")
ap.add_argument("--rows", default="1,3,4,5,8,12,16,17,24,32", help="live-row counts (gate_rows)")
ap.add_argument("--dead", default="random,zero")
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"))
ap.add_argument("--poison", action="store_true", help="NaN-fill all free L1 before every launch")
ap.add_argument("--poison-rows", default="4,8,16", help="the rows the poison pass runs (it is slow)")
ap.add_argument(
    "--poison-check",
    action="store_true",
    help="positive control of the poison: after a poison pass, an UNINITIALISED L1 buffer of the whole free range must read back all NaN (the CB region is NaN)",
)
ap.add_argument("--no-absorb", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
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


_nan = []


def poison():
    """Fill every free L1 byte of every bank with NaN (bf16 0x7FC0) and free it again: the kernels' CBs land on poisoned memory."""
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    free = int(mv.total_bytes_free_per_bank) // 64 * 64
    grid = dev.compute_with_storage_grid_size()
    banks = grid.x * grid.y
    if not _nan or _nan[0].shape[-1] != free // 2:
        _nan[:] = [torch.full((1, 1, banks, free // 2), float("nan")).bfloat16()]
    t = ttnn.from_torch(_nan[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1)
    ttnn.synchronize_device(dev)
    ttnn.deallocate(t)
    return free


def read(R, state, layout, n, absorb=None, pois=False):
    if pois:
        poison()
    out = grr.gr_read(R, state, layout=layout, absorb=absorb, gate_rows=n)
    return [host(t) for t in out]


def maxabs(x):
    f = x[torch.isfinite(x)]
    return float(f.abs().max()) if f.numel() else 0.0


layout = grr.Layout(dev)
ok = True
if args.poison_check:
    free = poison()
    banks = dev.compute_with_storage_grid_size()
    banks = banks.x * banks.y
    blank = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, banks, free // 2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, L1
    )
    nan_frac = float(torch.isnan(host(blank)).float().mean())
    emit(ev="poison_check", free_bytes_per_bank=free, nan_fraction=nan_frac, ok=nan_frac == 1.0)
    ok &= nan_frac == 1.0
    ttnn.deallocate(blank)
for layer in [int(x) for x in args.layers.split(",")]:
    sa = grr.prepare(dev, prepare_from(load_hc_weights(layer, "attn")), args.wdtype)
    sm = grr.prepare(dev, prepare_from(load_hc_weights(layer, "mlp")), args.wdtype)
    for dead in args.dead.split(","):
        R = make_residual(3000 + layer)
        g = torch.Generator().manual_seed(9100 + layer)
        red = (torch.randn(1, 1, 32, 2048, generator=g) * 3).bfloat16()
        Rd, redd = up(R, (1, 4, 32, 2048)), up(red, (1, 1, 32, 2048))
        for n in [int(x) for x in args.rows.split(",")]:
            if dead == "zero" and n < 32:
                Rz, rz = R.clone(), red.clone()
                Rz[:, n:] = 0
                rz[:, :, n:] = 0
                Rd_n, redd_n = up(Rz, (1, 4, 32, 2048)), up(rz, (1, 1, 32, 2048))
            else:
                Rd_n, redd_n = Rd, redd
            pois = args.poison and n in [int(x) for x in args.poison_rows.split(",")]
            gr = grr.gate_params(n)
            r = dict(ev="case", layer=layer, dead=dead, n=n, gate_r=gr[0], gate_it=gr[1], poison=pois)
            # plain read (attn weights)
            bf, cf = read(Rd_n, sa, layout, None, pois=pois)[:2]
            bl, cl = read(Rd_n, sa, layout, n, pois=pois)[:2]
            cases = [("plain", bf, cf, bl, cl, None, None)]
            if not args.no_absorb:  # absorbed read (mlp weights), coef_prev = the plain read's coef
                cprev = ttnn.from_torch(
                    cf.reshape(1, 1, 1, 128),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=DRAM,
                )
                af = read(Rd_n, sm, layout, None, absorb=(redd_n, cprev), pois=pois)
                al = read(Rd_n, sm, layout, n, absorb=(redd_n, cprev), pois=pois)
                cases.append(("absorbed", af[0], af[1], al[0], al[1], af[2], al[2]))
            for name, b0, c0, b1, c1, r0, r1 in cases:
                b0, b1 = b0.reshape(32, 2048), b1.reshape(32, 2048)
                c0, c1 = c0.reshape(4, 32), c1.reshape(4, 32)
                live_eq = torch.equal(b0[:n], b1[:n]) and torch.equal(c0[:, :n], c1[:, :n])
                fin = bool(torch.isfinite(b1).all() and torch.isfinite(c1).all()) and bool(torch.isfinite(b0).all())
                r_eq = True if r0 is None else torch.equal(r0, r1)
                r[name] = dict(
                    live_equal=live_eq,
                    all_finite=fin,
                    R_equal=r_eq,
                    dead_max_full=round(max(maxabs(b0[n:]), maxabs(c0[:, n:])), 3) if n < 32 else None,
                    dead_max_limited=round(max(maxabs(b1[n:]), maxabs(c1[:, n:])), 3) if n < 32 else None,
                    dead_rows_equal=bool(torch.equal(b0[n:], b1[n:])) if n < 32 else None,
                )
                ok &= live_eq and fin and r_eq
            emit(**r)
emit(ev="done", ok=ok)
ttnn.close_mesh_device(dev)
raise SystemExit(0 if ok else 1)
