# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stress probe for the rare non-deterministic corruption in gen_conv2d.

Run with:  CHIP=1 scripts/tt-probe.sh gen_conv2d < tests/ttnn/unit_tests/operations/gen_conv2d/stress_gen_conv2d_debug.py

Inputs are fixed per case and the op is run ITERS times, interleaving the cases (like the golden
suite does). Every output is compared BITWISE against the first output of the same case (the device
result is deterministic for a fixed input), and the first output is checked against torch.
A mismatch is localized to (unit, core, tile-row, subblock) using the op's own plan.

Env knobs:
  STRESS_ITERS   (default 20)
  STRESS_CASES   comma list of case keys (default: all)
  STRESS_FP32    1/0 fp32_dest_acc_en (default 1)
  STRESS_DSTSYNC 1 -> dst_full_sync_en=True
  STRESS_FID     HiFi4|LoFi (default HiFi4)
  STRESS_FRESH   1 -> new random input/weight every iteration (fresh allocations, fresh data);
                 each fresh output is checked against torch (inf / |err| > 2 + 0.02|ref|) and
                 the op is run twice on the same data and compared bitwise.
"""
import os
import time

import torch
import ttnn
from ttnn.operations.gen_conv2d import gen_conv2d_impl as gen_conv2d, prepare_conv2d_weights, prepare_conv2d_bias
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd
from eval.golden_tests.gen_conv2d.helpers import pytorch_gen_conv2d

CASES = {
    # key: (input_shape, C_out, padding(t,b,l,r), bias)
    "c258x256": ((1, 258, 512, 256), 256, (0, 0, 1, 1), False),
    "c514x64": ((1, 514, 1024, 64), 128, (0, 0, 1, 1), False),
    "c514x128": ((1, 514, 1024, 128), 256, (0, 0, 1, 1), False),
    "c258x128": ((1, 258, 512, 128), 256, (0, 0, 1, 1), False),
    "small": ((1, 16, 32, 64), 64, (1, 1, 1, 1), False),
    "c1024b": ((1, 1024, 1024, 128), 64, (1, 1, 1, 1), True),
}

ITERS = int(os.environ.get("STRESS_ITERS", "20"))
SEL = [k for k in os.environ.get("STRESS_CASES", ",".join(CASES)).split(",") if k]
FP32 = os.environ.get("STRESS_FP32", "1") == "1"
DSTSYNC = os.environ.get("STRESS_DSTSYNC", "0") == "1"
FRESH = os.environ.get("STRESS_FRESH", "0") == "1"
FID = getattr(ttnn.MathFidelity, os.environ.get("STRESS_FID", "HiFi4"))

captured = {}
_orig_select = pd.select_plan


def _capture(g, num_cores, *a, **k):
    p = _orig_select(g, num_cores, *a, **k)
    captured["plan"] = p
    captured["g"] = g
    return p


pd.select_plan = _capture

device = ttnn.open_device(device_id=0)
grid = device.compute_with_storage_grid_size()

cfg = ttnn.ComputeConfigDescriptor()
cfg.math_fidelity = FID
cfg.fp32_dest_acc_en = FP32
cfg.math_approx_mode = False
if DSTSYNC:
    cfg.dst_full_sync_en = True
print(f"STRESS cfg fp32={FP32} dstsync={DSTSYNC} fid={FID} iters={ITERS} cases={SEL}", flush=True)


def localize(key, bad_idx):
    p, g = captured[key]
    nhb = -(-g.H_out // p.block_h_out)
    nwb = -(-g.W_out // p.block_w_out)
    nnb = -(-g.N_band_tiles // p.block_n_tiles)
    num_units = g.N * nhb * nwb * g.num_bands * nnb
    _, _, cg1, cg2, u1, u2 = ttnn.split_work_to_cores(grid, num_units, row_wise=True)
    owner = []
    for grp, per in ((cg1, u1), (cg2, u2)):
        if per == 0:
            continue
        for c in ttnn.corerange_to_cores(grp, None, True):
            owner += [(c.x, c.y)] * per
    sb_h, sb_w = pd._subblock(p.block_m_tiles, p.block_n_tiles, FP32)
    stats = {}
    for n, h, w, c in bad_idx:
        hb, wb = h // p.block_h_out, w // p.block_w_out
        m_block = (n * nwb + wb) * nhb + hb
        band = c // g.band_cout
        nblk = (c % g.band_cout) // (p.block_n_tiles * 32)
        unit = (m_block * g.num_bands + band) * nnb + nblk
        valid_w = min(p.block_w_out, g.W_out - wb * p.block_w_out)
        q = (h - hb * p.block_h_out) * valid_w + (w - wb * p.block_w_out)
        mt = q // 32
        nt = ((c % g.band_cout) % (p.block_n_tiles * 32)) // 32
        sb = (mt // sb_h, nt // sb_w)
        k = (unit, owner[unit], mt, nt, sb)
        stats[k] = stats.get(k, 0) + 1
    return stats, (p, num_units, sb_h, sb_w)


def setup(key, seed):
    shape, co, pad, has_bias = CASES[key]
    torch.manual_seed(seed)
    x = torch.randn(shape).to(torch.bfloat16)
    w = torch.randn(co, shape[-1], 3, 3).to(torch.bfloat16)
    b = torch.randn(co).to(torch.bfloat16) if has_bias else None
    ref = pytorch_gen_conv2d(x, w, bias=b, padding=pad).float()
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kw = dict(
        input_shape=shape,
        kernel_size=3,
        padding=pad,
        input_dtype=ttnn.bfloat16,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=tx.memory_config(),
        weight_dtype=ttnn.bfloat16,
        device=device,
    )
    tw = prepare_conv2d_weights(w, **kw)
    tb = prepare_conv2d_bias(b, **kw) if has_bias else None
    return dict(tx=tx, tw=tw, tb=tb, co=co, pad=pad, ref=ref, first=None, fails=0)


state = {key: setup(key, 1234) for key in SEL}

total_bad_runs = 0
t0 = time.time()
for it in range(ITERS):
    for key in SEL:
        if FRESH and it > 0:
            fails = state[key]["fails"]
            for t in ("tx", "tw", "tb"):
                if state[key][t] is not None:
                    state[key][t].deallocate()
            state[key] = setup(key, 1000 + it)
            state[key]["fails"] = fails
            s = state[key]
            y0 = ttnn.to_torch(
                gen_conv2d(
                    s["tx"], s["tw"], 3, out_channels=s["co"], bias=s["tb"], padding=s["pad"], compute_kernel_config=cfg
                )
            )
            yf0 = y0.float()
            err = (yf0 - s["ref"]).abs()
            nbad = int(((err > 2 + 0.02 * s["ref"].abs()) | ~torch.isfinite(yf0)).sum())
            if nbad:
                s["fails"] += 1
                total_bad_runs += 1
                bad_idx = ((err > 2 + 0.02 * s["ref"].abs()) | ~torch.isfinite(yf0)).nonzero().tolist()
                stats, (p, nu, sbh, sbw) = localize(key, bad_idx)
                print(f"REFBAD it={it} {key}: nbad={nbad} inf={int((~torch.isfinite(yf0)).sum())}", flush=True)
                for k, v in sorted(stats.items(), key=lambda kv: -kv[1])[:16]:
                    print(f"   unit={k[0]} core={k[1]} mt={k[2]} nt={k[3]} subblock={k[4]} n={v}", flush=True)
            s["first"] = y0
        s = state[key]
        y_t = gen_conv2d(
            s["tx"], s["tw"], 3, out_channels=s["co"], bias=s["tb"], padding=s["pad"], compute_kernel_config=cfg
        )
        captured[key] = (captured["plan"], captured["g"])
        y = ttnn.to_torch(y_t)
        y_t.deallocate()
        if s["first"] is None:
            yf = y.float()
            ref = s["ref"]
            err = (yf - ref).abs()
            pcc = torch.corrcoef(torch.stack([yf.flatten(), ref.flatten()]))[0, 1].item()
            p = captured[key][0]
            print(
                f"FIRST {key}: pcc={pcc:.6f} maxerr={err.max().item():.3f} inf={int((~torch.isfinite(yf)).sum())} "
                f"plan bh={p.block_h_out} bw={p.block_w_out} bm={p.block_m_tiles} bn={p.block_n_tiles} "
                f"bk={p.block_k_tiles} taps={p.k_block_taps} chunk={p.k_block_chunk_tiles}",
                flush=True,
            )
            s["first"] = y
            continue
        if torch.equal(y.view(torch.int16), s["first"].view(torch.int16)):
            continue
        s["fails"] += 1
        total_bad_runs += 1
        diff = y.view(torch.int16) != s["first"].view(torch.int16)
        bad_idx = diff.nonzero().tolist()
        yf = y.float()
        ninf = int((~torch.isfinite(yf)).sum())
        stats, (p, nu, sbh, sbw) = localize(key, bad_idx)
        print(
            f"MISMATCH it={it} {key}: ndiff={len(bad_idx)} inf={ninf} units={nu} sb=({sbh},{sbw}) "
            f"maxdiff={(yf - s['first'].float()).abs().nan_to_num(1e30).max().item():.3g}",
            flush=True,
        )
        for k, v in sorted(stats.items(), key=lambda kv: -kv[1])[:16]:
            print(f"   unit={k[0]} core={k[1]} mt={k[2]} nt={k[3]} subblock={k[4]} n={v}", flush=True)
        ex = bad_idx[:6]
        print("   samples", [(i, float(yf[tuple(i)]), float(s["first"][tuple(i)])) for i in ex], flush=True)
    if it % 5 == 4:
        print(f"ITER {it+1} done, {time.time()-t0:.0f}s, bad runs so far {total_bad_runs}", flush=True)

print("SUMMARY", {k: state[k]["fails"] for k in SEL}, "iters", ITERS, flush=True)
ttnn.close_device(device)
