#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""numeric_dram.py: the x/w/y-in-DRAM numeric readback, a module (no command line).

The C4n heavy matmul with x, w and y all in DRAM (x 2048x8192, w 8192x16384, y 2048x16384, 512 tile columns), back
to back on every chip of an open mesh (no fabric, no ETH link), with a readback of the last output every few matmuls.
Each chip's output is compared bit for bit with the output most chips agree on (all chips get the same inputs).
rw_burst() is the numeric pinpoint's rw split. rw_check() runs the same burst on an open mesh: G3, the
readback after load chunk 1 (chunk_load.py --rw-after).
"""
import os
import sys

# the sibling programs, also when run or imported through a link
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import time

M, K, N = 2048, 8192, 16384  # the C4n shape (the pinpoint's 'heavy')
FLOP = 2 * M * K * N


def majority(torch, got):
    reps = []
    for i, t in enumerate(got):
        for rep in reps:
            if torch.equal(rep[0], t):
                rep[1].append(i)
                break
        else:
            reps.append((t, [i]))
    return max(reps, key=lambda x: len(x[1]))[0]


def rw_burst(ttnn, torch, mesh, on_check, burst_s, wall_s, per_check=8, seed=1197000, stop=None, check_s=0.0):
    """Back-to-back x/w/y-in-DRAM matmuls on every chip, in batches of per_check with a device sync after each; after the
    first batch, then once at least check_s s of load passed since the last check, and at the end, on_check(got, gold,
    t_load) with got the per-chip int16 outputs (M x N) and gold the majority. Ends at burst_s s of load (readbacks excluded) or wall_s s of
    wall clock, or when stop() is true. Returns dict(checks, matmuls, load_s, wall_s, tflops) (TFLOP/s per chip)."""
    D = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, sc=1.0: (torch.randn(*s, generator=g, dtype=torch.float32) * sc).to(torch.bfloat16)
    up = lambda t: ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=D,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    xh, wh = up(rn(1, 1, M, K)), up(rn(1, 1, K, N, sc=0.02))
    ttnn.synchronize_device(mesh)
    t0 = time.monotonic()
    paused, nmm, checks, y, last = 0.0, 0, 0, None, None
    try:
        while time.monotonic() - t0 - paused < burst_s and time.monotonic() - t0 < wall_s and not (stop and stop()):
            for _ in range(per_check):
                old, y = y, ttnn.matmul(xh, wh, memory_config=D)
                nmm += 1
                if old is not None:
                    ttnn.deallocate(old)
            ttnn.synchronize_device(mesh)  # the matmuls run async: wait for them so their run time counts as load
            s0 = time.monotonic()
            t_load = s0 - t0 - paused
            if last is not None and t_load - last < check_s and t_load < burst_s:
                continue
            last = t_load
            got = [
                ttnn.to_torch(d).reshape(M, N).contiguous().view(torch.int16) for d in ttnn.get_device_tensors(y.cpu())
            ]
            checks += 1
            on_check(got, majority(torch, got), t_load)
            paused += time.monotonic() - s0
    finally:
        for t in (xh, wh, y):
            if t is not None:
                ttnn.deallocate(t)
    el = time.monotonic() - t0
    return dict(
        checks=checks,
        matmuls=nmm,
        load_s=round(el - paused, 1),
        wall_s=round(el, 1),
        tflops=round(nmm * FLOP / max(el - paused, 1e-3) / 1e12, 1),
    )


def bank_lane(torch, nb):
    """Per element of the M x N output: its DRAM bank (interleaved tile index mod banks) and 16-bit lane (column parity)."""
    rr = torch.arange(M).view(M, 1).expand(M, N)
    cc = torch.arange(N).view(1, N).expand(M, N)
    return (((rr // 32) * (N // 32) + cc // 32) % nb).reshape(-1), (cc % 2).reshape(-1)


def rw_check(ttnn, torch, mesh, chips, burst_s, wall_s, per_check=8, check_s=3.0, nb=8, beat=None, say=None):
    """G3: rw_burst() on a mesh another stage already opened (chunk_load.py, after load chunk 1). chips: mesh index ->
    dict(pci, tray, dev). Returns rw_burst()'s dict plus banks and, per mesh index, checks, bad_checks, bad (words), first (s of load), first_t (epoch), per_bank, per_lane, inf, nan. beat(s) is called at
    every check (the stage's hang watch); say(line) for each mismatched chip at the check that saw it."""
    bank_of, lane_of = bank_lane(torch, nb)
    st = {
        i: dict(
            checks=0, bad_checks=0, bad=0, first=None, first_t=None, per_bank=[0] * nb, per_lane=[0, 0], inf=0, nan=0
        )
        for i in chips
    }

    def on_check(got, gold, t_load):
        e = gold.reshape(-1)
        for i, gt in enumerate(got):
            s = st.setdefault(
                i,
                dict(
                    checks=0,
                    bad_checks=0,
                    bad=0,
                    first=None,
                    first_t=None,
                    per_bank=[0] * nb,
                    per_lane=[0, 0],
                    inf=0,
                    nan=0,
                ),
            )
            s["checks"] += 1
            gf = gt.reshape(-1)
            bad = torch.nonzero(gf != e).flatten()
            if not bad.numel():
                continue
            s["bad_checks"] += 1
            s["bad"] += int(bad.numel())
            if s["first"] is None:
                s["first"], s["first_t"] = round(t_load, 1), round(time.time(), 1)
            f = gf[bad].view(torch.bfloat16).float()
            s["inf"] += int(torch.isinf(f).sum())
            s["nan"] += int(torch.isnan(f).sum())
            s["per_bank"] = [u + v for u, v in zip(s["per_bank"], torch.bincount(bank_of[bad], minlength=nb).tolist())]
            s["per_lane"] = [u + v for u, v in zip(s["per_lane"], torch.bincount(lane_of[bad], minlength=2).tolist())]
            if say:
                c = chips.get(i, {})
                say(
                    f"BAD mesh{i} {c.get('pci')} tray {c.get('tray') or '?'}: {int(bad.numel())} words at "
                    f"{t_load:.0f} s of load"
                )
        if beat:
            beat(f"rw check {st[0]['checks'] if 0 in st else 0}")

    got = rw_burst(ttnn, torch, mesh, on_check, burst_s, wall_s, per_check, check_s=check_s)
    return dict(got, banks=nb, chips={str(i): dict(chips.get(i, {}), **s) for i, s in st.items()})

