# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deferred comb Sinkhorn of the fused mHC front (DSV41_MHC_COMB_DEFER=1, call time; default off).

The front's post core ends with the comb Sinkhorn (~5 us of SFPU work) and the comb writes, the last part of the front's critical path
at T <= 8, while comb is only read by the expand after the sub-layer. With the switch the post core writes the permuted comb logits
(one tile per post core) and the same Sinkhorn + comb writes run on idle cores of the next bank-streaming program (attn_front,
SkinnyShared, the router: ``host`` / ``attach``), or alone (``flush``) when no program took them before the layer needs comb.
The compute is the front's own Sinkhorn section with the same compute config, so comb is bit-identical.
"""

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash, _kernel

_PENDING = {}
SKIN, COMB, OUT = 0, 1, 2


def enabled(T):
    """the switch, for fronts of T token rows: T <= DSV41_MHC_COMB_DEFER_MAX (default 12; from T = 16 on the front's collapse + norm
    path, not the Sinkhorn, ends the front, and T > 16 has no host program in the FFN sub-layer)."""
    return os.environ.get("DSV41_MHC_COMB_DEFER", "0") == "1" and T <= int(
        os.environ.get("DSV41_MHC_COMB_DEFER_MAX", "12")
    )


class Job:
    """skin: permuted logits, page g = post core g; comb: the front's comb output [T,1,4,4] (not written yet); groups: (page, first
    token, valid tokens) per post core; TL: tokens per post core (the front writer's T)."""

    def __init__(self, skin, comb, groups, TL, iters, eps_bits, fidelity):
        self.skin, self.comb, self.groups, self.TL = skin, comb, groups, TL
        self.iters, self.eps_bits, self.fidelity = iters, eps_bits, fidelity


def post(md, job):
    flush(md)  # a job no program took (not expected: the layer flushes after each sub-layer)
    _PENDING[id(md)] = job


def pending(md):
    return _PENDING.get(id(md))


def _used(prog):
    used = set()
    for rs in [k.core_ranges for k in prog.kernels] + [c.core_ranges for c in prog.cbs]:
        for r in rs.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    used.add((x, y))
    return used


def _free(md, used, n):
    """n idle cores, from columns the host does not use first (a host may multicast over a column strip of its cores)."""
    grid = md.compute_with_storage_grid_size()
    cols = {x for x, _ in used}
    cand = [
        (x, y) for y in range(int(grid.y) - 1, -1, -1) for x in range(int(grid.x) - 1, -1, -1) if (x, y) not in used
    ]
    cand.sort(key=lambda c: c[0] in cols)
    assert len(cand) >= n, f"comb_defer: {n} idle cores needed, {len(cand)} free"
    return [ttnn.CoreCoord(x, y) for x, y in cand[:n]]


def guest(job, cores):
    """the Sinkhorn + comb writes of ``job`` on ``cores`` (one per post core of the front)."""
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    f32 = ttnn.float32
    tb = min(job.TL, 8)
    cbs = [_cb(cs, SKIN, 1, 4096, f32), _cb(cs, COMB, 1, 4096, f32), _cb(cs, OUT, tb, 4096, f32)]
    rt = ttnn.RuntimeArgs()
    for c, (g, tok0, nv) in zip(cores, job.groups):
        rt[c.x][c.y] = [g, tok0, nv]
    kernels = [
        _kernel(
            "comb_sk_reader.cpp",
            cs,
            [SKIN] + _acc(job.skin),
            rt,
            None,
            ttnn.ReaderConfigDescriptor(),
            common=[job.skin.buffer_address()],
        ),
        _kernel(
            "comb_sk_writer.cpp",
            cs,
            [COMB, OUT, job.TL] + _acc(job.comb),
            rt,
            None,
            ttnn.WriterConfigDescriptor(),
            common=[job.comb.buffer_address()],
        ),
        _kernel(
            "comb_sk_compute.cpp",
            cs,
            [job.iters, job.eps_bits, SKIN, COMB],
            ttnn.RuntimeArgs(),
            None,
            ttnn.ComputeConfigDescriptor(math_fidelity=job.fidelity, fp32_dest_acc_en=True),
        ),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0x5CD,
        tuple((c.x, c.y) for c in cores),
        tuple(job.groups),
        job.TL,
        job.iters,
        job.eps_bits,
        str(job.fidelity),
        tuple(_acc(job.skin)),
        tuple(_acc(job.comb)),
    )
    return prog


def attach(md, prog, job):
    """``prog`` with the guest on idle cores of it (one ProgramDescriptor)."""
    g = guest(job, _free(md, _used(prog), len(job.groups)))
    m = ttnn.merge_program_descriptors([prog, g])
    m.custom_program_hash = _hash(0x5CE, prog.custom_program_hash, g.custom_program_hash)
    return m


def host(md, io, build):
    """(io, build) of a host program with the pending job attached (unchanged when none is pending)."""
    job = _PENDING.pop(id(md), None)
    if job is None:
        return io, build
    return io[:-1] + [job.skin, job.comb] + io[-1:], lambda cores: attach(md, build(cores), job)


def host_prog(md, io, prog):
    """``host`` for a host that builds one ProgramDescriptor."""
    io, build = host(md, io, lambda _: prog)
    return io, build(None)


def flush(md):
    """run the pending job alone (no program took it)."""
    job = _PENDING.pop(id(md), None)
    if job is not None:
        ttnn.generic_op([job.skin, job.comb], guest(job, _free(md, set(), len(job.groups))))
