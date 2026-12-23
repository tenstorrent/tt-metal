# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""JIT top-K router selection (``ttnn.generic_op``): one core per token row, exact fp32 top-K + normalised bf16 weights.

Replaces ``ttnn.topk`` (63-68 us on one core) and the one-hot / select / normalise / layout chain (~40 us) of the fp32
exact router with one program of ~T parallel scalar cores."""

import struct

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash, _kernel


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def router_select(rank, score, k, eps, scale, idle=None):
    """rank, score: fp32 TILE [1,1,T,E] (E % 32 == 0, T % 32 == 0 or T <= 32; rank = score + bias).
    Returns (weights bf16 RM [T,1,1,k], indices uint16 RM [T,1,1,k]) in DRAM."""
    io, prog, out = router_select_desc(rank, score, k, eps, scale, idle=idle)
    ttnn.generic_op(io, prog)
    return out


def router_select_desc(rank, score, k, eps, scale, core_base=0, idle=None):
    """router_select as (io tensors, ProgramDescriptor, (w, idx)) without running it; ``core_base``: index of its first core.
    ``idle`` = (pos_v int32 [T_v], users U, verify rows per user n, draft rows T_d): DSV41_RFL_IDLEMASK_D, the drafter's rows of idle users
    (draft row r belongs to user r % U; idle when the user's first verify position pos_v[u n] <= 0) and pad rows (r >= T_d) take the picks
    of the first live row (row 0 when none) (router_select.cpp IDLE_REMAP). Needs one row per core (T <= cores)."""
    _, _, T, E = (int(v) for v in rank.shape)
    assert (T <= 32 or T % 32 == 0) and E % 32 == 0 and rank.dtype == ttnn.float32 and score.dtype == ttnn.float32
    mesh = rank.device()
    mk = lambda dt: ttnn.allocate_tensor_on_device(
        ttnn.Shape([T, 1, 1, k]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    w, idx = mk(ttnn.bfloat16), mk(ttnn.uint16)
    grid = mesh.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][core_base:][: min(T, grid.x * grid.y)]
    nc = len(cores)
    cnt = [
        len(range(i, T, nc)) for i in range(nc)
    ]  # row i, i + nc, ... of core i (T <= 32: one row per core, as before)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores])
    rt = ttnn.RuntimeArgs()
    for t, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [t, nc, cnt[t]]
    f32 = ttnn.float32
    cbs = [_cb(core_set, 0, 1, E * 4, f32), _cb(core_set, 1, 1, 6 * 64, f32), _cb(core_set, 2, 1, 128, f32)]
    ct = [0, 1, 2, E // 32, k, _bits(eps), _bits(scale)] + _acc(rank) + _acc(score) + _acc(w) + _acc(idx)
    if idle is not None and (nc < T or int(idle[0].shape[-1]) > 32):
        idle = None  # (one row per core and a pos row of <= 32 entries only)
    ir_def, ir_common, ir_sems = [], [], []
    if idle is not None:
        pos_v, U_, n_, Td_ = idle
        Tv_ = int(pos_v.shape[-1])
        cbs.append(_cb(core_set, 3, 1, 128, ttnn.int32))
        ct = ct + _acc(pos_v)
        ir_def = [
            ("IDLE_REMAP", "1"),
            ("IR_U", str(int(U_))),
            ("IR_N", str(int(n_))),
            ("IR_TD", str(int(Td_))),
            ("IR_TV", str(Tv_)),
            ("IR_T", str(T)),
            ("IR_CB", "3"),
            ("IR_SEM", "12"),
        ]
        phys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy)) for cx, cy in cores[:T]]
        ir_common = [pos_v.buffer_address()] + [v for p in phys for v in (p.x, p.y)]
        ir_sems = [ttnn.SemaphoreDescriptor(id=12, core_ranges=core_set, initial_value=0)]
    kern = _kernel(
        "router_select.cpp",
        core_set,
        ct,
        rt,
        None,
        ttnn.ReaderConfigDescriptor(),
        common=[rank.buffer_address(), score.buffer_address(), w.buffer_address(), idx.buffer_address()] + ir_common,
    )
    kern.defines = list(kern.defines) + ir_def
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=ir_sems, cbs=cbs)
    prog.custom_program_hash = _hash(
        0x5B2,
        T,
        E,
        k,
        _bits(eps),
        _bits(scale),
        tuple(_acc(rank)),
        tuple(_acc(score)),
        tuple(_acc(w)),
        tuple(_acc(idx)),
        *((("base", core_base),) if core_base else ()),
        tuple(ir_def),
        tuple(_acc(idle[0])) if idle is not None else (),
    )
    return [rank, score, w, idx] + ([idle[0]] if idle is not None else []), prog, (w, idx)
