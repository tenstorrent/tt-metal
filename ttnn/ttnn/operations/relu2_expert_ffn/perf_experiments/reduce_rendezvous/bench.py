# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolated bench of relu2_expert_ffn's 14-way cross-group reduce-scatter rendezvous (112 cores, 14 x 8).

Every compute core (g, s) holds a [M_BLK x L_J] = 24-tile bf16 partial per chunk (static source set n % N_SETS);
the partial tiles of column s are summed over the 14 cores (g', s) by owner g' (tiles [g'T, g'T+T)), TileSum
owner reduce exactly as the op, y written to DRAM [n][core][t] so every chunk is checked.
"""
from pathlib import Path

import ttnn

from ttnn.operations.relu2_expert_ffn.relu2_expert_ffn_program_descriptor import core_layout

KDIR = Path(__file__).parent / "kernels"
G, S, M_BLK, LJ = 14, 8, 4, 6
PARTIAL = M_BLK * LJ
T_OWN = -(-PARTIAL // G)
N_SETS = 5
TILE_BYTES = 2048
CB_SRC, CB_PARTIAL, CB_RED_IN, CB_RED_ZERO, CB_Y = 0, 1, 2, 3, 4

VARIANTS = {
    # name: (mode, red_depth, flush, layout)
    "base": (0, 2, 0, 0),
    "credit_d2": (1, 2, 0, 0),
    "credit_d3": (1, 3, 0, 0),
    "credit_d3_flush": (1, 3, 1, 0),
    "credit_d3_contig": (1, 3, 0, 1),
    "credit_d3_flush_contig": (1, 3, 1, 1),
    "pull_contig": (2, 2, 0, 1),
}


def cores(grid):
    lay = core_layout(G, grid)
    return [c for grp in lay["groups"] for c in grp]  # index = g*S + s


def make_inputs(device, n_cores):
    import torch

    torch.manual_seed(0)
    src = torch.randn(n_cores * N_SETS * PARTIAL * 32, 32).bfloat16()
    t = ttnn.from_torch(src, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    return src, t


def golden(src, n_chunks, n_cores):
    import torch

    P = src.float().reshape(n_cores, N_SETS, PARTIAL, 32, 32)
    y = torch.zeros(n_chunks, n_cores, T_OWN, 32, 32)
    valid = torch.zeros(n_chunks, n_cores, T_OWN, dtype=torch.bool)
    for n in range(n_chunks):
        for g in range(G):
            for s in range(S):
                for t in range(T_OWN):
                    o = g * T_OWN + t
                    if o < PARTIAL:
                        y[n, g * S + s, t] = sum(P[g2 * S + s, n % N_SETS, o] for g2 in range(G))
                        valid[n, g * S + s, t] = True
    return y, valid


def run(device, src_t, variant, n_chunks, work_cycles=0, skew_cycles=0):
    mode, depth, flush, layout = VARIANTS[variant]
    grid = device.compute_with_storage_grid_size()
    cl = cores((grid.x, grid.y))
    n_cores = len(cl)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([n_chunks * n_cores * T_OWN * 32, 32]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    rows = {}
    for x, yy in cl:
        rows.setdefault(yy, []).append(x)
    crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(min(xs), r), ttnn.CoreCoord(max(xs), r)) for r, xs in sorted(rows.items())]
    )
    virt = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, yy)) for x, yy in cl]
    rt = ttnn.RuntimeArgs()
    for idx, (x, yy) in enumerate(cl):
        g, s = divmod(idx, S)
        peers = []
        for g2 in range(G):
            v = virt[g2 * S + s]
            peers += [v.x, v.y]
        rt[x][yy] = [idx, g, s, *peers]

    def cb(i, pages, fmt=ttnn.bfloat16):
        return ttnn.CBDescriptor(
            total_size=pages * TILE_BYTES,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=TILE_BYTES)],
        )

    cbs = [
        cb(CB_SRC, N_SETS * PARTIAL),
        cb(CB_PARTIAL, PARTIAL),
        cb(CB_RED_IN, depth * T_OWN * G),
        cb(CB_RED_ZERO, 1),
        cb(CB_Y, 2 * T_OWN),
    ]
    named = [
        ("partial_tiles", PARTIAL),
        ("n_groups", G),
        ("t_own", T_OWN),
        ("n_chunks", n_chunks),
        ("n_sets", N_SETS),
        ("red_depth", depth),
        ("mode", mode),
        ("flush", flush),
        ("layout", layout),
        ("n_cores", n_cores),
        ("work_cycles", work_cycles),
        ("skew_cycles", skew_cycles),
        ("cb_src", CB_SRC),
        ("cb_partial", CB_PARTIAL),
        ("cb_red_in", CB_RED_IN),
        ("cb_red_zero", CB_RED_ZERO),
        ("cb_y", CB_Y),
        ("sem_a", 0),
        ("sem_b", 1),
    ]

    def k(src_name, ct, common, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=str(KDIR / src_name),
            core_ranges=crs,
            compile_time_args=ct,
            named_compile_time_args=named,
            runtime_args=rt,
            common_runtime_args=common,
            config=cfg,
        )

    reader = k(
        "rr_reader.cpp",
        list(ttnn.TensorAccessorArgs(src_t).get_compile_time_args()),
        [src_t.buffer_address()],
        ttnn.ReaderConfigDescriptor(),
    )
    writer = k(
        "rr_writer.cpp",
        list(ttnn.TensorAccessorArgs(y).get_compile_time_args()),
        [y.buffer_address()],
        ttnn.WriterConfigDescriptor(),
    )
    compute = k(
        "rr_compute.cpp",
        [],
        [],
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False, dst_full_sync_en=False
        ),
    )
    desc = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        cbs=cbs,
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ],
    )
    out = ttnn.generic_op([src_t, y], desc)
    return ttnn.to_torch(out).float().reshape(n_chunks, n_cores, T_OWN, 32, 32), n_cores
