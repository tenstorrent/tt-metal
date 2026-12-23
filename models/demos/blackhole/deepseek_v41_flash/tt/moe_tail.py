# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused MoE tail for T < 32 token rows per device: ONE generic_op replacing ``tilize_with_val_padding`` +
``deepseek_moe_fast_reduce_nc_fused``.

combine [K, T, H] RM bf16 (moe_compute output, slots whose expert is outside this device's mesh column hold stale data) ->
out [1, 1, T, H] TILE bf16 = sum_k mask(t,k) * score(t,k) * combine[k, t, :]   (mask = expert of slot (t,k) is in my column).
The reader builds the activation tiles straight from the RM rows (only rows 0..T-1 are read), the compute kernel is the same
MAC-with-column-broadcast as the fast_reduce kernel, so numerics match the unfused path."""

import os
from pathlib import Path

import ttnn

KDIR = str(Path(__file__).resolve().parent / "moe_tail_kernels")


def make_col_tensor(mesh):
    """uint32 [1,1,1,16] per device: element 0 = this device's mesh column."""
    import torch

    rows, cols = tuple(mesh.shape)
    t = torch.zeros(rows, cols, 1, 64, dtype=torch.int32)
    for c in range(cols):
        t[:, c, 0, 0] = c
    return ttnn.from_torch(
        t,
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=(rows, cols)),
    )


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cb(core_set, idx, pages, page, dt):
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


def _v2():
    # v2: face scatter of the staged row segments by L1->L1 NoC copies (2 x 32 B each) instead of RISC-V word loops.
    # (32 B reads straight from DRAM do not work on Blackhole: a source at 32 mod 64 is read from the 64 B aligned address.)
    return os.environ.get("DSV41_MOE_TAIL_V2", "0") == "1"


def moe_tail(combine, scores, indices, mapping, col, n_cores=80, fold=None, comb_wait=None):
    """``comb_wait`` = (final semaphore address, [(phys x, y) of the combine's link-sync cores], expected increments): DSV41_RFL_COMB_DEFER,
    moe_compute's combine returned without its final cross-device wait; reader core 0 waits for every link-sync core's semaphore to reach
    ``expected``, resets it to 0 and releases the other reader cores before any combine row is read (tilize reader only).
    """
    fold_on = (
        fold is not None
    )  # DSV41_TAIL_FOLD=1: out = bf16(bf16(sum) + fold) in the kernel (fold bf16 TILE [1,1,T,H])
    sh = [int(v) for v in combine.shape]
    K, T, H = sh[0], sh[-2], sh[-1]
    assert T <= 32 and H % 32 == 0
    nt = H // 32
    n_cores = int(os.environ.get("DSV41_TAIL_CORES", n_cores))  # call-time arm: columns tiles per core = 160 / cores
    # DSV41_KF_TAIL_TAIL_CORES_T="T0:n0,T1:n1,..." (call time): n_i cores from T_i rows up (the largest T_i <= T). Fewer cores read fewer, larger
    # row segments: one chip, 20 cores vs 40 at T16 -1.4 us, T24 -4.5 us [M kf_tail m46a]; same per-tile maths, bit-identical
    _spec = os.environ.get("DSV41_KF_TAIL_TAIL_CORES_T", "").replace(
        "/", ","
    )  # ('/' also separates: round A/B set lists use ',')
    for _t, _n in sorted((int(a), int(b)) for a, b in (kv.split(":") for kv in _spec.split(",") if kv)):
        if T >= _t:
            n_cores = _n
    while nt % n_cores:
        n_cores -= 1
    tpc = nt // n_cores
    mesh = combine.device()
    mesh_cols = int(tuple(mesh.shape)[1])
    grid = mesh.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores])
    from models.demos.blackhole.deepseek_v41_flash.tt import l1act

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, l1act.mc()
    )  # (DSV41_L1_ACT: L1 interleaved)
    rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [i * tpc]
    A, S, TMP, O, RM = 0, 1, 2, 16, 4
    tilize = (
        os.environ.get("DSV41_TAIL_TILIZE", "0") == "1"
    )  # hardware tilize of row-major segments in the compute kernel (moe_tail2_*.cpp)
    bf = ttnn.bfloat16
    map_page = int(mapping.shape[-1]) * 2
    v2 = _v2()
    if v2:
        assert mesh_cols & (mesh_cols - 1) == 0
    tmp_bytes = (0 if tilize else K * T * tpc * 64) + 2 * T * 64 + 256 + map_page + (64 if comb_wait is not None else 0)
    if comb_wait is not None:
        assert tilize, "DSV41_RFL_COMB_DEFER: the tilize tail reader (DSV41_TAIL_TILIZE=1) only"
    cbs = (
        [
            _cb(core_set, A, K * tpc, 2048, bf),
            _cb(core_set, S, K, 2048, bf),
            _cb(core_set, TMP, 1, (tmp_bytes + 63) // 64 * 64, bf),
            _cb(core_set, O, tpc, 2048, bf),
        ]
        + ([_cb(core_set, RM, 32 * K, tpc * 64, bf)] if tilize else [])
        + ([_cb(core_set, 5, tpc, 2048, bf), _cb(core_set, 6, tpc, 2048, bf)] if fold_on else [])
    )
    sc_page, idx_page, row_page = K * 2, K * 2, H * 2

    def kern(name, ct, cfg, common):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{name}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct,
            runtime_args=rt if "compute" not in name else ttnn.RuntimeArgs(),
            common_runtime_args=common,
            config=cfg,
            defines=(
                ([("TAIL_DBG", "1")] if os.environ.get("DSV41_TAIL_DBG") and name == "moe_tail_reader.cpp" else [])
                + ([("TAIL_V2", "1")] if v2 and name == "moe_tail_reader.cpp" else [])
                + ([("TAIL_FOLD", "1"), ("CB_FOLD", "5")] if fold_on and "reader" in name else [])
                + ([("TAIL_FOLD", "1"), ("CB_FOLD", "5"), ("CB_MID", "6")] if fold_on and "compute" in name else [])
                + (
                    [
                        ("COMB_WAIT", "1"),
                        ("CW_BASE", str(5 + (1 if fold_on else 0))),
                        ("CW_EXP", str(int(comb_wait[2]))),
                        ("CW_SEM", "7"),
                    ]
                    if comb_wait is not None and "reader" in name
                    else []
                )
            ),
        )

    reader = kern(
        "moe_tail2_reader.cpp" if tilize else "moe_tail_reader.cpp",
        [RM if tilize else A, S, TMP, T, K, tpc, mesh_cols, sc_page, idx_page, map_page, row_page]
        + _acc(combine)
        + _acc(scores)
        + _acc(indices)
        + _acc(mapping)
        + _acc(col)
        + (_acc(fold) if fold_on else []),
        ttnn.ReaderConfigDescriptor(),
        [
            combine.buffer_address(),
            scores.buffer_address(),
            indices.buffer_address(),
            mapping.buffer_address(),
            col.buffer_address(),
        ]
        + ([fold.buffer_address()] if fold_on else [])
        + (
            [int(comb_wait[0]), len(comb_wait[1])]
            + [v for xy in comb_wait[1] for v in xy]
            + [len(cores)]
            + [
                v
                for cx, cy in cores
                for v in (lambda p: (p.x, p.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy)))
            ]
            if comb_wait is not None
            else []
        ),
    )
    writer = kern("moe_tail_writer.cpp", [O, tpc] + _acc(out), ttnn.WriterConfigDescriptor(), [out.buffer_address()])
    compute = kern(
        "moe_tail2_compute.cpp" if tilize else "moe_tail_compute.cpp",
        [tpc, K, A, S, O] + ([RM] if tilize else []),
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=7, core_ranges=core_set, initial_value=0)]
        if comb_wait is not None
        else [],
        cbs=cbs,
    )
    prog.custom_program_hash = (0x7A1 << 40) | (
        hash(
            (
                bool(os.environ.get("DSV41_TAIL_DBG")),
                v2,
                tilize,
                os.environ.get("DSV41_TAIL_STAGGER", "0"),
                T,
                K,
                H,
                n_cores,
                mesh_cols,
                tuple(_acc(combine)),
                tuple(_acc(scores)),
                tuple(_acc(indices)),
                tuple(_acc(mapping)),
                tuple(_acc(col)),
                fold_on,
                tuple(_acc(fold)) if fold_on else (),
                tuple(_acc(out)),
                (int(comb_wait[2]), len(comb_wait[1])) if comb_wait is not None else (),
            )
        )
        & ((1 << 40) - 1)
    )
    io = [combine, scores, indices, mapping, col] + ([fold] if fold_on else []) + [out]
    from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

    io, prog = _FZD.host_comb(mesh, io, prog)
    ttnn.generic_op(io, prog)
    return out
