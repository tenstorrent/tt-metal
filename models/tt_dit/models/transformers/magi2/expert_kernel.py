# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 routed experts, expert-parallel, as one `ttnn.generic_op` (kernels mhc_kernels/*_experts.cpp).

Drop-in for `unified_routed_expert_moe` (precise mode, row-major x gathered by x_row_index, row-major output) in
CoreMultiHeadMoE._fused_experts: every core runs whole (expert, row-tile range) units on its own, instead of all
cores working on one expert at a time. The reader deals the row tiles of all local experts over the cores from the
device-side counts (experts_plan.hpp: whole experts per core where the balance allows), so nothing is read on the
host. Per unit, the weights stream through in hidden blocks of NB tiles (gate / up interleaved per hidden tile, one
matmul for both), SwiGLU-OAI in the fp32 dest on the pack thread, hidden bf16, the down matmul into fp32 L1 partials
(packer accumulation over the blocks), the result rounded to bf16 once. Same numerics as the op's precise mode (bf16
x / hidden, fp32 accumulation, HiFi4); the gate / up results feed the activation in fp32 straight from dest.

    y[g * n + r] = expert_g(x[x_row_index[g * n + r]])   for r < counts[g]; other rows are not written.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE

CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_PLAN, CB_CNT, CB_IDX, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 16
BF16_TILE, F32_TILE = TILE * TILE * 2, TILE * TILE * 4
# nb: hidden tiles per weight block; mt: row tiles per unit (L1 bound); xrows: x tile-rows the reader may stage ahead
CFG = {
    "nb": int(os.environ.get("MAGI2_EXPK_NB", "4")),
    "mt": int(os.environ.get("MAGI2_EXPK_MT", "12")),
    "xrows": int(os.environ.get("MAGI2_EXPK_XROWS", "2")),
    "wcost": int(os.environ.get("MAGI2_EXPK_WCOST", "3")),  # deal cost of an expert piece (weight read), row tiles
    "il": int(os.environ.get("MAGI2_EXPK_IL", "0")),  # 1: gate / up of block j + 1 interleaved with the down of j
    "noact": 0,  # diagnostic only: 1 skips the activation (wrong results), to time the SFPU's share
}

_PROGRAMS: dict[tuple, tuple] = {}
# Stress-test switches (test_stress_magi2.py), both default on (a29); "0" restores the candidate 1f25c5bc behaviour:
# the reader's range check on x row ids, and the memory configs in the program keys / hashes.
XN_CHECK = os.environ.get("MAGI2_EXPK_XN_CHECK", "1") != "0"
LAYOUT_KEY = os.environ.get("MAGI2_EXPK_LAYOUT_KEY", "1") != "0"


def check_index(wl: ttnn.Tensor, x_row_index: ttnn.Tensor, counts: ttnn.Tensor, hl: int, ec: int, n: int,
                devices: int | None = None) -> dict:  # fmt: skip
    """Diagnostic (host): x_row_index / counts of the fused path against the routing weights wl [1, hl, n, ec] (routed
    = wl > 0, in token order). Per device (the first `devices`): counts that differ, valid rows (r < count) whose id is
    >= hl * n (the expert kernel's EX_XN; skipped by its reader) or not the expected token row, non-finite wl."""
    import torch

    out = {"devices": 0, "counts_differ": 0, "valid_rows": 0, "ids_out_of_range": 0, "ids_wrong": 0,
           "wl_nonfinite": 0, "first": []}  # fmt: skip
    trip = zip(ttnn.get_device_tensors(wl), ttnn.get_device_tensors(x_row_index), ttnn.get_device_tensors(counts))
    for dev, (w, x, c) in enumerate(trip):
        if devices is not None and dev >= devices:
            break
        w = ttnn.to_torch(w).float().reshape(hl, -1, ec)[:, :n]
        x = ttnn.to_torch(x).to(torch.int64).reshape(hl, ec, n) & 0xFFFFFFFF
        c = ttnn.to_torch(c).to(torch.int64).reshape(hl, ec) & 0xFFFFFFFF
        out["devices"] += 1
        out["wl_nonfinite"] += int((~torch.isfinite(w)).sum())
        m = w > 0
        exp_c = m.sum(1)  # [hl, ec]
        out["counts_differ"] += int((exp_c != c).sum())
        for h in range(hl):
            for e in range(ec):
                k = int(exp_c[h, e])
                got = x[h, e, :k]
                want = h * n + torch.nonzero(m[h, :, e]).flatten()
                out["valid_rows"] += k
                oor = got >= hl * n
                wrong = got != want
                out["ids_out_of_range"] += int(oor.sum())
                out["ids_wrong"] += int(wrong.sum())
                if (wrong.any() or int(c[h, e]) != k) and len(out["first"]) < 8:
                    r = int(torch.nonzero(wrong).flatten()[0]) if wrong.any() else -1
                    out["first"].append(dict(dev=dev, head=h, expert=e, count=int(c[h, e]), expected_count=k, row=r,
                                             got=int(got[r]) if r >= 0 else None,
                                             want=int(want[r]) if r >= 0 else None,
                                             wrong_rows=int(wrong.sum()), out_of_range=int(oor.sum())))  # fmt: skip
    return out


def _layouts(tensors) -> str:
    return repr([str(t.memory_config()) for t in tensors]) if LAYOUT_KEY else ""


def prepare_weights(w_gate: ttnn.Tensor, w_up: ttnn.Tensor, w_down_t: ttnn.Tensor, groups: int, d: int, inter: int,
                    nb: int | None = None) -> tuple[ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """Row-major [.., groups * d, inter] gate / up / down-transposed weights (per device) -> the kernel's layout:
    gu TILE [groups * J * d, 2 * nb * 32]: row tile (g * J + j) * (d / 32) + k, column tiles gate, up of hidden tile
    j * nb + 0, then of j * nb + 1, ...; dn TILE [groups * inter, d] (down, hidden rows)."""
    nb = nb or CFG["nb"]
    ht = inter // TILE
    assert ht % nb == 0 and nb % 2 == 0, (inter, nb)
    j = ht // nb
    g3 = ttnn.reshape(w_gate, [groups * d, ht, TILE])
    u3 = ttnn.reshape(w_up, [groups * d, ht, TILE])
    gu = ttnn.concat([g3, u3], dim=-1)  # [G * d, ht, 64]: gate then up columns per hidden tile
    gu = ttnn.reshape(gu, [groups, d, j, nb * 2 * TILE])
    gu = ttnn.permute(gu, (0, 2, 1, 3))  # [G, J, d, 2 nb 32]
    gu = ttnn.to_layout(ttnn.reshape(gu, [groups * j * d, nb * 2 * TILE]), ttnn.TILE_LAYOUT)
    dn = ttnn.to_layout(ttnn.reshape(w_down_t, [groups, d, inter]), ttnn.TILE_LAYOUT)
    dn = ttnn.reshape(ttnn.transpose(dn, -2, -1), [groups * inter, d])
    return gu, dn


def routed_experts(x_rm: ttnn.Tensor, x_row_index: ttnn.Tensor, counts: ttnn.Tensor, gu: ttnn.Tensor,
                   dn: ttnn.Tensor, n: int, groups: int) -> ttnn.Tensor:  # fmt: skip
    """x_rm [rows, d] bf16 row-major, x_row_index [1, groups * n] uint32 row-major, counts [1, groups] uint32
    row-major, gu / dn from prepare_weights -> y [groups * n, d] bf16 row-major in DRAM (region g at g * n)."""
    d = x_rm.shape[-1]
    inter = dn.shape[0] // groups
    nb, mt_max, xrows, wcost, il = gu.shape[-1] // (2 * TILE), CFG["mt"], CFG["xrows"], CFG["wcost"], CFG["il"]
    assert x_rm.dtype == ttnn.bfloat16 and x_rm.layout == ttnn.ROW_MAJOR_LAYOUT, (x_rm.dtype, x_rm.layout)
    assert gu.dtype == ttnn.bfloat16 and dn.dtype == ttnn.bfloat16
    assert d % TILE == 0 and inter % (TILE * nb) == 0
    device = x_rm.device()
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([groups * n, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [x_rm, x_row_index, counts, gu, dn, y]
    # The accessors' compile-time args depend on each tensor's memory config: part of the key and the program hash
    key = (id(device), groups, n, d, inter, nb, mt_max, x_rm.shape[0], xrows, wcost, il, CFG["noact"], _layouts(io))
    kernels, cbs, phash = _PROGRAMS.get(key) or _build(key, io, groups, n, d, inter, nb, mt_max, xrows, wcost, il)
    kernels[0].common_runtime_args = [t.buffer_address() for t in io[:5]]
    kernels[1].common_runtime_args = [y.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16


def combine(y: ttnn.Tensor, row_index: ttnn.Tensor, weights: ttnn.Tensor, skip_row: int, slots: int) -> ttnn.Tensor:
    """sum_e weights[t, e] * y[row_index[t, e]] over the e with row_index != skip_row (at most `slots` per token),
    fp32 accumulation (exact bf16 x tf32 products), as one generic_op (mhc_kernels/*_combine.cpp).
    y [rows, d] bf16 row-major; row_index [.., T, E] uint32 and weights [.., T, E] fp32 row-major -> [1, 1, T, d]
    bf16 TILE in DRAM. Replaces post_combine_reduce (which moves a tile per (token, expert), routed or not)."""
    from .mhc_mix import _plan, _work_defines

    d = y.shape[-1]
    t_rows, e = row_index.shape[-2], row_index.shape[-1]
    assert t_rows % TILE == 0 and d % TILE == 0, (t_rows, d)
    assert row_index.dtype == ttnn.uint32 and weights.dtype == ttnn.float32 and y.dtype == ttnn.bfloat16
    device = y.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, row_index, weights, out]
    key = ("combine", id(device), y.shape[0], d, t_rows, e, skip_row, slots, _layouts(io))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total, dt = t_rows // TILE, d // TILE
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + [("EX_SLOTS", str(slots))]

        def cb(index, pages, dtype, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        idx_stride = (e * 4 + 63) // 64 * 64
        cbs = [
            cb(CC_XRM, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_W, 2 * slots, ttnn.float32, F32_TILE),
            cb(CC_META, 2, ttnn.uint32, 64),
            cb(CC_SCR, 1, ttnn.uint32, 2 * TILE * idx_stride + d * 2),
            cb(CC_X, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        ]
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
        reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, e, dt, skip_row, y.shape[0]] + acc(y) + acc(row_index) + acc(weights)
        writer_ct = [CC_OUT, dt, 1] + acc(out)
        compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_combine.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 3, config=ttnn.ReaderConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_combine.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=defines),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686323 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [y.buffer_address(), row_index.buffer_address(), weights.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def _build(key, io, groups, n, d, inter, nb, mt_max, xrows, wcost, il):
    x_rm, x_row_index, counts, gu, dn, y = io
    device = x_rm.device()
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    dt, ht = d // TILE, inter // TILE
    plan_cap = groups + 64
    defines = [
        ("EX_G", str(groups)), ("EX_N", str(n)), ("EX_DT", str(dt)), ("EX_NB", str(nb)), ("EX_J", str(ht // nb)),
        ("EX_MTMAX", str(mt_max)), ("EX_NCORES", str(ncores)), ("EX_GRID_Y", str(grid.y)),
        ("EX_PLAN_CAP", str(plan_cap)), ("EX_IDX_BYTES", str(groups * n * 4)), ("EX_WCOST", str(wcost)), ("EX_IL", str(il)), ("EX_NOACT", str(CFG["noact"])),
        ("EX_XN", str(x_rm.shape[0] if XN_CHECK else 0xFFFFFFFF)),
    ]  # fmt: skip

    def cb(index, pages, dtype, page):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    def rounded(nbytes):
        return (nbytes + 63) // 64 * 64

    gu_tiles, dn_tiles = dt * 2 * nb, nb * dt
    cbs = [
        cb(CB_XRM, xrows * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_GU, 2 * gu_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_DN, 2 * dn_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_X, mt_max * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_H, (2 if il else 1) * mt_max * nb, ttnn.bfloat16, BF16_TILE),
        cb(CB_PART, mt_max * dt, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_PLAN, 1, ttnn.uint32, rounded(4 * (1 + 4 * plan_cap))),
        cb(CB_CNT, 1, ttnn.uint32, rounded(4 * groups)),
        cb(CB_IDX, 1, ttnn.uint32, rounded(4 * mt_max * TILE + 128)),
    ]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CB_XRM, CB_GU, CB_DN, CB_PLAN, CB_CNT, CB_IDX] + acc(x_rm) + acc(x_row_index) + acc(counts)
    reader_ct += acc(gu) + acc(dn)
    writer_ct = [CB_OUT, CB_PLAN] + acc(y)
    compute_ct = [CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_OUT, CB_PLAN]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32  # fp32 partials straight to dest (no tf32 srcA)
    compute_cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_experts.cpp"), core_ranges=cores,
                              compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_experts.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_experts.cpp"), core_ranges=cores,
                              compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                              defines=defines),
    ]  # fmt: skip
    phash = zlib.crc32(repr(("magi2_experts",) + key[1:]).encode()) | (0x6D686322 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash)
    return _PROGRAMS[key]
