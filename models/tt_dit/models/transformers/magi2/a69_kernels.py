# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a69 "pmn": the row-split residual's pre mix and the sublayer's pre-norm as ONE generic_op (kernels
mhc_kernels/*_a69_pmn.cpp). Replaces mhc_mix (a42 prev3, inside presk) + row_sumsq + norm_apply (a36 nrs): the mix
output x stays in L1 (one row-tile per core), so x is never written to / read back from DRAM (3 x 22 MB per sublayer
at full size). Same SFPU ops in the same order as the three ops: bit-identical by construction, checked bitwise once
per shape against them (transformer_magi2.PreviewLayer._pre_norm_a69). The Sinkhorn that presk ran beside the mix runs
as its own op (a36 hsk) when this is on.

MAGI2_A69_PMN=1 (default 0 until measured)."""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines, f32_bits

A69 = {"pmn": os.environ.get("MAGI2_A69_PMN", "0") == "1",
       # Sinkhorn cores inside the pmn op (as a42 presk); 0: the Sinkhorn by its own op
       "sk": int(os.environ.get("MAGI2_A69_SK", "0"))}
F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
P_X, P_COL, P_W, P_RAW, P_FLAG, P_XL, P_RS, P_OUT = 0, 1, 2, 3, 4, 5, 6, 16
XB, WB = int(os.environ.get("MAGI2_A69_XB", "2")), int(os.environ.get("MAGI2_A69_WB", "4"))

_PROGRAMS: dict[tuple, tuple] = {}


def _cb(cores, index, tiles, dtype, page):
    return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                         page_size=page)])  # fmt: skip


def pre_mix_norm(s: ttnn.Tensor, comb: ttnn.Tensor, wb: ttnn.Tensor, masks, inv: float, eps: float,
                 comb_off: int = 0, sk: dict | None = None):  # fmt: skip
    """s [1, 1, T, 4 * C] bf16 (the 4 streams), comb [1, 1, T, 32] bf16 (h_pre in columns comb_off .. + 3), wb
    [1, 1, 32 * M, C] fp32 (MultiModalityRMSNorm._weight_bcast), masks: M fp32 0/1 row masks or None (M = 1) ->
    norm_apply(mhc_mix(s, comb, 4, n_out=1), row_sumsq(.), wb, masks, ss=(inv, eps)) [1, 1, T, C] bf16.
    sk (as a42 presk): dict(h, mx, col_sum, row_sum, iters, eps, nn, cores, half): the Sinkhorn kernel
    (mhc_sinkhorn_steps from the logits) on the last `cores` cores of the same op -> (out, h_res bf16)."""
    for name, t, dt in (("s", s, ttnn.bfloat16), ("comb", comb, ttnn.bfloat16), ("wb", wb, ttnn.float32)):
        assert t.dtype == dt and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    T, Cn = s.padded_shape[-2], s.padded_shape[-1]
    C = Cn // 4
    assert list(s.padded_shape)[:2] == [1, 1] and T % TILE == 0 and C % TILE == 0 and Cn == 4 * C, s.padded_shape
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE and comb_off + 4 <= TILE, comb.padded_shape
    M = wb.padded_shape[-2] // TILE
    assert list(wb.padded_shape)[-2:] == [TILE * M, C], (wb.padded_shape, C)
    has_masks = masks is not None
    assert has_masks == (M > 1) or (has_masks and len(masks) == M), (M, has_masks)
    Ct, rt = C // TILE, T // TILE
    assert Ct % XB == 0 and Ct % WB == 0, (Ct, XB, WB)
    mlist = list(masks) if has_masks else [wb]
    from .eltwise_kernel import _rows

    rtm = _rows(mlist[0]) // TILE if has_masks else 1
    assert not has_masks or rt % rtm == 0, (rt, rtm)
    mlist = (mlist * 3)[:3]
    device = s.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, s.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         s.memory_config())  # fmt: skip
    io = [s, comb, wb, *(mlist[:M] if has_masks else []), out]
    grid = device.compute_with_storage_grid_size()
    n_pmn = grid.x * grid.y - sk["cores"] if sk else 0
    key = ("a69_pmn", id(device), rt, Ct, M, rtm, has_masks, comb_off, f32_bits(inv), f32_bits(eps), XB, WB) + tuple(
        t.memory_config().buffer_type for t in [s, comb, wb, mlist[0], out]) + ((("split", n_pmn),) if sk else ())
    hit = _PROGRAMS.get(key)
    if hit is None:
        if sk:
            from .mhc_mix import _split_defines

            cores, wd = _split_defines(rt, n_pmn, 0, grid)
        else:
            _, cores = _plan(rt, grid)
            wd = _work_defines(rt, grid)
        cbs = [
            _cb(cores, P_X, 2 * 4 * XB, ttnn.bfloat16, BF16_TILE),
            _cb(cores, P_COL, 2, ttnn.bfloat16, BF16_TILE),
            _cb(cores, P_W, 4, ttnn.float32, F32_TILE),
            _cb(cores, P_RAW, 8, ttnn.float32, F32_TILE),
            _cb(cores, P_FLAG, 2, ttnn.uint32, 32),
            _cb(cores, P_XL, Ct, ttnn.bfloat16, BF16_TILE),
            _cb(cores, P_RS, 1, ttnn.float32, F32_TILE),
            _cb(cores, P_OUT, 2 * WB, ttnn.bfloat16, BF16_TILE),
        ]
        reader_ct = [P_X, P_COL, P_W, P_RAW, M, Ct, rtm, int(has_masks), P_FLAG, comb_off, XB]
        for t in [s, comb, wb, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [P_OUT, Ct, WB] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [P_X, P_COL, P_XL, P_RS, P_W, P_FLAG, P_OUT, Ct, f32_bits(inv), f32_bits(eps), XB]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        compute_cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (P_W, P_RS):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        from .eltwise_kernel import MIXROWS

        rd = wd + ([("A46_RUNS", "1")] if (MIXROWS["on"] and has_masks) else [])
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a69_pmn.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(), defines=rd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_a69_pmn.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a69_pmn.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686369 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [s.buffer_address(), comb.buffer_address(), wb.buffer_address()] + [
        m.buffer_address() for m in mlist]
    kernels[1].common_runtime_args = [out.buffer_address()]
    if not sk:
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        program.custom_program_hash = phash
        return ttnn.generic_op(io, program)
    from .mhc_mix import _sk_build

    h, mx = sk["h"], sk["mx"]
    sk_out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(h.shape)[:-1] + [sk["nn"]]), ttnn.bfloat16,
                                            ttnn.TILE_LAYOUT, device, h.memory_config())  # fmt: skip
    sio = [h, mx, sk["col_sum"], sk["row_sum"], sk_out]
    skk, scbs, shash = _sk_build(device, h.padded_shape[-2], sio, sk["iters"], sk["eps"], True, sk["half"],
                                 split=(sk["cores"], n_pmn))  # fmt: skip
    skk[0].common_runtime_args = [h.buffer_address(), sk["col_sum"].buffer_address(), sk["row_sum"].buffer_address(),
                                  mx.buffer_address()]  # fmt: skip
    skk[1].common_runtime_args = [sk_out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=list(kernels) + list(skk), semaphores=[], cbs=list(cbs) + list(scbs))
    program.custom_program_hash = (zlib.crc32(repr((phash, shash)).encode()) | (0x6D686369 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op(io[:-1] + [h, mx, sk["col_sum"], sk["row_sum"], sk_out, out], program)
    return out, sk_out
