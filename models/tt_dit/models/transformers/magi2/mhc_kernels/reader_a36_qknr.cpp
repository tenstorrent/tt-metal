// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36_kernels.qk_norm_rope, reader. Once: the 4 + 4 fp32 weight tiles of q and k (CB_W) and a zero face (CB_Z).
// Per unit u of this core (u < UT: q row-tile u, else k row-tile u - UT; a row-tile = 32 rows x 4 tiles of D = 128):
//   the 4 bf16 x tiles (CB_X), the cos and sin tiles of table row-tile (u mod UT) mod RTM (CB_CS: cos 0-3, sin 4-7),
//   then the RoPE rotation of the compute kernel's normalised tiles (CB_NR -> CB_ROT), exactly as rope_apply's
//   reader builds it from x in DRAM: face column f (16 wide) of the rotation = face column f + HALF_F (f < HALF_F),
//   f - HALF_F (HALF_F <= f < 2 HALF_F), zeros after (local NOC copies of whole 1 KB fp32 faces).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wk_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(5);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_cs = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_nr = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(4);
    constexpr uint32_t cb_z = get_compile_time_arg_val(5);
    constexpr uint32_t UT = get_compile_time_arg_val(6);
    constexpr uint32_t RTM = get_compile_time_arg_val(7);
    constexpr uint32_t HALF_F = get_compile_time_arg_val(8);
    constexpr auto q_args = TensorAccessorArgs<9>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto wq_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t DT = 4, FP = 4096, BP = 2048, FACE = 1024;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const auto s_q = TensorAccessor(q_args, q_addr);
    const auto s_k = TensorAccessor(k_args, k_addr);
    const auto s_wq = TensorAccessor(wq_args, wq_addr);
    const auto s_wk = TensorAccessor(wk_args, wk_addr);
    const auto s_cos = TensorAccessor(cos_args, cos_addr);
    const auto s_sin = TensorAccessor(sin_args, sin_addr);
    Noc noc;
    CircularBuffer cbx(cb_x), cbcs(cb_cs), cbw(cb_w), cbnr(cb_nr), cbrot(cb_rot), cbz(cb_z);

    cbw.reserve_back(2 * DT);
    for (uint32_t c = 0; c < DT; ++c) {
        noc.async_read(s_wq, cbw, FP, {.page_id = c}, {.offset_bytes = c * FP});
        noc.async_read(s_wk, cbw, FP, {.page_id = c}, {.offset_bytes = (DT + c) * FP});
    }
    cbz.reserve_back(1);  // private zero face, never pushed
    const uint32_t zero_l1 = get_write_ptr(cb_z);
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < FACE / 4; ++i) {
            z[i] = 0;
        }
    }
    noc.async_read_barrier();
    cbw.push_back(2 * DT);

#if QK_RMAJ
    // a42 "qkrm": the deal runs over idx = r * 2H + (is_k * H + head) (all heads of q and k of a row tile next to
    // each other), so the row tile's cos / sin tiles are read from DRAM once and copied in L1 for its other units
    // a73: with GQA k (QK_HK k heads, fewer than the HH q heads) the period is HH + QK_HK
    constexpr uint32_t HH = UT / RTM;
#ifndef QK_HK
#define QK_HK (UT / RTM)
#endif
    constexpr uint32_t PER = HH + QK_HK;
    auto unit_of = [&](uint32_t idx) -> uint32_t {
        const uint32_t r = idx / PER, rem = idx - r * PER;
        return (rem >= HH ? UT : 0) + (rem >= HH ? rem - HH : rem) * RTM + r;
    };
    uint32_t prev_tr = 0xFFFFFFFFu, prev_cs = 0;
#else
    auto unit_of = [&](uint32_t idx) -> uint32_t { return idx; };
#endif
    // the inputs of unit u + 1 are read before unit u's rotation (CB_X and CB_CS hold two units)
    auto read_inputs = [&](uint32_t u) {
        const bool is_k = u >= UT;
        const uint32_t ur = is_k ? u - UT : u;
        const uint32_t tr = ur % RTM;
        cbx.reserve_back(DT);
        for (uint32_t c = 0; c < DT; ++c) {
            if (is_k) {
                noc.async_read(s_k, cbx, BP, {.page_id = ur * DT + c}, {.offset_bytes = c * BP});
            } else {
                noc.async_read(s_q, cbx, BP, {.page_id = ur * DT + c}, {.offset_bytes = c * BP});
            }
        }
        cbcs.reserve_back(2 * DT);
#if QK_RMAJ
        if (tr == prev_tr) {  // the previous unit's tables are still in CB_CS (not yet popped): local copy
            noc_async_read(get_noc_addr(prev_cs), get_write_ptr(cb_cs), 2 * DT * FP);
        } else
#endif
        for (uint32_t c = 0; c < DT; ++c) {
            noc.async_read(s_cos, cbcs, FP, {.page_id = tr * DT + c}, {.offset_bytes = c * FP});
            noc.async_read(s_sin, cbcs, FP, {.page_id = tr * DT + c}, {.offset_bytes = (DT + c) * FP});
        }
#if QK_RMAJ
        prev_tr = tr;
        prev_cs = get_write_ptr(cb_cs);
#endif
        noc.async_read_barrier();
        cbx.push_back(DT);
        cbcs.push_back(2 * DT);
    };
    if (count > 0) {
        read_inputs(unit_of(start));
    }
    for (uint32_t ui = start; ui < start + count; ++ui) {
        if (ui + 1 < start + count) {
            read_inputs(unit_of(ui + 1));
        }
        // rotation of the normalised tiles
        cbnr.wait_front(DT);
        cbrot.reserve_back(DT);
        const uint32_t src = get_read_ptr(cb_nr);
        const uint32_t dst = get_write_ptr(cb_rot);
#ifndef QK_DIAG
#define QK_DIAG 0  // a42 timing diagnostics (wrong results): 8 no rotation copies
#endif
        for (uint32_t f = 0; f < ((QK_DIAG & 8) ? 0u : 2 * DT); ++f) {  // destination face column: tile f / 2, faces (f % 2, 2 + f % 2)
            const uint32_t dc = f >> 1, dw = f & 1;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t d_addr = dst + dc * FP + (2 * h + dw) * FACE;
                uint32_t s_addr = zero_l1;
                if (f < 2 * HALF_F) {
                    const uint32_t s = f < HALF_F ? f + HALF_F : f - HALF_F;
                    s_addr = src + (s >> 1) * FP + (2 * h + (s & 1)) * FACE;
                }
                noc_async_read(get_noc_addr(s_addr), d_addr, FACE);
            }
        }
        noc_async_read_barrier();
        cbrot.push_back(DT);
        cbnr.pop_front(DT);
    }
}
