// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 RoPE apply (eltwise_kernel.rope_apply): per position p = r * Ct + c the fp32 tiles x[p], rot[p] and the
// table tiles cos / sin of row-tile r % RTM (page (r % RTM) * Ct + c), in that order, into CB_IN (4 tiles).
//
// RP_ROT = 1: no rot tensor; the rotation tile is built here from x's own row-tile, exactly (data movement only):
// rot[:, k] = x[:, k + HALF] for k < HALF, x[:, k - HALF] for HALF <= k < 2 HALF, 0 past 2 HALF (the sign of the
// first half is in the caller's sin table). HALF is a multiple of 16, so whole 16-wide face columns move: face
// column f (= tile f / 2, face column f % 2 of faces (0, 1) / (2, 3); 1 KB per fp32 face) takes face column
// f + RP_HALF_F or f - RP_HALF_F.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rot_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t RTM = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto rot_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t FP = 4096, FACE = 1024;

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_rot = TensorAccessor(rot_args, rot_addr);
    const auto s_cos = TensorAccessor(cos_args, cos_addr);
    const auto s_sin = TensorAccessor(sin_args, sin_addr);

    Noc noc;
    CircularBuffer cbi(cb_in);
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;
        const uint32_t tp = (r % RTM) * Ct + c;
        cbi.reserve_back(4);
        noc.async_read(s_x, cbi, FP, {.page_id = p}, {.offset_bytes = 0});
        noc.async_read(s_cos, cbi, FP, {.page_id = tp}, {.offset_bytes = FP});
#if RP_ROT
        const uint32_t rot_base = get_write_ptr(cb_in) + 2 * FP;
        for (uint32_t w = 0; w < 2; ++w) {
            const uint32_t f = 2 * c + w;  // destination face column
            if (f < 2 * RP_HALF_F) {
                const uint32_t s = f < RP_HALF_F ? f + RP_HALF_F : f - RP_HALF_F;
                const uint32_t src_page = r * Ct + (s >> 1);
                for (uint32_t h = 0; h < 2; ++h) {
                    noc.async_read(s_x, cbi, FACE, {.page_id = src_page, .offset_bytes = (2 * h + (s & 1)) * FACE},
                                   {.offset_bytes = 2 * FP + (2 * h + w) * FACE});
                }
            } else {
                for (uint32_t h = 0; h < 2; ++h) {
                    volatile tt_l1_ptr uint32_t* z =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_base + (2 * h + w) * FACE);
                    for (uint32_t i = 0; i < FACE / 4; ++i) {
                        z[i] = 0;
                    }
                }
            }
        }
#else
        noc.async_read(s_rot, cbi, FP, {.page_id = p}, {.offset_bytes = 2 * FP});
#endif
        noc.async_read(s_sin, cbi, FP, {.page_id = tp}, {.offset_bytes = 3 * FP});
        noc.async_read_barrier();
        cbi.push_back(4);
    }
}
