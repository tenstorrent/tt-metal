// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix + statistics (mhc_stats.mhc_post_stats): per unit (row tile r, chunk q), per column c of the
// chunk the N new stream tiles (pages (r * N + o) * CT + c), then the unit's 1 + WT fp32 partial tiles (pages
// (r * NQ + q) * (1 + WT) + i).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t part_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t CT = get_compile_time_arg_val(3);
    constexpr uint32_t CC = get_compile_time_arg_val(4);
    constexpr uint32_t NQ = get_compile_time_arg_val(5);
    constexpr uint32_t WT = get_compile_time_arg_val(6);
    constexpr uint32_t RT = get_compile_time_arg_val(7);
    constexpr uint32_t J = get_compile_time_arg_val(8);
    constexpr auto out_args = TensorAccessorArgs<9>();
    constexpr auto part_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t U = 1 + WT;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
#if MHC_ROT
#define MHC_ROTC(cl) (((cl) + (q >> 1)) % CC)  // a42 "postrot" (reader_mhc_post_stats.cpp)
#else
#define MHC_ROTC(cl) (cl)
#endif
    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const uint32_t part_page = get_local_cb_interface(cb_part).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_part = TensorAccessor(part_args, part_addr);

    Noc noc;
    CircularBuffer cbo(cb_out), cbp(cb_part);
#if MHC_RMAJOR
    // a42 "postrm": units u = r * NQ + q dealt in order
    {
        constexpr uint32_t UBASE = MHC_TOTAL / MHC_NCORES, UREM = MHC_TOTAL % MHC_NCORES;
        const uint32_t ucount = UBASE + (core_i < UREM ? 1 : 0);
        const uint32_t ustart = core_i * UBASE + (core_i < UREM ? core_i : UREM);
        for (uint32_t s = 0; s < ucount; ++s) {
            const uint32_t u = ustart + s;
            const uint32_t r = u / NQ, qq = u - (u / NQ) * NQ;
            for (uint32_t cl = 0; cl < CC; ++cl) {
                const uint32_t c = qq * CC + cl;
                cbo.wait_front(N);
                for (uint32_t o = 0; o < N; ++o) {
                    noc.async_write(cbo, s_out, out_page, {.offset_bytes = o * out_page},
                                    {.page_id = (r * N + o) * CT + c});
                }
                noc.async_write_barrier();
                cbo.pop_front(N);
            }
            cbp.wait_front(U);
            for (uint32_t i = 0; i < U; ++i) {
                noc.async_write(cbp, s_part, part_page, {.offset_bytes = i * part_page}, {.page_id = u * U + i});
            }
            noc.async_write_barrier();
            cbp.pop_front(U);
        }
        (void)q;
        (void)j;
        return;
    }
#endif
    for (uint32_t r = j; r < RT; r += J) {
#if MHC_PRB
        // a42 "postrb": the unit's CC x N new tiles under one write barrier (CB_OUT holds two units)
        cbo.wait_front(CC * N);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            const uint32_t c = q * CC + MHC_ROTC(cl);
            for (uint32_t o = 0; o < N; ++o) {
                noc.async_write(cbo, s_out, out_page, {.offset_bytes = (cl * N + o) * out_page},
                                {.page_id = (r * N + o) * CT + c});
            }
        }
        noc.async_write_barrier();
        cbo.pop_front(CC * N);
        if (false)
#endif
        for (uint32_t cl = 0; cl < CC; ++cl) {
            const uint32_t c = q * CC + MHC_ROTC(cl);
            cbo.wait_front(N);
            for (uint32_t o = 0; o < N; ++o) {
                noc.async_write(cbo, s_out, out_page, {.offset_bytes = o * out_page}, {.page_id = (r * N + o) * CT + c});
            }
            noc.async_write_barrier();
            cbo.pop_front(N);
        }
        cbp.wait_front(U);
        for (uint32_t i = 0; i < U; ++i) {
            noc.async_write(cbp, s_part, part_page, {.offset_bytes = i * part_page}, {.page_id = (r * NQ + q) * U + i});
        }
        noc.async_write_barrier();
        cbp.pop_front(U);
    }
}
