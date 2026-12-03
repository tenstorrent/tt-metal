// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Per position p = r * Ct + c: writes the n_out output tiles out[r, o, c] (page (r*n_out + o)*Ct + c).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
#ifdef MHC_UNIT
    // a36 "pmss": the deal is over units of MHC_UNIT consecutive positions; after a unit's last position its partial
    // square-sum tile (CB MHC_CB_PART, fp32) goes to page unit of the partials tensor (common arg 1)
    const uint32_t num_pos = (BASE + (core_i < REM ? 1 : 0)) * MHC_UNIT;
    const uint32_t start_pos = (core_i * BASE + (core_i < REM ? core_i : REM)) * MHC_UNIT;
    constexpr auto part_args = TensorAccessorArgs<MHC_PART_ARGS>();
    const auto s_part = TensorAccessor(part_args, get_common_arg_val<uint32_t>(1));
    CircularBuffer cbpart(MHC_CB_PART);
    const uint32_t part_page = get_local_cb_interface(MHC_CB_PART).fifo_page_size;
#else
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);
#endif

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t n_out = get_compile_time_arg_val(1);
    constexpr uint32_t Ct = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();

    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);

    Noc noc;
    CircularBuffer cbo(cb_out);

#ifdef WR_BATCH
    // a36: up to WR_BATCH positions per write barrier (the output CB holds 2 batches)
    const uint32_t end_pos = start_pos + num_pos;
    for (uint32_t p0 = start_pos; p0 < end_pos;) {
        const uint32_t nb = end_pos - p0 < WR_BATCH ? end_pos - p0 : WR_BATCH;
        cbo.wait_front(nb * n_out);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const uint32_t p = p0 + bi;
            const uint32_t r = p / Ct;
            const uint32_t c = p - r * Ct;
            for (uint32_t o = 0; o < n_out; ++o) {
                noc.async_write(cbo, s_out, out_page, {.offset_bytes = (bi * n_out + o) * out_page},
                                {.page_id = (r * n_out + o) * Ct + c});
            }
        }
        noc.async_write_barrier();
        cbo.pop_front(nb * n_out);
        p0 += nb;
    }
#else
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;
        cbo.wait_front(n_out);
#if defined(CDIAG) && (CDIAG & 4)  // diagnostic (combine): no output writes
        for (uint32_t o = 0; o < 0; ++o) {
#else
        for (uint32_t o = 0; o < n_out; ++o) {
#endif
            noc.async_write(cbo, s_out, out_page, {.offset_bytes = o * out_page}, {.page_id = (r * n_out + o) * Ct + c});
        }
        noc.async_write_barrier();
        cbo.pop_front(n_out);
#ifdef MHC_UNIT
        if ((p + 1) % MHC_UNIT == 0) {
            cbpart.wait_front(1);
            noc.async_write(cbpart, s_part, part_page, {.offset_bytes = 0}, {.page_id = p / MHC_UNIT});
            noc.async_write_barrier();
            cbpart.pop_front(1);
        }
#endif
    }
#endif
}
