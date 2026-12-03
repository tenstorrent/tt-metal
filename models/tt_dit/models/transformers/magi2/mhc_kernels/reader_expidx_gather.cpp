// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routing index (expert_kernel.routing_index), pass 2: gather. Core g < G (g = h * 32 + e) concatenates
// expert e's per-chunk token lists of head h (pass 1, chunk order = token order) into its x_row_index region
// [g * N, (g + 1) * N) (rows past the count hold HL * N, as the ops' version), core G sums the chunk counts into
// counts [1, G]. Same values as CoreMultiHeadMoE._fused_inputs.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t list_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t xri_addr = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_cnt = get_compile_time_arg_val(0);   // HL * P cnt rows
    constexpr uint32_t cb_lists = get_compile_time_arg_val(1); // P list slots of LMAX words
    constexpr uint32_t cb_run = get_compile_time_arg_val(2);   // N words
    constexpr auto cnt_args = TensorAccessorArgs<3>();
    constexpr auto list_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();
    constexpr auto xri_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW = 32 * 4;
    constexpr uint32_t G = IX_HL * 32;

    const uint32_t me = get_absolute_logical_x() * IX_GRID_Y + get_absolute_logical_y();
    if (me > G) {
        return;
    }
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto list_acc = TensorAccessor(list_args, list_addr, IX_LMAX * 4);
    const auto counts_acc = TensorAccessor(counts_args, counts_addr, G * 4);
    const auto xri_acc = TensorAccessor(xri_args, xri_addr, G * IX_N * 4);

    Noc noc;
    CircularBuffer cbc(cb_cnt), cbl(cb_lists), cbr(cb_run);
    cbc.reserve_back(1);
    cbl.reserve_back(1);
    cbr.reserve_back(1);
    const uint32_t cnt_l1 = cbc.get_write_ptr();
    const uint32_t lists_l1 = cbl.get_write_ptr();
    const uint32_t run_l1 = cbr.get_write_ptr();
    volatile tt_l1_ptr uint32_t* cntv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    volatile tt_l1_ptr uint32_t* run = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(run_l1);

    if (me == G) {  // counts[h * 32 + e] = sum over the head's chunks
        for (uint32_t r = 0; r < IX_HL * IX_P; ++r) {
            noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + r * ROW), ROW, {.page_id = r}, {});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t h = 0; h < IX_HL; ++h) {
            for (uint32_t e = 0; e < 32; ++e) {
                uint32_t s = 0;
                for (uint32_t c = 0; c < IX_P; ++c) {
                    s += cntv[(h * IX_P + c) * 32 + e];
                }
                run[h * 32 + e] = s;
            }
        }
        EX_STORE_FENCE();  // the counts' stores land in L1 before the NoC reads them
        noc.async_write(CoreLocalMem<uint32_t>(run_l1), counts_acc, G * 4, {}, {.page_id = 0});
        noc.async_write_barrier();
        return;
    }

    const uint32_t h = me / 32, e = me % 32;
    for (uint32_t c = 0; c < IX_P; ++c) {
        noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + c * ROW), ROW, {.page_id = h * IX_P + c}, {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t c = 0; c < IX_P; ++c) {
        const uint32_t k = cntv[c * 32 + e];
        if (k > 0) {
            const uint32_t bytes = (k * 4 + 63) & ~63u;
            noc.async_read(
                list_acc,
                CoreLocalMem<uint32_t>(lists_l1 + c * IX_LMAX * 4),
                bytes,
                {.page_id = (h * IX_P + c) * 32 + e},
                {});
        }
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    uint32_t pos = 0;
    for (uint32_t c = 0; c < IX_P; ++c) {
        const uint32_t k = cntv[c * 32 + e];
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists_l1 + c * IX_LMAX * 4);
        for (uint32_t i = 0; i < k; ++i) {
            run[pos + i] = src[i];
        }
        pos += k;
    }
#if IX_NOPAD  // the expert kernel reads only the first counts[g] entries: write those (64-byte rounded) only
    const uint32_t nbytes = pos == 0 ? 64 : (pos * 4 + 63) & ~63u;
    for (uint32_t q = pos; q < nbytes / 4; ++q) {
        run[q] = IX_HL * IX_N;
    }
#else
    for (; pos < IX_N; ++pos) {
        run[pos] = IX_HL * IX_N;
    }
    constexpr uint32_t nbytes = IX_N * 4;
#endif
    EX_STORE_FENCE();  // the row ids' stores land in L1 before the NoC reads them
    noc.async_write(CoreLocalMem<uint32_t>(run_l1), xri_acc, nbytes, {}, {.page_id = 0, .offset_bytes = me * IX_N * 4});
    noc.async_write_barrier();
}
