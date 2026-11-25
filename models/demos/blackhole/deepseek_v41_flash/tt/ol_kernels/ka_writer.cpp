// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_KAPPEND key append, writer: per step wait for the re-tilized block (cb_out), write its 4 tiles to the slab
// named by meta (0 k_cache / 1 k_head) unless skipped, barrier, signal cb_done. CT: 0 cb_out, 1 cb_done, 2 cb_meta, 3
// STEPS, 4 TB_C, then TensorAccessorArgs(k_cache), (k_head). Common: k_cache addr, k_head addr.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_done = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t STEPS = get_compile_time_arg_val(3);
    constexpr uint32_t TB_C = get_compile_time_arg_val(4);
    constexpr auto c_args = TensorAccessorArgs<5>();
    constexpr auto h_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr uint32_t WT = 4;
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), TB_C);
    const auto h_acc = TensorAccessor(h_args, get_common_arg_val<uint32_t>(1), TB_C);
    Noc noc;
    CircularBuffer out(cb_out), done(cb_done), meta(cb_meta);
    for (uint32_t i = 0; i < STEPS; ++i) {
        meta.wait_front(1);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_read_ptr());
        const bool skip = mp[0] != 0;
        const uint32_t tile_base = mp[1];
        const uint32_t s = mp[2];
        out.wait_front(WT);
        if (!skip) {
            for (uint32_t t = 0; t < WT; ++t) {
                if (s == 0) {
                    noc.async_write(
                        out, c_acc, TB_C, {.offset_bytes = t * TB_C}, {.page_id = tile_base + t, .offset_bytes = 0});
                } else {
                    noc.async_write(
                        out, h_acc, TB_C, {.offset_bytes = t * TB_C}, {.page_id = tile_base + t, .offset_bytes = 0});
                }
            }
            noc.async_write_barrier();
        }
        out.pop_front(WT);
        meta.pop_front(1);
        done.reserve_back(1);
        done.push_back(1);
    }
}
