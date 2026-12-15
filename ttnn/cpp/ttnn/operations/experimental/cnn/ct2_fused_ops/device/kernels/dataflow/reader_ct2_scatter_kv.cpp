// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t slots_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t tile_count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_buf_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t blk = get_compile_time_arg_val(3);
    constexpr uint32_t B_enc = get_compile_time_arg_val(4);
    constexpr uint32_t tiles_per_seq_src = get_compile_time_arg_val(5);

    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto slots_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const auto ssrc = TensorAccessor(src_args, src_addr);
    const auto sslots = TensorAccessor(slots_args, slots_addr);
    const Noc noc;
    CircularBuffer cb_buf(cb_buf_id);
    CircularBuffer cb_scratch(cb_scratch_id);

    noc.async_read(sslots, cb_scratch, B_enc * 4, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr int32_t* sp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_scratch.get_write_ptr());
    int32_t S[16];
    for (uint32_t b = 0; b < B_enc; ++b) {
        S[b] = sp[b];
    }

    uint32_t t = 0;
    while (t < tile_count) {
        const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
        cb_buf.reserve_back(n);
        bool any_read = false;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pid = tile_start + t + i;
            const uint32_t b = pid / tiles_per_seq_src;
            if (S[b] >= 0) {
                noc.async_read(ssrc, cb_buf, tile_bytes, {.page_id = pid}, {.offset_bytes = i * tile_bytes});
                any_read = true;
            }
        }
        if (any_read) {
            noc.async_read_barrier();
        }
        cb_buf.push_back(n);
        t += n;
    }
}
