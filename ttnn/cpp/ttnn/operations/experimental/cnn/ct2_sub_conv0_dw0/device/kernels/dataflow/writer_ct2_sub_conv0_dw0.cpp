// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t len_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_strips = get_arg_val<uint32_t>(2);
    const uint32_t sb[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(6)};
    const uint32_t sh_s[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(7)};
    const uint32_t sh_n[2] = {get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(8)};

    constexpr uint32_t cb_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_scratch_id = get_compile_time_arg_val(1);
    constexpr uint32_t B = get_compile_time_arg_val(2);
    constexpr uint32_t H2 = get_compile_time_arg_val(3);

    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto len_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const auto sout = TensorAccessor(out_args, out_addr);
    const auto slen = TensorAccessor(len_args, len_addr);
    const Noc noc;
    CircularBuffer cb_out(cb_out_id);
    CircularBuffer cb_w_scratch(cb_w_scratch_id);

    // Scratch layout: [0..2047] = zero tile (2048B), [2048..2048+8*B-1] = lengths
    for (uint32_t off = 0; off < TILE_BYTES; off += FACE_BYTES) {
        noc.async_read(
            UnicastEndpoint{},
            cb_w_scratch,
            FACE_BYTES,
            {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
            {.offset_bytes = off});
    }
    noc.async_read(slen, cb_w_scratch, 2 * B * 4, {.page_id = 0}, {.offset_bytes = TILE_BYTES});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const uint32_t scratch_base = cb_w_scratch.get_write_ptr();
    const volatile tt_l1_ptr int32_t* len_ptr =
        reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_base + TILE_BYTES);
    uint32_t L2[16];
    for (uint32_t b = 0; b < B; ++b) {
        L2[b] = static_cast<uint32_t>(len_ptr[B + b]);
    }

    for (uint32_t si = 0; si < n_strips; ++si) {
        const uint32_t b = sb[si];
        const uint32_t h2_start = sh_s[si];
        const uint32_t h2_cnt = sh_n[si];
        const uint32_t l2_b = L2[b];

        for (uint32_t i = 0; i < h2_cnt; ++i) {
            const uint32_t h2 = h2_start + i;
            const uint32_t row_tile_base = (b * H2 + h2) * 8;
            const bool valid = (h2 < l2_b);

            cb_out.wait_front(8);
            if (valid) {
                for (uint32_t c = 0; c < 8; ++c) {
                    noc.async_write(
                        cb_out,
                        sout,
                        TILE_BYTES,
                        {.offset_bytes = c * TILE_BYTES},
                        {.page_id = row_tile_base + c, .offset_bytes = 0});
                }
            } else {
                for (uint32_t c = 0; c < 8; ++c) {
                    noc.async_write(
                        cb_w_scratch,
                        sout,
                        TILE_BYTES,
                        {.offset_bytes = 0},
                        {.page_id = row_tile_base + c, .offset_bytes = 0});
                }
            }
            noc.async_writes_flushed();
            cb_out.pop_front(8);
        }
    }
    noc.async_write_barrier();
}
