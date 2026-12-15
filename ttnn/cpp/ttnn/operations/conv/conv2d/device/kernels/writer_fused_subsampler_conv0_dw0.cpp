// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 0+1 Writer:
// Writes [B, H2=896, W2=32, C=256] TILE output to DRAM and applies mask1 (writes exact zero tile when h2 >= L2[b]).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t lens_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H2 = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto lens_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_id_zero = tt::CBIndex::c_6;

    const uint32_t tile_bytes = get_tile_size(cb_id_out);  // 2048
    constexpr uint32_t lens_row_bytes = 64;                // 16 int32 values (64B DRAM aligned)

    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_lens = TensorAccessor(lens_args, lens_addr);

    CircularBuffer cb_out(cb_id_out);
    CircularBuffer cb_zero(cb_id_zero);

    // Read sub_lens once using cb_zero as scratch, then zero out cb_zero as our mask1 zero tile!
    cb_zero.reserve_back(2);
    const uint32_t zero_l1 = cb_zero.get_write_ptr();
    for (uint32_t b = 0; b < B; ++b) {
        noc.async_read(s_lens, CoreLocalMem<uint32_t>(zero_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
    }
    noc.async_read_barrier();

    volatile tt_l1_ptr uint32_t* lens_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
    uint32_t L2_arr[64];
    for (uint32_t b = 0; b < B; ++b) {
        L2_arr[b] = lens_ptr[b * 16 + 2];
    }
    for (uint32_t k = 0; k < 512; ++k) {
        lens_ptr[k] = 0;
    }

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t row_id = start_row + i;
        const uint32_t b = row_id / H2;
        const uint32_t h2 = row_id - b * H2;
        const bool valid = (h2 < L2_arr[b]);
        const uint32_t out_page_base = row_id * 8;

        cb_out.wait_front(8);
        const uint32_t l1_addr = cb_out.get_read_ptr();
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t src_addr = valid ? (l1_addr + j * tile_bytes) : zero_l1;
            noc.async_write(
                CoreLocalMem<uint32_t>(src_addr),
                s_out,
                tile_bytes,
                {},
                {.page_id = out_page_base + j});
        }
        noc.async_writes_flushed();
        cb_out.pop_front(8);
    }
    noc.async_write_barrier();
}
