// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GDN recurrent state between the tile layout ([1,12,128,128] fp32 TILE, page head*16 + kt*4 + block) and the slice
// order ([1,1,192,1024] fp32 ROW_MAJOR, slice (head, block) at pages (head*4 + block)*4 .. + 4, key row i / column c at
// word 64 (i/2) + 16 (c/8) + 2 (c%8) + i%2). One (head, block) slice per core; this RISC moves key rows
// 64 half .. 64 half + 63 (two tile pages <-> two slice pages), the other RISC the other half.
// Compile-time args: 0 to_slice, 1 half; then TensorAccessorArgs of src, dst. Runtime args: 0 src, 1 dst addresses,
// 2 items, then per item (head, block).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"

namespace {
constexpr uint32_t to_slice = get_compile_time_arg_val(0);
constexpr uint32_t half = get_compile_time_arg_val(1);
constexpr uint32_t cb_in = 2 * half, cb_out = 2 * half + 1;
constexpr uint32_t page_bytes = 4096, pages = 2;
}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t items = get_arg_val<uint32_t>(2);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const Noc noc;
    const uint32_t in_l1 = CircularBuffer(cb_in).get_write_ptr();
    const uint32_t out_l1 = CircularBuffer(cb_out).get_write_ptr();
    const volatile uint32_t* in = reinterpret_cast<const volatile uint32_t*>(in_l1);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_l1);

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t head = get_arg_val<uint32_t>(3 + 2 * item);
        const uint32_t block = get_arg_val<uint32_t>(4 + 2 * item);
        uint32_t tile_pages[pages], slice_pages[pages];
        for (uint32_t j = 0; j < pages; ++j) {
            tile_pages[j] = head * 16 + (2 * half + j) * 4 + block;
            slice_pages[j] = (head * 4 + block) * 4 + 2 * half + j;
        }
        for (uint32_t j = 0; j < pages; ++j) {
            noc.async_read(
                src,
                CoreLocalMem<uint32_t>(in_l1),
                page_bytes,
                {.page_id = to_slice ? tile_pages[j] : slice_pages[j]},
                {.offset_bytes = j * page_bytes});
        }
        noc.async_read_barrier();
        noc.async_write_barrier();  // the previous item's writes have left the out buffer
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t r = i & 31;
            const uint32_t tile_row = (i >> 5) * 1024 + (r >> 4) * 512 + (r & 15) * 16;
            const uint32_t slice_row = 64 * (i >> 1) + (i & 1);
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t t = tile_row + (c >> 4) * 256 + (c & 15);
                const uint32_t s = slice_row + 16 * (c >> 3) + 2 * (c & 7);
                if constexpr (to_slice) {
                    out[s] = in[t];
                } else {
                    out[t] = in[s];
                }
            }
        }
        for (uint32_t j = 0; j < pages; ++j) {
            noc.async_write(
                CoreLocalMem<uint32_t>(out_l1 + j * page_bytes),
                dst,
                page_bytes,
                {},
                {.page_id = to_slice ? slice_pages[j] : tile_pages[j]});
        }
    }
    noc.async_write_barrier();
}
