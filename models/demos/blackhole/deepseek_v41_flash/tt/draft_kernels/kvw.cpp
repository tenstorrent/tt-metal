// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter cache writes: NI calls of paged_update_cache (bf16 paged cache [NB,1,BS,512] TILE, one page-table row per input
// row) as one program. Input row b = row 0 of tile row b of src [1,T,R,512] TILE (what paged_update_cache takes from the
// height-sharded copy of src). Call j writes row b to cache row idx_j[b] (skipped when idx_j[b] == 0xFFFFFFFF) of block
// pt[b][idx / BS]. Each core owns the rows of one page-table user and replays the calls in order (j outer, b ascending,
// a write barrier between calls), so a cache row written twice ends with the later value, as with the separate calls.
// Only the 2 x 32 B face pieces of the target row are written; the stock read-modify-write leaves the other rows as they were.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t NI = get_compile_time_arg_val(1);     // index tensors (calls)
    constexpr uint32_t T = get_compile_time_arg_val(2);      // input rows
    constexpr uint32_t PW = get_compile_time_arg_val(3);     // page-table entries per row
    constexpr uint32_t BS = get_compile_time_arg_val(4);     // cache block size (rows)
    constexpr uint32_t MAXR = get_compile_time_arg_val(5);   // rows per core (scratch slots)
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto pt_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDX_B = ((T * 4 + 63) / 64) * 64;
    constexpr uint32_t PT_B = ((PW * 4 + 63) / 64) * 64;
    // scratch: [rows x 32 pieces x 64 B] row pieces | [NI x IDX_B] index vectors | [rows x PT_B] page-table rows
    constexpr uint32_t B_ROW = 0, B_IDX = MAXR * 32 * 64, B_PT = B_IDX + NI * IDX_B;

    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_common_arg_val<uint32_t>(2);

    Noc noc;
    const auto src_acc = TensorAccessor(src_args, src_addr, 2048);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr, PW * 4);
    const auto cache_acc = TensorAccessor(cache_args, cache_addr, 2048);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();

    for (uint32_t j = 0; j < NI; ++j) {
        const auto idx_acc = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(3 + j), T * 4);
        noc.async_read(idx_acc, cb, T * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = B_IDX + j * IDX_B});
    }
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t b = get_arg_val<uint32_t>(1 + i);
        noc.async_read(pt_acc, cb, PW * 4, {.page_id = b, .offset_bytes = 0}, {.offset_bytes = B_PT + i * PT_B});
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t d = B_ROW + (i * 32 + 2 * k) * 64;
            noc.async_read(src_acc, cb, 32, {.page_id = b * 16 + k, .offset_bytes = 0}, {.offset_bytes = d});
            noc.async_read(src_acc, cb, 32, {.page_id = b * 16 + k, .offset_bytes = 512}, {.offset_bytes = d + 64});
        }
    }
    noc.async_read_barrier();

    for (uint32_t j = 0; j < NI; ++j) {
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_IDX + j * IDX_B);
        for (uint32_t i = 0; i < nrows; ++i) {
            const uint32_t b = get_arg_val<uint32_t>(1 + i);
            const uint32_t v = idx[b];
            if (v == 0xFFFFFFFFu) {
                continue;
            }
            volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_PT + i * PT_B);
            const uint32_t blk = pt[v / BS];
            const uint32_t r = v % BS;
            const uint32_t tile0 = (blk * (BS / 32) + (r >> 5)) * 16;
            const uint32_t rr = r & 31;
            const uint32_t off = ((rr >> 4) << 10) + ((rr & 15) << 5);
            for (uint32_t k = 0; k < 16; ++k) {
                const uint32_t s = B_ROW + (i * 32 + 2 * k) * 64;
                noc.async_write(cb, cache_acc, 32, {.offset_bytes = s}, {.page_id = tile0 + k, .offset_bytes = off});
                noc.async_write(cb, cache_acc, 32, {.offset_bytes = s + 64}, {.page_id = tile0 + k, .offset_bytes = off + 512});
            }
        }
        noc.async_write_barrier();
    }
}
