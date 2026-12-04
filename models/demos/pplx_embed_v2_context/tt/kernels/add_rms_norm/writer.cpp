// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for [y = a + b,] n = rms_norm(y): each tile row of y (when fused), then of n, in blocks of blk tiles.
//
// Compile-time args: Wt, blk, fuse_add, TensorAccessorArgs(y), TensorAccessorArgs(n)
// Runtime args: y_addr, n_addr, num_rows, start_row

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

template <typename Accessor>
FORCE_INLINE void write_row(
    Noc& noc,
    CircularBuffer& cb,
    const Accessor& dst,
    uint32_t tile_bytes,
    uint32_t first_page,
    uint32_t Wt,
    uint32_t blk) {
    for (uint32_t j0 = 0; j0 < Wt; j0 += blk) {
        cb.wait_front(blk);
        for (uint32_t d = 0; d < blk; ++d) {
            noc.async_write(cb, dst, tile_bytes, {.offset_bytes = d * tile_bytes}, {.page_id = first_page + j0 + d});
        }
        noc.async_writes_flushed();
        cb.pop_front(blk);
    }
}

// dense-5: y into this core's own L1 slice of the (core-local layout) residual buffer, slot i * Wt + j
FORCE_INLINE void write_row_local(
    CircularBuffer& cb, uint32_t base, uint32_t tile_bytes, uint32_t first_slot, uint32_t Wt, uint32_t blk) {
    for (uint32_t j0 = 0; j0 < Wt; j0 += blk) {
        cb.wait_front(blk);
        const uint32_t src = cb.get_read_ptr();
        for (uint32_t d = 0; d < blk; ++d) {
            noc_async_write(src + d * tile_bytes, get_noc_addr(base + (first_slot + j0 + d) * tile_bytes), tile_bytes);
        }
        noc_async_writes_flushed();
        cb.pop_front(blk);
    }
}

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t blk = get_compile_time_arg_val(1);
    constexpr bool fuse_add = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t wblk = get_compile_time_arg_val(3);  // tiles per write chunk (multiple of blk, divides Wt)
    constexpr auto y_args = TensorAccessorArgs<4>();
    constexpr auto n_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr bool y_local = get_compile_time_arg_val(n_args.next_compile_time_args_offset()) != 0;
    // dense-5: gamma_w = the WRITER loads gamma (row-major fp32 replica page g_page, RTA 5, accessor g_args): it is idle
    // until compute's first y tiles, so the load + local replication (~9 us of NOC self-copies) overlaps the reader's
    // first row. Same CB bytes as the reader's gamma_rows path (bit-identical).
    constexpr bool gamma_w = get_compile_time_arg_val(n_args.next_compile_time_args_offset() + 1) != 0;
    constexpr auto g_args = TensorAccessorArgs<n_args.next_compile_time_args_offset() + 2>();

    constexpr uint32_t y_cb_id = tt::CBIndex::c_16;
    constexpr uint32_t n_cb_id = tt::CBIndex::c_17;

    Noc noc;
    CircularBuffer cb_y(y_cb_id);
    CircularBuffer cb_n(n_cb_id);
    const uint32_t y_tile_bytes = fuse_add ? get_tile_size(y_cb_id) : 0;
    const uint32_t n_tile_bytes = get_tile_size(n_cb_id);
    const auto y = TensorAccessor(y_args, y_addr);
    const auto n = TensorAccessor(n_args, n_addr);

    if constexpr (gamma_w) {
        constexpr uint32_t ROW = 64;
        constexpr uint32_t FACE = 1024;
        const uint32_t g_addr = get_arg_val<uint32_t>(4);
        const uint32_t g_page = get_arg_val<uint32_t>(5);
        const auto g = TensorAccessor(g_args, g_addr);
        CircularBuffer cb_gamma(tt::CBIndex::c_3);
        CircularBuffer cb_stage(tt::CBIndex::c_5);
        const uint32_t g_tile_bytes = get_tile_size(tt::CBIndex::c_3);
        cb_gamma.reserve_back(Wt);
        const uint32_t stage = cb_stage.get_write_ptr();
        const uint32_t gbase = cb_gamma.get_write_ptr();
        noc_async_read(g.get_noc_addr(g_page), stage, Wt * 2 * ROW);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t dst = gbase + j * g_tile_bytes;
            noc_async_read(get_noc_addr(stage + j * 2 * ROW), dst, ROW);
            noc_async_read(get_noc_addr(stage + j * 2 * ROW + ROW), dst + FACE, ROW);
        }
        noc_async_read_barrier();
        for (uint32_t r = 1; r < 16; r <<= 1) {
            for (uint32_t j = 0; j < Wt; ++j) {
                const uint32_t t = gbase + j * g_tile_bytes;
                noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
            }
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t t = gbase + j * g_tile_bytes;
            noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
        }
        noc_async_read_barrier();
        cb_gamma.push_back(Wt);
    }

    for (uint32_t row = start_row; row < start_row + num_rows; ++row) {
        if constexpr (fuse_add && y_local) {
            write_row_local(cb_y, y_addr, y_tile_bytes, (row - start_row) * Wt, Wt, wblk);
        } else if constexpr (fuse_add) {
            write_row(noc, cb_y, y, y_tile_bytes, row * Wt, Wt, wblk);
        }
        write_row(noc, cb_n, n, n_tile_bytes, row * Wt, Wt, wblk);
    }
    noc.async_write_barrier();
}
