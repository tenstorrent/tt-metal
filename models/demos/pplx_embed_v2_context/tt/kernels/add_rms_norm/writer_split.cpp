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
    // SPLIT: flattened tile range [t0, t1), schedule as in reader_split.cpp; RTAs 6..9 = NOC x/y of the
    // previous / next core in the split order (partial sum(y^2) exchange)
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);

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

    const uint32_t r_first = t0 / Wt, c_head = t0 - r_first * Wt;
    const uint32_t r_last = (t1 - 1) / Wt, c_tail = t1 - r_last * Wt;
    const bool has_head = c_head != 0, has_tail = c_tail != Wt;
    CircularBuffer cb_send(tt::CBIndex::c_27);
    const uint32_t part_bytes = get_tile_size(tt::CBIndex::c_27);
    auto write_y = [&](uint32_t row, uint32_t c0, uint32_t c1) {
        for (uint32_t j0 = c0; j0 < c1; j0 += wblk) {
            cb_y.wait_front(wblk);
            const uint32_t src = cb_y.get_read_ptr();
            for (uint32_t d = 0; d < wblk; ++d) {
                const uint32_t page = row * Wt + j0 + d;
                if constexpr (y_local) {
                    noc_async_write(src + d * y_tile_bytes, get_noc_addr(y_addr + (page - t0) * y_tile_bytes), y_tile_bytes);
                } else {
                    noc.async_write(cb_y, y, y_tile_bytes, {.offset_bytes = d * y_tile_bytes}, {.page_id = page});
                }
            }
            noc_async_writes_flushed();
            cb_y.pop_front(wblk);
        }
    };
    auto write_n = [&](uint32_t row, uint32_t c0, uint32_t c1) {
        for (uint32_t j0 = c0; j0 < c1; j0 += wblk) {
            cb_n.wait_front(wblk);
            for (uint32_t d = 0; d < wblk; ++d) {
                noc.async_write(cb_n, n, n_tile_bytes, {.offset_bytes = d * n_tile_bytes}, {.page_id = row * Wt + j0 + d});
            }
            noc_async_writes_flushed();
            cb_n.pop_front(wblk);
        }
    };
    // our partial for a shared row -> the neighbour's mailbox CB (same L1 address on every core), then its semaphore
    auto send = [&](uint32_t mb_cb, uint32_t sem, uint32_t nx, uint32_t ny) {
        CircularBuffer cb_mb(mb_cb);
        const uint32_t dst = cb_mb.get_write_ptr();
        cb_send.wait_front(1);
        noc_async_write(cb_send.get_read_ptr(), get_noc_addr(nx, ny, dst), part_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(sem)), 1);
        cb_send.pop_front(1);
    };
    if (has_head) {
        write_y(r_first, c_head, Wt);
        send(tt::CBIndex::c_30, 1, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7));  // previous core's tail row
    }
    if (has_tail) {
        write_y(r_last, 0, c_tail);
        send(tt::CBIndex::c_29, 0, get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9));  // next core's head row
    }
    for (uint32_t row = r_first + (has_head ? 1 : 0); row + (has_tail ? 1 : 0) <= r_last; ++row) {
        write_y(row, 0, Wt);
        write_n(row, 0, Wt);
    }
    if (has_head) {
        write_n(r_first, c_head, Wt);
    }
    if (has_tail) {
        write_n(r_last, 0, c_tail);
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}
