// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker BRISC of gdn_in: wait for the exchange core's `row` flag, expand the gathered packed row (64 B per tile in
// `stage`) into row 0 of the k_tiles in0 tiles, kb tiles per push (rows 1-31 are never written; output rows 1-31 are
// unused), then write the nc output tiles per chunk with rows 1-31 zero (row 0 copied into zeroed staging tiles, as
// the chain's output of a zero-padded row; tiles at or past `out_tiles` are bank padding) and the stamps.
// Compile-time args: 0 in0 cb, 1 out cb, 2 k_tiles, 3 kb, 4 row sem id, 5 chunks, 6 nc, 7 do_mm, 8 stamp cb,
//   9 stamps on, 10 output tiles, 11 staging cb (nc tiles), 12.. accessor args (out, stamps).
// Runtime args: 0 stage addr, 1 out addr, 2 first output tile, 3 stamps addr, 4 stamp row.
// Define GDN_IN_ROWS (default 1): the gathered rows 0..GDN_IN_ROWS-1, packed tile-major in `stage` (halfprog
// expand_rows), go into the in0 tiles and out of the output tiles (rows past them zero). Define GDN_IN_QKV = q:
// output tiles below q are also written to the tensor at runtime arg 5 (accessor args after the stamps').
// Define GDN_IN_SLICES (with GDN_IN_SHORT_TILES): the rows come in that many slices, each announced by a mark behind
// the stage's rows (gr_span.h STAGE_MARKS), and go on to compute one by one, its number in CB GDN_MM_ORDER.  This RISC
// clears the marks and only then raises the caster's count (runtime args 6-7 its NoC (x, y)). Named compile-time args
// post_semaphore / post_x / post_y (inside the fused GDN half; 0xFF: none): +1 there once this core's output tiles are
// written.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
constexpr uint32_t c_out = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t kb = get_compile_time_arg_val(3);
constexpr uint32_t row_sem = get_compile_time_arg_val(4);
constexpr uint32_t chunks = get_compile_time_arg_val(5);
constexpr uint32_t nc = get_compile_time_arg_val(6);
constexpr uint32_t do_mm = get_compile_time_arg_val(7);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(8);
constexpr uint32_t stamps_on = get_compile_time_arg_val(9);
constexpr uint32_t out_tiles = get_compile_time_arg_val(10);
constexpr uint32_t staging_cb = get_compile_time_arg_val(11);
constexpr auto out_args = TensorAccessorArgs<12>();
constexpr auto stamp_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t packed_tile_bytes = 64;
#ifndef GDN_IN_ROWS
#define GDN_IN_ROWS 1
#endif
constexpr uint32_t x_rows = GDN_IN_ROWS;
static_assert(x_rows >= 1 && x_rows <= 16, "rows of faces 0 and 1 only");
// Define GDN_IN_SHORT_TILES: in0 and out are x_rows x 32 tiles (face 0's rows, then face 1's).
#if defined(GDN_IN_SHORT_TILES)
constexpr uint32_t out_tile_bytes = 2 * x_rows * 32;
#else
constexpr uint32_t out_tile_bytes = tile_bytes;
#endif
#if defined(GDN_IN_QKV)
constexpr uint32_t qkv_tiles = GDN_IN_QKV;
constexpr auto qkv_args = TensorAccessorArgs<stamp_args.next_compile_time_args_offset()>();
#endif

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t stage = get_arg_val<uint32_t>(0);
    const uint32_t staging = get_write_ptr(staging_cb);
#if defined(GDN_IN_SLICES)
    constexpr uint32_t mark_bytes = 16, slice = k_tiles / GDN_IN_SLICES;
    volatile tt_l1_ptr uint32_t* marks = word(stage + k_tiles * out_tile_bytes);
    for (uint32_t s = 0; s < GDN_IN_SLICES; ++s) {
        marks[s * mark_bytes / 4] = 0;
    }
    settle(stage + k_tiles * out_tile_bytes + (GDN_IN_SLICES - 1) * mark_bytes);
    Ready::arrive(0, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7));
#endif
    if constexpr (do_mm) {
        zero_l1(staging, nc * tile_bytes);
    }
#if defined(GDN_IN_SLICES)
    cb_reserve_back(c_in0, k_tiles);
    for (uint32_t s = 0; s < GDN_IN_SLICES; ++s) {
        uint32_t device;
        do {
            invalidate_l1_cache();
            device = marks[s * mark_bytes / 4];
        } while (device == 0);
        cb_reserve_back(GDN_MM_ORDER, 1);
        word(get_write_ptr(GDN_MM_ORDER))[0] = device - 1;
        invalidate_l1_cache();
        cb_push_back(GDN_MM_ORDER, 1);
        cb_push_back(c_in0, slice);
    }
    noc_async_atomic_barrier();
#else
    Flag(row_sem).wait(1);
#endif
    stamps.mark();
#if defined(GDN_IN_SLICES)
#elif defined(GDN_IN_SHORT_TILES)
    // in0 is the stage itself: its packed rows are x_rows x 32 tiles
    cb_reserve_back(c_in0, k_tiles);
    cb_push_back(c_in0, k_tiles);
#else
    for (uint32_t k = 0; k < k_tiles; k += kb) {
        cb_reserve_back(c_in0, kb);
        if constexpr (x_rows == 1) {
            expand_row0(stage + k * packed_tile_bytes, kb, get_write_ptr(c_in0));
        } else {
            expand_rows(stage + k * x_rows * packed_tile_bytes, kb, x_rows, get_write_ptr(c_in0));
        }
        cb_push_back(c_in0, kb);
    }
#endif
    stamps.mark();
    if constexpr (do_mm) {
        const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
        const uint32_t first = get_arg_val<uint32_t>(2);
#if defined(GDN_IN_QKV)
        const auto qkv = TensorAccessor(qkv_args, get_arg_val<uint32_t>(5));
#endif
        for (uint32_t c = 0; c < chunks; ++c) {
            cb_wait_front(c_out, nc);
            const uint32_t rd = get_read_ptr(c_out);
            for (uint32_t j = 0; j < nc; ++j) {
                if constexpr (x_rows == 1) {
                    row0_into(rd + j * tile_bytes, staging + j * tile_bytes);
                } else {
                    rows_into(
                        rd + j * out_tile_bytes,
                        staging + j * tile_bytes,
                        x_rows,
                        out_tile_bytes == tile_bytes ? 512 : out_tile_bytes / 2);
                }
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < nc; ++j) {
                const uint32_t tile = first + c * nc + j;
                if (tile < out_tiles) {
                    noc_async_write(staging + j * tile_bytes, out.get_noc_addr(tile), tile_bytes);
                }
#if defined(GDN_IN_QKV)
                if (tile < qkv_tiles) {
                    noc_async_write(staging + j * tile_bytes, qkv.get_noc_addr(tile), tile_bytes);
                }
#endif
            }
            noc_async_write_barrier();
            cb_pop_front(c_out, nc);
        }
    }
    constexpr uint32_t post_semaphore = get_named_compile_time_arg_val("post_semaphore");
    if constexpr (post_semaphore != 0xFF) {
        Flag(post_semaphore).post(get_named_compile_time_arg_val("post_x"), get_named_compile_time_arg_val("post_y"));
        noc_async_atomic_barrier();
    }
    stamps.mark();
    stamps.merge(get_write_ptr(stamp_cb) + 64, 3);  // the reader's: start, first weight push, last weight push
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(3));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(4)));
    }
}
