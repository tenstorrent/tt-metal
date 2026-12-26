// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight worker BRISC of gdn_core, two phases.  A (in-proj): wait ROW_A, expand the gathered packed row into the in0
// tiles, write this core's projected tiles (rows 1-31 zero; tiles at or past out_tiles are bank padding), post PROJ to
// the exchange core.  B (has_b, out-proj): wait ROW_B, expand the gated row, write row 0 of each output tile into the
// RS core's outbox (64 B at 64 x tile), post OUTBOX per tile.
// Compile-time args: 0 has_b, 1 stamp cb, 2 stamps on, 3 staging cb; phase A 4-11: in0 cb, out cb, k_tiles, kb, row
//   sem, chunks, nc, out_tiles, 12 proj sem; phase B 13-19: in0 cb, out cb, k_tiles, kb, row sem, chunks, nc, 20 outbox
//   sem; 21.. accessor args (projected, stamps).
// Runtime args: 0 stage A, 1 projected addr, 2 first A tile, 3-4 exchange core NoC, 5 stage B, 6 first B tile,
//   7 outbox addr, 8-9 RS core NoC, 10 stamps addr, 11 stamp row.
// GR phase first (named gr_role 1 down / 2 gate / 0 none; ttnn/fused/gr_head): wait the program's GR flag to reach
// gr_flag_value (the exchange core's casts), expand the cast rows into the GR in0 tiles (down: the u row, 80 tiles;
// gate: the low-rank row, 12 tiles, and this column's four normalized tiles, plus a zero tile), then ship row 0 of the
// GR output tiles (down: the four fp32 per-branch partials; gate: the bf16 block tile) into the exchange core's
// staging and post its staged counter.  Runtime 12 GR cast region, 13 exchange staging, 14 piece offset, 15 column j.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t has_b = get_compile_time_arg_val(0);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(1);
constexpr uint32_t stamps_on = get_compile_time_arg_val(2);
constexpr uint32_t staging_cb = get_compile_time_arg_val(3);
constexpr uint32_t a_in0 = get_compile_time_arg_val(4), a_out = get_compile_time_arg_val(5);
constexpr uint32_t a_k = get_compile_time_arg_val(6), a_kb = get_compile_time_arg_val(7);
constexpr uint32_t a_row = get_compile_time_arg_val(8), a_chunks = get_compile_time_arg_val(9);
constexpr uint32_t a_nc = get_compile_time_arg_val(10), a_out_tiles = get_compile_time_arg_val(11);
constexpr uint32_t proj_sem = get_compile_time_arg_val(12);
constexpr uint32_t b_in0 = get_compile_time_arg_val(13), b_out = get_compile_time_arg_val(14);
constexpr uint32_t b_k = get_compile_time_arg_val(15), b_kb = get_compile_time_arg_val(16);
constexpr uint32_t b_row = get_compile_time_arg_val(17), b_chunks = get_compile_time_arg_val(18);
constexpr uint32_t b_nc = get_compile_time_arg_val(19), outbox_sem = get_compile_time_arg_val(20);
constexpr auto projected_args = TensorAccessorArgs<21>();
constexpr auto stamp_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;

template <uint32_t in0, uint32_t k_tiles, uint32_t kb>
FORCE_INLINE void expand(uint32_t stage) {
    for (uint32_t k = 0; k < k_tiles; k += kb) {
        cb_reserve_back(in0, kb);
        expand_row0(stage + k * 64, kb, get_write_ptr(in0));
        cb_push_back(in0, kb);
    }
}

// The cast region of the GR head: the u row at 0, the gathered slots after it, then the low-rank + normalized rows.
constexpr uint32_t gr_u_offset = 0;
constexpr uint32_t gr_lowrank_tiles = 12;
constexpr uint32_t gr_hidden_tiles = 20;

template <uint32_t role>
FORCE_INLINE void gr_phase() {
    constexpr uint32_t c_in0 = get_named_compile_time_arg_val("gr_in0");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("gr_out");
    constexpr uint32_t out_tiles = get_named_compile_time_arg_val("gr_out_tiles");
    constexpr uint32_t half = get_named_compile_time_arg_val("gr_half");
    constexpr uint32_t face = get_named_compile_time_arg_val("gr_face");
    constexpr uint32_t gr_ln_offset = get_named_compile_time_arg_val("gr_ln_offset");
    const uint32_t cast = get_arg_val<uint32_t>(12);
    const uint32_t staging = get_arg_val<uint32_t>(13);
    const uint32_t piece = get_arg_val<uint32_t>(14);
    const uint32_t xx = get_arg_val<uint32_t>(3), xy = get_arg_val<uint32_t>(4);
    Flag(get_named_compile_time_arg_val("gr_flag")).wait(get_named_compile_time_arg_val("gr_flag_value"));
    if constexpr (role == 1) {
        constexpr uint32_t k = get_named_compile_time_arg_val("gr_k");
        cb_reserve_back(c_in0, k);
        expand_row0(cast + gr_u_offset, k, get_write_ptr(c_in0));
        cb_push_back(c_in0, k);
    } else {
        constexpr uint32_t c_norm = get_named_compile_time_arg_val("gr_norm");
        constexpr uint32_t c_zero = get_named_compile_time_arg_val("gr_zero");
        const uint32_t j = get_arg_val<uint32_t>(15);
        cb_reserve_back(c_zero, 1);
        zero_l1(get_write_ptr(c_zero), tile_bytes);
        cb_push_back(c_zero, 1);
        cb_reserve_back(c_in0, gr_lowrank_tiles);
        expand_row0(cast + gr_ln_offset, gr_lowrank_tiles, get_write_ptr(c_in0));
        cb_push_back(c_in0, gr_lowrank_tiles);
        cb_reserve_back(c_norm, 4);
        for (uint32_t b = 0; b < 4; ++b) {
            expand_row0(
                cast + gr_ln_offset + gr_lowrank_tiles * 64 + (b * gr_hidden_tiles + j) * 64,
                1,
                get_write_ptr(c_norm) + b * tile_bytes);
        }
        cb_push_back(c_norm, 4);
    }
    cb_wait_front(c_out, out_tiles);
    const uint32_t src = get_read_ptr(c_out);
    const uint32_t out_tile_bytes = get_tile_size(c_out);
    for (uint32_t t = 0; t < out_tiles; ++t) {
        const uint64_t dst = get_noc_addr(xx, xy, staging + piece + t * 2 * half);
        noc_async_write(src + t * out_tile_bytes, dst, half);
        noc_async_write(src + t * out_tile_bytes + face, dst + half, half);
    }
    noc_async_write_barrier();
    Flag(get_named_compile_time_arg_val("gr_staged")).post(xx, xy);
    noc_async_atomic_barrier();
    cb_pop_front(c_out, out_tiles);
}

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    if constexpr (get_named_compile_time_arg_val("gr_role") != 0) {
        gr_phase<get_named_compile_time_arg_val("gr_role")>();
        stamps.mark();
    }
    const uint32_t staging = get_write_ptr(staging_cb);
    zero_l1(staging, a_nc * tile_bytes);
    Flag(a_row).wait(1);
    stamps.mark();
    expand<a_in0, a_k, a_kb>(get_arg_val<uint32_t>(0));
    {
        const auto projected = TensorAccessor(projected_args, get_arg_val<uint32_t>(1));
        const uint32_t first = get_arg_val<uint32_t>(2);
        for (uint32_t c = 0; c < a_chunks; ++c) {
            cb_wait_front(a_out, a_nc);
            const uint32_t rd = get_read_ptr(a_out);
            for (uint32_t j = 0; j < a_nc; ++j) {
                row0_into(rd + j * tile_bytes, staging + j * tile_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < a_nc; ++j) {
                const uint32_t tile = first + c * a_nc + j;
                if (tile < a_out_tiles) {
                    noc_async_write(staging + j * tile_bytes, projected.get_noc_addr(tile), tile_bytes);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(a_out, a_nc);
        }
    }
    Flag(proj_sem).post(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    stamps.mark();
    if constexpr (has_b) {
        const uint32_t outbox = get_arg_val<uint32_t>(7);
        const uint32_t rs_x = get_arg_val<uint32_t>(8), rs_y = get_arg_val<uint32_t>(9);
        const uint32_t first = get_arg_val<uint32_t>(6);
        Flag(b_row).wait(1);
        stamps.mark();
        expand<b_in0, b_k, b_kb>(get_arg_val<uint32_t>(5));
        for (uint32_t c = 0; c < b_chunks; ++c) {
            cb_wait_front(b_out, b_nc);
            const uint32_t rd = get_read_ptr(b_out);
            for (uint32_t j = 0; j < b_nc; ++j) {
                const uint32_t dst = outbox + (first + c * b_nc + j) * 64;
                noc_async_write(rd + j * tile_bytes, get_noc_addr(rs_x, rs_y, dst), 32);
                noc_async_write(rd + j * tile_bytes + 512, get_noc_addr(rs_x, rs_y, dst + 32), 32);
            }
            noc_async_write_barrier();
            Flag(outbox_sem).post(rs_x, rs_y, b_nc);
            cb_pop_front(b_out, b_nc);
        }
        stamps.mark();
    }
    noc_async_atomic_barrier();
    stamps.merge(get_write_ptr(stamp_cb) + 64, 3);  // the reader's: start, phase A streamed, phase B streamed
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(10));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(11)));
    }
}
