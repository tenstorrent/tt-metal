// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_ring: D5 / D6 ring write of the Dflash2 draft (K-E phase 2) as ONE data-movement program. The 8 rows of every
// lane (row j of lane u = absolute position p_u + j) go into the lane's sliding-window ring at slot (p_u + j) mod RS,
// for K and V at once; the positions come from a DEVICE table (``pos`` [B] uint32), so the program has no host-staged
// hit / keep tables (the stock write was 6 programs and ~2.7 MB of host tables per layer) and a trace can replay it
// (the table is a persistent tensor the host or the verdict rewrites between replays).
//
// Tensors (DRAM interleaved, TILE bf16 unless noted):
//   rows_k, rows_v : [L, 1, 32, W]              the 32 rows of layer l (tile row 0); the 4 tiles of K / V are tile
//   columns RK_OFF / RV_OFF .. + 3 of tile row 0 of layer l (page = l * W / 32 + OFF + c), so a V that sits inside a
//   wider tensor (a qkv or a kv matmul output) is read in place; row of (lane u, j) = ROW_LAYOUT 0: u * 8 + j (block,
//   lane-major), 1: j * B + u (verify layout, D5) ring_k, ring_v : L tensors [B, 1, RS, 128]  one per layer (same
//   buffer config; addresses are runtime args); lane u's slot s = row s % 32 of tile row s / 32; page = (u * RS / 32 +
//   s / 32) * 4 + c  (RS % 32 == 0) pos            : [1, 1, 1, 16] uint32 RM    word u = p_u (the anchor / first row
//   position of lane u)
// One unit = (layer, K or V, lane, tile column c of the 4): a unit read-modify-writes the (at most two) ring tiles its
// lane's 8 consecutive slots fall in, copying the rows' 32-element column block (two 16-element face rows per row) out
// of the rows tile. Units never share a tile, so no cross-core step. A unit costs 2-3 tile reads + 1-2 tile writes.
// D-796: rows [L, 1, 32 * NT, W] (NT 1 or 2; page = (l * NT + tile row) * W / 32 + OFF + c), the trailing compile-time
// arg after R is NT (default 1 = the shipped 32-row layout). Compile-time args: 0 B, 1 RS, 2 ROW_LAYOUT, 3 HT (=
// head_dim / 32), 4 L, 5 RK_STRIDE, 6 RK_OFF, 7 RV_STRIDE, 8 RV_OFF (tiles), 9 LANE0, then TensorAccessorArgs of
// rows_k, rows_v, pos, ring_k, ring_v, then R (rows per lane, D-759). Runtime args: 0 rows_k, 1 rows_v, 2 pos, 3 unit,
// 4 .. 4 + L - 1 the K ring addresses, then the L V ring addresses. Unit u: layer = u / (2 * B * HT), which = (u / (B *
// HT)) % 2 (0 = K), lane = (u / HT) % B, c = u % HT. -DDR_MUTANT=1: write at slot p_u mod RS for every row (no per-row
// advance): the test's negative control.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef DR_MUTANT
#define DR_MUTANT 0
#endif

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t RS = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_LAYOUT = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t L = get_compile_time_arg_val(4);
    constexpr uint32_t RK_STRIDE = get_compile_time_arg_val(5), RK_OFF = get_compile_time_arg_val(6);
    constexpr uint32_t RV_STRIDE = get_compile_time_arg_val(7), RV_OFF = get_compile_time_arg_val(8);
    constexpr uint32_t LANE0 = get_compile_time_arg_val(9);
    constexpr auto rk_args = TensorAccessorArgs<10>();
    constexpr auto rv_args = TensorAccessorArgs<rk_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<rv_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto gv_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr uint32_t LANE_R = get_compile_time_arg_val(
        gv_args.next_compile_time_args_offset());  // block rows per lane R (8 = B 4, 4 = B 8, 2 = B 16: D-759)
    // D-796: tile rows of the rows tensor per layer (1 = 32 rows, today; 2 = 64 rows, B 8 x 8)
    constexpr uint32_t NT = get_compile_time_arg_val(gv_args.next_compile_time_args_offset() + 1);
    static_assert(RS % 32 == 0 && RS >= 64, "the ring is whole tiles");
    static_assert(
        ROW_LAYOUT == 2 || (LANE_R >= 1 && LANE_R <= 8 && B * LANE_R <= 32 * NT),
        "B lanes of R <= 8 rows within the NT 32-row tiles");
    static_assert(NT >= 1 && NT <= 2 && (ROW_LAYOUT != 2 || NT == 1), "1 or 2 tile rows of rows (prefill layout: 1)");
    constexpr uint32_t rows = ROW_LAYOUT == 2 ? 32 : LANE_R, tile_bytes = 2048, pos_bytes = 64, l1_align = 64;
    constexpr uint32_t BU = ROW_LAYOUT == 2 ? 1 : B;  // lanes a unit range runs over

    const auto rows_k = TensorAccessor(rk_args, get_arg_val<uint32_t>(0));
    const auto rows_v = TensorAccessor(rv_args, get_arg_val<uint32_t>(1));
    const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(2));
    const uint32_t unit0 = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    const Noc noc;
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);
    for (uint32_t unit = unit0; unit < unit0 + count; ++unit) {
        const uint32_t layer = unit / (2 * BU * HT), which = (unit / (BU * HT)) % 2, c = unit % HT;
        const uint32_t lane = ROW_LAYOUT == 2 ? LANE0 : (unit / HT) % BU;
        const auto ring_k = TensorAccessor(gk_args, get_arg_val<uint32_t>(5 + layer));
        const auto ring_v = TensorAccessor(gv_args, get_arg_val<uint32_t>(5 + L + layer));

        // scratch: [pos 64 B][NT rows tiles][ring tile 0][ring tile 1]
        const uint32_t o_rows = pos_bytes, o_t0 = o_rows + NT * tile_bytes, o_t1 = o_t0 + tile_bytes;

        noc.async_read(
            pos, CoreLocalMem<uint32_t>(base), pos_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const uint32_t p = CoreLocalMem<volatile uint32_t>(base)[lane];
        const uint32_t s0 = p % RS;
        const uint32_t tr0 = s0 / 32,
                       tr1 = ((s0 + rows - 1) % RS) /
                             32;  // the tile rows of the first / last slot (consecutive modulo RS)

        const uint32_t lane_tiles = (RS / 32) * HT;
        const uint32_t page0 = lane * lane_tiles + tr0 * HT + c, page1 = lane * lane_tiles + tr1 * HT + c;
        if (which == 0) {
            for (uint32_t t = 0; t < NT; ++t) {
                noc.async_read(
                    rows_k,
                    CoreLocalMem<uint32_t>(base + o_rows + t * tile_bytes),
                    tile_bytes,
                    {.page_id = (layer * NT + t) * RK_STRIDE + RK_OFF + c, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
            noc.async_read(
                ring_k,
                CoreLocalMem<uint32_t>(base + o_t0),
                tile_bytes,
                {.page_id = page0, .offset_bytes = 0},
                {.offset_bytes = 0});
            if (tr1 != tr0) {
                noc.async_read(
                    ring_k,
                    CoreLocalMem<uint32_t>(base + o_t1),
                    tile_bytes,
                    {.page_id = page1, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
        } else {
            for (uint32_t t = 0; t < NT; ++t) {
                noc.async_read(
                    rows_v,
                    CoreLocalMem<uint32_t>(base + o_rows + t * tile_bytes),
                    tile_bytes,
                    {.page_id = (layer * NT + t) * RV_STRIDE + RV_OFF + c, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
            noc.async_read(
                ring_v,
                CoreLocalMem<uint32_t>(base + o_t0),
                tile_bytes,
                {.page_id = page0, .offset_bytes = 0},
                {.offset_bytes = 0});
            if (tr1 != tr0) {
                noc.async_read(
                    ring_v,
                    CoreLocalMem<uint32_t>(base + o_t1),
                    tile_bytes,
                    {.page_id = page1, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
        }
        noc.async_read_barrier();
        invalidate_l1_cache();

        // bf16 tile element (r, col) is 16-bit word (r >> 4) * 512 + (col >> 4) * 256 + (r & 15) * 16 + (col & 15): one
        // row's 32 columns = two 16-word pieces (face columns 0 / 1)
        // rows tiles are contiguous: row r of 64 sits at (r >> 4) * 512 (tile row r / 32 = 1024 words)
        const CoreLocalMem<volatile uint16_t> src(base + o_rows), t0(base + o_t0), t1(base + o_t1);
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t r = ROW_LAYOUT == 0 ? lane * rows + j : (ROW_LAYOUT == 1 ? j * B + lane : j);
#if DR_MUTANT == 1
        const uint32_t d = s0;
#else
        const uint32_t d = (s0 + j) % RS;
#endif
        const uint32_t dr = d % 32;
        const bool second = (d / 32) != tr0;  // lands in the second tile row of the pair
        const uint32_t so = (r >> 4) * 512 + (r & 15) * 16, dof = (dr >> 4) * 512 + (dr & 15) * 16;
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t i = 0; i < 16; ++i) {
                if (second) {
                    t1[dof + f * 256 + i] = src[so + f * 256 + i];
                } else {
                    t0[dof + f * 256 + i] = src[so + f * 256 + i];
                }
            }
        }
        }
    auto& ring = which == 0 ? ring_k : ring_v;
    noc.async_write(
        CoreLocalMem<uint32_t>(base + o_t0),
        ring,
        tile_bytes,
        {.offset_bytes = 0},
        {.page_id = page0, .offset_bytes = 0});
    if (tr1 != tr0) {
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_t1),
            ring,
            tile_bytes,
            {.offset_bytes = 0},
            {.page_id = page1, .offset_bytes = 0});
    }
    noc.async_write_barrier();
    }
}
