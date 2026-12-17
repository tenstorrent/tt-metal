// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// dyn_conv, reader: per output tile column c (32 channels) of the Dflash2 grouped dynamic 2-tap conv
//     out[r, n] = (E0[r, n] + base0[n]) * x[r, n] + (E1[r, n] + base1[n]) * xs[r, n]        xs[r] = x[r - 1] inside
//     each 8-row lane block, 0 at its first row E_k[r, n] = D[r, blk_k * G + (c * 32 + n) / GS],  blk_k = 2 m + k   (m
//     = 0 pre conv, 1 post conv; D = x @ kernel_projection, columns (pre / post, tap, group))
// the reader builds, entirely with 32-bit L1 moves (the expansion group -> channel and the one-row shift are
// ADDRESSING, no matmul), the five operand tiles the compute kernel combines in fp32: X (bf16, DMA), XS (bf16), E0 / E1
// (fp32 [32, 32] tiles, constant per 16 channels = one group when GS = 16), B0 / B1 (bf16 tiles with the base row in
// row 0: the compute kernel row-broadcasts them). GS must be a multiple of 16 (a 16-channel half tile never straddles a
// group); groups G = hidden / GS a multiple of 32 (a D tile column holds whole groups). Tensors (DRAM interleaved): x
// bf16 TILE [1,1,32,H] (page c); D fp32 TILE [1,1,32,4G] (page = D tile column); base bf16 RM [4, H] (row blk = (m, k),
// 4 KB pages). Named compile-time args: gs, groups, cb_x, cb_xs, cb_e0, cb_e1, cb_b0, cb_b1, cb_scr. TensorAccessorArgs
// chained from 0: x, d, base. Runtime args: 0 x addr, 1 D addr, 2 base addr, 3 first unit (tile column), 4 units, 5 m.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
// element (r, col) of a 32 x 32 tile (any 16/32-bit format) is element (r >> 4) * 512 + (col >> 4) * 256 + (r & 15) *
// 16 + (col & 15) of its face-major storage
FORCE_INLINE uint32_t face_row(uint32_t r) { return (r >> 4) * 512 + (r & 15) * 16; }
}  // namespace

void kernel_main() {
    constexpr uint32_t GS = get_named_compile_time_arg_val("gs");
    constexpr uint32_t G = get_named_compile_time_arg_val("groups");
    constexpr uint32_t LANE_R = get_named_compile_time_arg_val(
        "lane_rows");  // block rows per lane R (8 = B 4, 4 = B 8, 2 = B 16: D-759), a power of two
    static_assert(LANE_R >= 1 && LANE_R <= 32 && (LANE_R & (LANE_R - 1)) == 0, "lane rows: a power of two");
    // D-796: a unit is a tile (tile row t, channel tile column c) of x [1, 1, 32 * NT, H]; unit = t * TILES + c (NT =
    // 1: unit = c, the shipped kernel)
    constexpr uint32_t TILES = get_named_compile_time_arg_val("tiles");
    constexpr uint32_t DW = 4 * G / 32;  // tile columns of D
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_xs = get_named_compile_time_arg_val("cb_xs");
    constexpr uint32_t cb_e0 = get_named_compile_time_arg_val("cb_e0");
    constexpr uint32_t cb_e1 = get_named_compile_time_arg_val("cb_e1");
    constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
    constexpr uint32_t cb_b1 = get_named_compile_time_arg_val("cb_b1");
    constexpr uint32_t cb_scr = get_named_compile_time_arg_val("cb_scr");
    static_assert(GS % 16 == 0 && G % 32 == 0, "dyn_conv: GS multiple of 16, groups a multiple of 32");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr uint32_t x_tile = 2048, d_tile = 4096, base_bytes = 64, l1_align = 64;

    const auto xt = TensorAccessor(x_args, get_arg_val<uint32_t>(0));
    const auto dt = TensorAccessor(d_args, get_arg_val<uint32_t>(1));
    const auto bt = TensorAccessor(b_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3), units = get_arg_val<uint32_t>(4), m = get_arg_val<uint32_t>(5);
    const Noc noc;
    CircularBuffer X(cb_x), XS(cb_xs), E0(cb_e0), E1(cb_e1), B0(cb_b0), B1(cb_b1), SCR(cb_scr);
    SCR.reserve_back(1);
    const uint32_t scr = (SCR.get_write_ptr() + l1_align - 1) &
                         ~(l1_align - 1);  // [D tile k = 0][D tile k = 1][base row k = 0][base row k = 1]
    const uint32_t s_d0 = scr, s_d1 = scr + d_tile, s_b0 = scr + 2 * d_tile, s_b1 = s_b0 + base_bytes;

    for (uint32_t unit = first; unit < first + units; ++unit) {
        const uint32_t c = unit % TILES, trow = unit / TILES;
        X.reserve_back(1);
        XS.reserve_back(1);
        E0.reserve_back(1);
        E1.reserve_back(1);
        B0.reserve_back(1);
        B1.reserve_back(1);
        // the D tile column that holds the groups of this channel tile, for each tap (blk = 2 m + k; its G groups start
        // at column blk * G)
        const uint32_t g0 = (c * 32) / GS;  // first group of the tile
        const uint32_t tc0 = trow * DW + ((2 * m) * G + g0) / 32, tc1 = trow * DW + ((2 * m + 1) * G + g0) / 32;
        noc.async_read(
            xt,
            CoreLocalMem<uint32_t>(X.get_write_ptr()),
            x_tile,
            {.page_id = unit, .offset_bytes = 0},
            {.offset_bytes = 0});
        noc.async_read(
            dt, CoreLocalMem<uint32_t>(s_d0), d_tile, {.page_id = tc0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(
            dt, CoreLocalMem<uint32_t>(s_d1), d_tile, {.page_id = tc1, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(
            bt,
            CoreLocalMem<uint32_t>(s_b0),
            base_bytes,
            {.page_id = 2 * m, .offset_bytes = c * base_bytes},
            {.offset_bytes = 0});
        noc.async_read(
            bt,
            CoreLocalMem<uint32_t>(s_b1),
            base_bytes,
            {.page_id = 2 * m + 1, .offset_bytes = c * base_bytes},
            {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();

        // E_k: half tile h (channels 16 h .. 16 h + 15) takes group (c * 32 + 16 h) / GS of the tap's block; its column
        // inside the D tile is (blk * G + group) % 32 = group % 32
        const CoreLocalMem<volatile uint32_t> d0w(s_d0), d1w(s_d1), e0w(E0.get_write_ptr()), e1w(E1.get_write_ptr());
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t w = ((c * 32 + 16 * h) / GS) % 32;
            const uint32_t src_col = (w >> 4) * 256 + (w & 15);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t srow = face_row(r) + src_col, drow = face_row(r) + h * 256;
                const uint32_t v0 = d0w[srow], v1 = d1w[srow];
                for (uint32_t i = 0; i < 16; ++i) {
                    e0w[drow + i] = v0;
                    e1w[drow + i] = v1;
                }
            }
        }
        // B_k: row 0 = the 32 base values of the tile column, the rest undefined (bf16: word = 2 elements; face 1 row 0
        // starts at word 128)
        const CoreLocalMem<volatile uint32_t> b0w(B0.get_write_ptr()), b1w(B1.get_write_ptr()), sb0(s_b0), sb1(s_b1);
        // (the other 31 rows are never read: the compute kernel row-broadcasts row 0 only; G-E2 profile: the 1024 zero
        // stores per tile were ~3 us of the 23 us program)
        for (uint32_t i = 0; i < 8; ++i) {
            b0w[i] = sb0[i];
            b0w[128 + i] = sb0[8 + i];
            b1w[i] = sb1[i];
            b1w[128 + i] = sb1[8 + i];
        }
        // XS: row r <- x row r - 1 unless r starts a lane block of R rows (8 / 4 / 2) (then 0); bf16 words: row r of a
        // face half is 8 words
        const CoreLocalMem<volatile uint32_t> xw(X.get_write_ptr()), xsw(XS.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t drow = face_row(r) / 2;
            for (uint32_t h = 0; h < 2; ++h) {
                if ((r & (LANE_R - 1)) == 0) {
                    for (uint32_t i = 0; i < 8; ++i) {
                        xsw[drow + h * 128 + i] = 0;
                    }
                } else {
                    const uint32_t srow = face_row(r - 1) / 2;
                    for (uint32_t i = 0; i < 8; ++i) {
                        xsw[drow + h * 128 + i] = xw[srow + h * 128 + i];
                    }
                }
            }
        }
        X.push_back(1);
        XS.push_back(1);
        E0.push_back(1);
        E1.push_back(1);
        B0.push_back(1);
        B1.push_back(1);
    }
}
