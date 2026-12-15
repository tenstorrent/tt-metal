// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert gate|up feed + act writer for SHORT in0 tiles (BRISC, NOC1): the dataflow of xg_cmm_compute.cpp
// (custom_mm, M = ROWS <= 8). Audit 1 E3/E5/E7 form; sibling of xg_writer.cpp (32-row tiles), same ids / score / act
// conventions.
//  1. x (bf16 TILE [32, K] in DRAM, standard 32 x 32 tiles, only rows < ROWS live): per k-tile TWO pieces of ROWS * 32
//  B (face 0 rows 0..ROWS-1 at
//     tile byte 0, face 1 rows 0..ROWS-1 at tile byte 512) land back to back in cb_x = one dense [ROWS, 32] tile (face
//     0 | face 1, ROWS * 64 B),
//  2. the bfp4 32 x 32 identity tile (cb_id), read once: custom_mm(scale tile, identity) lands the per-row routing
//  weights in DEST,
//  3. ids page [A, e_0 ..] and the score row of every active expert (bf16 RM [E_local, 32], entry t = weight of row t):
//  per expert one scale tile
//     [ROWS, 32] whose row r holds w[r] in all 32 columns (cb_sc, up to score_depth experts ahead of compute),
//  4. every act tile (ROWS * 64 B: face 0 | face 1 of the [ROWS, 32] tile, expert slot j, intermediate tile col0 + p)
//  goes to page j * it + col0 + p of
//     the act tensor (bf16 ROW_MAJOR [MAX_ACTIVE * it, ROWS * 32]; one page = one tile = ROWS * 64 B).
// A is clamped to XS_MAX_ACTIVE exactly like the readers (E5): a bad count cannot overrun cb_scr.
//
// NBLK > 1 (K2a-2, 16 live rows = 2 blocks of ROWS = 8): block m = rows 8m .. 8m + 7. x: cb_x holds NBLK * kx short
// tiles, tile (m, k) at index m * kx + k (its two face pieces sit at byte face_off(m) / face_off(m) + 512 of the
// standard 32 x 32 tile); NBLK scale tiles per expert (cb_sc); act tile (j, m, col) goes to page (j * NBLK + m) * it +
// col of the act tensor [MAX_ACTIVE * NBLK * it, ROWS * 32].
//
// runtime args: [x_addr, act_addr, ids_addr, scores_addr, ident_addr, col0]
// defines: ROWS (2, 4, 8), NBLK (default 1), XS_MAX_ACTIVE.  compile args: see xg_cmm.py (GateUpStreamCmm).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#ifdef XS_ROUTE_DEV
#include "xs_route.h"
#endif

#ifndef ROWS
#error "ROWS (the in0 tile height) must be defined"
#endif
#ifndef XS_MAX_ACTIVE
#error "XS_MAX_ACTIVE must be defined"
#endif
#ifndef XS_E_LOCAL
#error "XS_E_LOCAL must be defined (the expert-id clamp)"
#endif
#ifdef COMPUTE_ONLY
#error "COMPUTE_ONLY is not a pass 2 mode (audit 2 E7): operands would be stale L1"
#endif

#ifndef NBLK
#define NBLK 1
#endif
static_assert(NBLK == 1 || ROWS == 8, "row blocks are 8 rows");
// K-M row group (define RG_BLOCKS = 4: 32 live rows): this core computes ONE block (NBLK = 1) whose index is the LAST
// runtime argument; the layouts (route rows, score rows, act pages) are those of all RG_BLOCKS blocks. Without
// RG_BLOCKS kTot = NBLK and blk0 = 0: the K2a program, unchanged.
#ifdef RG_BLOCKS
static_assert(NBLK == 1 && ROWS == 8, "RG_BLOCKS: one 8-row block per core");
constexpr uint32_t kTot = RG_BLOCKS;
#else
constexpr uint32_t kTot = NBLK;
#endif
constexpr uint32_t kLive = ROWS * kTot;  // live rows

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t scores_addr = get_arg_val<uint32_t>(3);
    const uint32_t ident_addr = get_arg_val<uint32_t>(4);
    const uint32_t col0 = get_arg_val<uint32_t>(5);
#ifdef RG_BLOCKS
    const uint32_t blk0 = get_arg_val<uint32_t>(
        6
#ifdef XS_ROUTE_DEV
        + 3
#endif
    );
#else
    const uint32_t blk0 = 0;
#endif

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_act = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
    constexpr uint32_t cb_id = get_compile_time_arg_val(5);
    constexpr uint32_t kx = get_compile_time_arg_val(6);
    constexpr uint32_t pairs = get_compile_time_arg_val(7);
    constexpr uint32_t it = get_compile_time_arg_val(8);  // intermediate tiles (act tiles per expert slot)
    constexpr uint32_t score_depth = get_compile_time_arg_val(9);
    constexpr uint32_t ids_page_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t score_row_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t ident_bytes = get_compile_time_arg_val(12);
    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr auto act_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto ident_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();

    constexpr uint32_t x_tile_bytes = 32 * 32 * 2;
    constexpr uint32_t face_bytes = ROWS * 16 * 2;   // one face of the short tile (ROWS rows x 16 columns)
    constexpr uint32_t tiny_bytes = 2 * face_bytes;  // the dense [ROWS, 32] tile
    constexpr uint32_t x_face1_offset =
        16 * 16 * 2;  // face 1 of a standard 32 x 32 tile starts after the 16 x 16 face 0
    static_assert(
        ROWS == 2 || ROWS == 4 || ROWS == 8,
        "short in0 height: ROWS = 1 would make the x face pieces 32 B, not 64 B aligned (sim UndefinedBehavior)");
    static_assert(score_row_bytes >= kLive * 2, "a score row holds one weight per live row");
    // byte offset of rows 8m .. 8m + 7 (column face 0) inside a standard 32 x 32 tile: face (8m / 16) * 2, 32 B per row
    auto face_off = [](uint32_t m) { return ((m * ROWS) / 16) * 1024 + ((m * ROWS) % 16) * 32; };

    const auto s_x = TensorAccessor(x_args, x_addr, x_tile_bytes);
    const auto s_act = TensorAccessor(act_args, act_addr, tiny_bytes);
#ifndef XS_ROUTE_DEV
    const auto s_ids = TensorAccessor(ids_args, ids_addr, ids_page_bytes);
#endif
#ifndef XS_ROUTE_DEV
    const auto s_scores = TensorAccessor(scores_args, scores_addr, score_row_bytes);
#endif
    const auto s_ident = TensorAccessor(ident_args, ident_addr, ident_bytes);

    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
#ifdef XS_ROUTE_DEV  // K2a R-A1: ids + scale rows decoded on device from moe_front's idx / scores shards (xs_route.h);
                     // ids_addr / scores_addr are the L1 shard addresses, extra runtime args [drain_x, drain_y,
                     // local_lo]
    xs_route::issue<kLive>(ids_l1, get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), ids_addr, scores_addr);
#else
    noc_async_read(s_ids.get_noc_addr(0), ids_l1, ids_page_bytes);
#endif

    cb_reserve_back(cb_id, 1);
    noc_async_read(s_ident.get_noc_addr(0), get_write_ptr(cb_id), ident_bytes);

    cb_reserve_back(cb_x, NBLK * kx);
    const uint32_t x_l1 = get_write_ptr(cb_x);
    for (uint32_t m = 0; m < NBLK; ++m) {
        for (uint32_t k = 0; k < kx; ++k) {
            const uint32_t dst = x_l1 + (m * kx + k) * tiny_bytes;
            noc_async_read(s_x.get_noc_addr(k, face_off(blk0 + m)), dst, face_bytes);
            noc_async_read(s_x.get_noc_addr(k, face_off(blk0 + m) + x_face1_offset), dst + face_bytes, face_bytes);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, NBLK * kx);
    cb_push_back(cb_id, 1);

#ifdef XS_ROUTE_DEV
    xs_route::decode<kLive, XS_E_LOCAL>(ids_l1, get_arg_val<uint32_t>(8));
#endif
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1);
    uint32_t num_sel = ids[0];
    if (num_sel > XS_MAX_ACTIVE) {
        num_sel = XS_MAX_ACTIVE;
    }

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
#ifdef XS_ROUTE_DEV
    xs_route::fill_scores<kLive, XS_E_LOCAL>(ids_l1, get_arg_val<uint32_t>(8), scr, score_row_bytes, num_sel);
#else
    for (uint32_t j = 0; j < num_sel; ++j) {
        const uint32_t eid = ids[1 + j] < XS_E_LOCAL ? ids[1 + j] : 0;  // audit 2 E4 (the readers clamp the same way)
        noc_async_read(s_scores.get_noc_addr(eid), scr + j * score_row_bytes, score_row_bytes);
    }
    noc_async_read_barrier();
#endif
    for (uint32_t j = 0; j < num_sel;
         ++j) {  // an out-of-range id contributes nothing: its scale is zero, so its act tiles are zero
        if (ids[1 + j] >= XS_E_LOCAL) {
            volatile tt_l1_ptr uint16_t* row =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + j * score_row_bytes);
            for (uint32_t r = 0; r < kLive; ++r) {
                row[r] = 0;
            }
        }
    }

    // scale tiles of expert j (one per row block m): row r = w[8m + r] in all 32 columns (face 0 = columns 0..15, face
    // 1 = columns 16..31)
    auto push_score = [&](uint32_t j) {
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + j * score_row_bytes);
        for (uint32_t m = 0; m < NBLK; ++m) {
            cb_reserve_back(cb_sc, 1);
            volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t w = row[(blk0 + m) * ROWS + r];
                const uint32_t pair = w | (w << 16);
                for (uint32_t c = 0; c < 8; ++c) {  // 16 bf16 = 8 words per face row
                    tile[r * 8 + c] = pair;
                    tile[ROWS * 8 + r * 8 + c] = pair;
                }
            }
            cb_push_back(cb_sc, 1);
        }
    };

    for (uint32_t j = 0; j < num_sel && j < score_depth; ++j) {
        push_score(j);
    }
    for (uint32_t j = 0; j < num_sel; ++j) {
        for (uint32_t p = 0; p < pairs; ++p) {
            for (uint32_t m = 0; m < NBLK; ++m) {  // the compute emits (pair, block) in this order
                cb_wait_front(cb_act, 1);
                noc_async_write(
                    get_read_ptr(cb_act), s_act.get_noc_addr((j * kTot + blk0 + m) * it + col0 + p), tiny_bytes);
                noc_async_writes_flushed();
                cb_pop_front(cb_act, 1);
            }
        }
        if (j + score_depth < num_sel) {
            push_score(j + score_depth);
        }
    }
    noc_async_write_barrier();
}
