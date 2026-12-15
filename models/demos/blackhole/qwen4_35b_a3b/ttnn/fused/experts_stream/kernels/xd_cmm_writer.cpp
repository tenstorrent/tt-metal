// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection: act feed + output writer for SHORT in0 tiles (BRISC, NOC1), sibling of
// xd_writer.cpp (32-row tiles).
//  1. per active expert slot j: its `it` act tiles (written by xg_cmm_writer.cpp: tile c of slot j = page j * it + c of
//  the act tensor,
//     bf16 ROW_MAJOR [MAX_ACTIVE * it, ROWS * 32], one page = one short tile = ROWS * 64 B) into cb_act (it tiles),
//  2. at the end the `cols` accumulated output tiles (short tiles, ROWS * 64 B: face 0 | face 1 of a [ROWS, 32] tile)
//  to pages col0 .. col0 + cols - 1
//     of the out tensor (bf16 ROW_MAJOR [H / 32, ROWS * 32]).
// A is clamped to XS_MAX_ACTIVE exactly like the reader (E5).
//
// XD_SHARED (K2a-2): the out tensor is the block partial [1,1,32,H] bf16 TILE (page = one 2048 B tile, tile column col0
// + c):
//  at the start the shared partial's tile (shared tensor, same shape) is copied into the out page (rows >= ROWS stay
//  the shared rows, as the R1 tail does), its rows < ROWS are also gathered as one dense short tile into cb_sh (compute
//  adds them to the routed sum in DEST), and at the end the finished rows < ROWS (cb_out: routed + shared) are written
//  over rows < ROWS of the page: two ROWS * 32 B pieces (face 0 at byte 0, face 1 at byte 512). Extra compile args
//  after the accessors: [cb_sh, cb_stage, accessor of the shared tensor]; extra runtime arg (after the XS_ROUTE_DEV
//  ones): shared_addr.
//
// NBLK > 1 (K2a-2, defines ROWS = 8, NBLK = 2: 16 live rows; XD_SHARED only): per expert the NBLK * it act tiles (block
// m, tile c = page (j * NBLK + m) * it + c of the act tensor) go to cb_act at m * it + c; the NBLK * cols output tiles
// of cb_out (block m, column c at m * cols + c) and the shared gather use the row pieces of block m: byte face_off(m)
// (and + 512) of the standard tile.
//
// runtime args: [act_addr, out_addr, ids_addr, col0]; defines: ROWS, NBLK (default 1), XS_MAX_ACTIVE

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
#ifdef COMPUTE_ONLY
#error "COMPUTE_ONLY is not a pass 2 mode (audit 2 E7): operands would be stale L1"
#endif

#ifndef NBLK
#define NBLK 1
#endif
static_assert(NBLK == 1 || ROWS == 8, "row blocks are 8 rows");
// K-M row group (define RG_BLOCKS = 4: 32 live rows): this core computes ONE block (NBLK = 1) whose index is the LAST
// runtime argument; the act pages / route rows / output tile rows are those of all RG_BLOCKS blocks. Without RG_BLOCKS:
// the K2a program.
#ifdef RG_BLOCKS
static_assert(NBLK == 1 && ROWS == 8, "RG_BLOCKS: one 8-row block per core");
constexpr uint32_t kTot = RG_BLOCKS;
#ifndef XD_SHARED
#error "RG_BLOCKS needs XD_SHARED"
#endif
#else
constexpr uint32_t kTot = NBLK;
#endif
#if NBLK > 1 && !defined(XD_SHARED)
#error "NBLK > 1 needs XD_SHARED (the output is the full [32, H] tile; the short RM output holds ROWS rows)"
#endif
constexpr uint32_t kLive = ROWS * kTot;

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t col0 = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(2);
    constexpr uint32_t it = get_compile_time_arg_val(3);
    constexpr uint32_t cols = get_compile_time_arg_val(4);
    constexpr uint32_t ids_page_bytes = get_compile_time_arg_val(5);
    constexpr auto act_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t tiny_bytes = ROWS * 64;
#ifdef XD_SHARED
    constexpr uint32_t kSharedArg = 4
#ifdef XS_ROUTE_DEV
                                    + 4
#endif
        ;
    const uint32_t shared_addr = get_arg_val<uint32_t>(kSharedArg);
#ifdef RG_BLOCKS
    const uint32_t blk0 = get_arg_val<uint32_t>(kSharedArg + 1);
#else
    const uint32_t blk0 = 0;
#endif
    constexpr uint32_t cb_sh = get_compile_time_arg_val(ids_args.next_compile_time_args_offset());
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ids_args.next_compile_time_args_offset() + 1);
    constexpr auto sh_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset() + 2>();
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t face_bytes = ROWS * 16 * 2;
    // byte offset of rows 8m .. 8m + 7 (column face 0) inside a standard 32 x 32 tile
    auto face_off = [](uint32_t m) { return ((m * ROWS) / 16) * 1024 + ((m * ROWS) % 16) * 32; };
#endif
    static_assert(ROWS == 2 || ROWS == 4 || ROWS == 8, "short in0 height (rows = 1 is refused: 32 B face pieces)");

    const auto s_act = TensorAccessor(act_args, act_addr, tiny_bytes);
#ifdef XD_SHARED
    const auto s_out = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto s_sh = TensorAccessor(sh_args, shared_addr, tile_bytes);
#else
    const auto s_out = TensorAccessor(out_args, out_addr, tiny_bytes);
#endif

    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
#ifdef XS_ROUTE_DEV  // K2a R-A1: extra runtime args [drain_x, drain_y, local_lo, scores_addr] after the 4 above
    xs_route::issue<kLive>(
        ids_l1, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), ids_addr, get_arg_val<uint32_t>(7));
    noc_async_read_barrier();
    xs_route::decode<kLive, XS_E_LOCAL>(ids_l1, get_arg_val<uint32_t>(6));
#else
    const auto s_ids = TensorAccessor(ids_args, ids_addr, ids_page_bytes);
    noc_async_read(s_ids.get_noc_addr(0), ids_l1, ids_page_bytes);
    noc_async_read_barrier();
#endif
    uint32_t num_sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1)[0];
    if (num_sel > XS_MAX_ACTIVE) {
        num_sel = XS_MAX_ACTIVE;
    }

#ifdef XD_SHARED
    {
        // kLive == 32: every row of the output tile is written by some block (routed + shared), so no core copies the
        // whole shared tile (the 4 cores of a group share each output page: a late whole-tile copy would overwrite
        // another block's finished rows)
        constexpr bool kStageTile = kLive < 32;
        if constexpr (kStageTile) {
            cb_reserve_back(cb_stage, cols);
        }
        const uint32_t stage = kStageTile ? get_write_ptr(cb_stage) : 0;
        cb_reserve_back(cb_sh, NBLK * cols);
        const uint32_t sh_l1 = get_write_ptr(cb_sh);
        for (uint32_t c = 0; c < cols; ++c) {
            if constexpr (kStageTile) {
                noc_async_read(s_sh.get_noc_addr(col0 + c), stage + c * tile_bytes, tile_bytes);
            }
            for (uint32_t m = 0; m < NBLK; ++m) {
                const uint32_t dst = sh_l1 + (m * cols + c) * tiny_bytes;
                noc_async_read(s_sh.get_noc_addr(col0 + c, face_off(blk0 + m)), dst, face_bytes);
                noc_async_read(s_sh.get_noc_addr(col0 + c, face_off(blk0 + m) + 512), dst + face_bytes, face_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_sh, NBLK * cols);
        if constexpr (kStageTile) {
            for (uint32_t c = 0; c < cols; ++c) {
                noc_async_write(stage + c * tile_bytes, s_out.get_noc_addr(col0 + c), tile_bytes);
            }
            noc_async_write_barrier();  // the full shared tile is in the page before the routed rows are written over
                                        // it
        }
    }
#endif
    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_reserve_back(cb_act, it * NBLK);
        const uint32_t dst = get_write_ptr(cb_act);
        for (uint32_t m = 0; m < NBLK; ++m) {
            for (uint32_t c = 0; c < it; ++c) {
                noc_async_read(
                    s_act.get_noc_addr((j * kTot + blk0 + m) * it + c), dst + (m * it + c) * tiny_bytes, tiny_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_act, it * NBLK);
    }

    cb_wait_front(cb_out, NBLK * cols);
    const uint32_t src = get_read_ptr(cb_out);
#ifdef XD_SHARED
    for (uint32_t m = 0; m < NBLK; ++m) {
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t s = src + (m * cols + c) * tiny_bytes;
            noc_async_write(s, s_out.get_noc_addr(col0 + c, face_off(blk0 + m)), face_bytes);
            noc_async_write(s + face_bytes, s_out.get_noc_addr(col0 + c, face_off(blk0 + m) + 512), face_bytes);
        }
    }
#else
    for (uint32_t c = 0; c < cols; ++c) {
        noc_async_write(src + c * tiny_bytes, s_out.get_noc_addr(col0 + c), tiny_bytes);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(cb_out, NBLK * cols);
}
