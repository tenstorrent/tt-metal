// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-experts TAIL reader (NCRISC), B2-EXPERTS P3 R1.  One core = one output tile column c of
//     out[t, c] = TRIM * sum_k  owned(idx[t,k]) * score[t,k] * stack[k][t, c]   (+ shared[t, c])        (k =
//     0..top_k-1)
// and it replaces fill + deepseek_moe_fast_reduce_nc_fused (+ the combine add).  The compute and writer kernels are the
// STOCK fast-reduce ones (deepseek_moe_fast_reduce_nc_fused_compute.cpp / deepseek_moe_fast_reduce_nc_writer.cpp,
// hardware MAC with a column-broadcast score tile), this reader only feeds them:
//   cb_act    (c_0)  (top_k + has_shared) act tiles in ONE chunk: tile k = stack page k * stack_wt + c (tilized combine
//   buffer,
//                    HEIGHT_SHARDED L1, one slot per shard), tile top_k = the shared partial's page c.
//   cb_scores (c_1)  (top_k + has_shared) score tiles resident for the whole kernel: tile k holds in column 0 the
//   weight of token
//                    row j on slot k: score[j,k] * TRIM when idx[j,k] is one of this chip's experts, else 0 (so the
//                    STALE rows of slots this chip does not own are multiplied by an exact 0: no zero-fill of the
//                    combine buffer is needed); tile top_k (shared) = 1.0.
//   cb_rm     (c_2)  scratch only (never pushed / popped): the idx and score rows of the drain-core L1 shards.
// No semaphore, no multicast, no cross-core flag: every core reads only data that finished before this op was launched.
//
// compile args: [cb_act, cb_scores, cb_rm, num_tokens, top_k, stack_wt, local_lo, local_n, trim_k, has_shared,
// row_bytes,
//                TensorAccessorArgs(stack), (idx), (scores), (shared), live_rows, cb_zero]
//   trim_k = round((TRIM - 1) * 2^20); TRIM is applied to the bf16 BITS of each kept score (+ ULPs), 0 = off.
//   live_rows = 0: `stack` is the TILIZED combine buffer (above).  live_rows = B in 1..8 (QWEN4_R1_FOLD, F-MOE b-fold):
//   `stack` is the ROW_MAJOR combine buffer [top_k * num_tokens, H] itself (HEIGHT_SHARDED L1, page = one 4096 B row)
//   and the tilize op is gone: act tile k is BUILT here from the B live rows (row k * num_tokens + t, columns c*32 ..
//   c*32+31 = 64 B, two 32 B face rows: face 0 row t and face 1 row t), every other byte of the tile (rows >= B of
//   faces 0/1, faces 2/3) is zeroed by NoC loopback writes from the 512 B zero page cb_zero (c_3): dead rows stay
//   FINITE (0 x stale would be NaN if they were not). Rows >= B of the output tile = the shared partial's rows only.
//   Same CB flow, no new cross-core sync.
// runtime args: [stack_addr, idx_addr, scores_addr, shared_addr, c]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t stack_addr = get_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_arg_val<uint32_t>(1);
    const uint32_t scores_addr = get_arg_val<uint32_t>(2);
    const uint32_t shared_addr = get_arg_val<uint32_t>(3);
    const uint32_t c = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scores = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(2);
    constexpr uint32_t num_tokens = get_compile_time_arg_val(3);  // 32 = one tile row
    constexpr uint32_t top_k = get_compile_time_arg_val(4);
    constexpr uint32_t stack_wt = get_compile_time_arg_val(5);
    constexpr uint32_t local_lo = get_compile_time_arg_val(6);
    constexpr uint32_t local_n = get_compile_time_arg_val(7);
    constexpr uint32_t trim_k = get_compile_time_arg_val(8);
    constexpr uint32_t has_shared = get_compile_time_arg_val(9);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(10);  // one idx / score row = top_k u16, L1-aligned page
    constexpr auto stack_args = TensorAccessorArgs<11>();
    constexpr auto idx_args = TensorAccessorArgs<stack_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto shared_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr uint32_t live_rows = get_compile_time_arg_val(shared_args.next_compile_time_args_offset());
    constexpr uint32_t cb_zero = get_compile_time_arg_val(shared_args.next_compile_time_args_offset() + 1);
    static_assert(live_rows <= 8, "the fold covers B <= 8 live rows (faces 0/1 only)");

    constexpr uint32_t tile_bytes = 32 * 32 * 2;
    constexpr uint32_t k_total = top_k + has_shared;
    constexpr uint32_t row_u16 = row_bytes / 2;

    constexpr uint32_t stack_page_bytes = live_rows ? stack_wt * 64 : tile_bytes;  // an RM row, or one tile
    const auto s_stack = TensorAccessor(stack_args, stack_addr, stack_page_bytes);
    const auto s_idx = TensorAccessor(idx_args, idx_addr, row_bytes);
    const auto s_scores = TensorAccessor(scores_args, scores_addr, row_bytes);

    // 1. routing rows first (ONE core's L1, the drain core, read by all 64 cores: one 512 B read each, the rows of a
    // shard are
    //    contiguous; 2 x 32 row reads per core = 4096 requests into one NoC port took ~40 us), then the act tiles stay
    //    in flight while the score tiles are built
    cb_reserve_back(cb_rm, 2 * num_tokens);
    const uint32_t idx_l1 = get_write_ptr(cb_rm);
    const uint32_t scr_l1 = idx_l1 + num_tokens * row_bytes;
    noc_async_read(s_idx.get_noc_addr(0), idx_l1, num_tokens * row_bytes);
    noc_async_read(s_scores.get_noc_addr(0), scr_l1, num_tokens * row_bytes);
    noc_async_read_barrier();

    cb_reserve_back(cb_act, k_total);
    const uint32_t act_l1 = get_write_ptr(cb_act);
    if constexpr (live_rows) {
        // zero page (512 B), then, per tile, the bytes no live row writes: [B*32, 512) (face 0 tail) and [512 + B*32,
        // 2048) (face 1 tail + faces 2/3), as NoC writes to this core's own L1 in <= 512 B chunks
        cb_reserve_back(cb_zero, 1);
        volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t w = 0; w < 128; ++w) {
            zero[w] = 0;
        }
        asm volatile("" ::: "memory");  // the zero page's stores are issued before a NoC command reads it
        const uint32_t zero_l1 = get_write_ptr(cb_zero);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t tile_l1 = act_l1 + k * tile_bytes;
            noc_async_write(  // face 0 rows B..15: 512 - 32 B <= 480 B, one chunk
                zero_l1,
                get_noc_addr(my_x[noc_index], my_y[noc_index], tile_l1 + live_rows * 32),
                512 - live_rows * 32);
            for (uint32_t from = 512 + live_rows * 32; from < tile_bytes; from += 512) {
                const uint32_t len = tile_bytes - from < 512 ? tile_bytes - from : 512;
                noc_async_write(zero_l1, get_noc_addr(my_x[noc_index], my_y[noc_index], tile_l1 + from), len);
            }
            for (uint32_t t = 0; t < live_rows; ++t) {
                const uint64_t row = s_stack.get_noc_addr(k * num_tokens + t, c * 64);
                noc_async_read(row, tile_l1 + t * 32, 32);             // face 0 row t, columns 0..15
                noc_async_read(row + 32, tile_l1 + 512 + t * 32, 32);  // face 1 row t, columns 16..31
            }
        }
    } else {
        for (uint32_t k = 0; k < top_k; ++k) {
            noc_async_read(s_stack.get_noc_addr(k * stack_wt + c), act_l1 + k * tile_bytes, tile_bytes);
        }
    }
    if constexpr (has_shared) {
        const auto s_shared = TensorAccessor(shared_args, shared_addr, tile_bytes);
        noc_async_read(s_shared.get_noc_addr(c), act_l1 + top_k * tile_bytes, tile_bytes);
    }

    // 2. score tiles: column 0 of face 0 (rows 0..15) / face 2 (rows 16..31) of tile k holds the 32 per-row weights
    cb_reserve_back(cb_scores, k_total);
    volatile tt_l1_ptr uint16_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_scores));
    volatile tt_l1_ptr uint32_t* idx32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
    volatile tt_l1_ptr uint32_t* scr32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    constexpr uint32_t tile_u16 = tile_bytes / 2;
    static_assert(top_k == 8 && row_bytes == 16, "one routing row = 8 u16 = 4 words");
    for (uint32_t t = 0; t < num_tokens; ++t) {
        const uint32_t col0 = (t < 16) ? t * 16 : 512 + (t - 16) * 16;
        uint32_t iw[4], sw[4];
        for (uint32_t w = 0; w < 4; ++w) {
            iw[w] = idx32[t * 4 + w];
            sw[w] = scr32[t * 4 + w];
        }
#pragma GCC unroll 8
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t sh = (k & 1) ? 16 : 0;
            const uint32_t id = (iw[k >> 1] >> sh) & 0xFFFF;
            uint32_t b = (sw[k >> 1] >> sh) & 0xFFFF;
            const bool owned = (id - local_lo) < local_n;  // unsigned: below local_lo wraps to a huge value
            if constexpr (trim_k != 0) {
                // bf16 bits of a positive normal score * TRIM: add round((128 + mantissa) * (TRIM - 1)) ULPs (zero
                // stays zero)
                b += (b != 0) ? (((128 + (b & 127)) * trim_k + (1u << 19)) >> 20) : 0;
            }
            tiles[k * tile_u16 + col0] = owned ? (uint16_t)b : (uint16_t)0;
        }
        if constexpr (has_shared) {
            tiles[top_k * tile_u16 + col0] = 0x3F80;  // bf16 1.0
        }
    }
    noc_async_read_barrier();  // the act tiles
    if constexpr (live_rows) {
        noc_async_write_barrier();  // the zeroed parts (cb_zero is scratch like cb_rm: reserved, never pushed)
    }
    cb_push_back(cb_scores, k_total);
    cb_push_back(cb_act, k_total);
}
