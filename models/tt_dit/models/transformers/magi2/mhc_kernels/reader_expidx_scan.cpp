// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routing index (expert_kernel.routing_index), pass 1: scan. Core (head h, chunk c) reads its token tiles of
// the routing weights wl [1, HL, N, 32] fp32 TILE (one tile = 32 tokens x the 32 local experts; routed = weight > 0,
// as ttnn.gtz) and writes, in token order:
//   cnt  [HL * P, 32]: page h * P + c = routed tokens per expert in the chunk;
//   ltab [HL * T, 32]: page of token tile = routed tokens per expert in the chunk before that tile;
//   list [HL * P * 32, LMAX]: page (h * P + c) * 32 + e = expert e's routed token rows h * N + t in the chunk.
// Chunk c of a head: tiles c * B + min(c, R) ... (B = T / P, R = T % P, the first R chunks one tile more).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t wl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_tile = get_compile_time_arg_val(0);  // 2 tiles
    constexpr uint32_t cb_list = get_compile_time_arg_val(1);  // 32 * LMAX words
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);  // cnt row + ltab rows
    constexpr auto wl_args = TensorAccessorArgs<3>();
    constexpr auto cnt_args = TensorAccessorArgs<wl_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();

#ifndef IX_BF16
#define IX_BF16 0
#endif
    // a44 IX_BF16: wl in bfloat16 (the all-to-all's output, no typecast): a face row is 8 words of 2 weights each
    constexpr uint32_t TILE_BYTES = 32 * 32 * (IX_BF16 ? 2 : 4);
    constexpr uint32_t ROW = 32 * 4;  // one cnt / ltab row
    constexpr uint32_t B = IX_T / IX_P, R = IX_T % IX_P;

    const uint32_t me = get_absolute_logical_x() * IX_GRID_Y + get_absolute_logical_y();
    if (me >= IX_HL * IX_P) {
        return;
    }
    const uint32_t h = me / IX_P, c = me % IX_P;
    const uint32_t t0 = c * B + (c < R ? c : R);
    const uint32_t nt = B + (c < R ? 1 : 0);

    const auto wl_acc = TensorAccessor(wl_args, wl_addr, TILE_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto list_acc = TensorAccessor(list_args, list_addr, IX_LMAX * 4);

    Noc noc;
    CircularBuffer cbt(cb_tile), cbl(cb_list), cbm(cb_meta);
    cbt.reserve_back(1);
    cbl.reserve_back(1);
    cbm.reserve_back(1);
    const uint32_t tile_l1 = cbt.get_write_ptr();
    const uint32_t list_l1 = cbl.get_write_ptr();
    const uint32_t meta_l1 = cbm.get_write_ptr();
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);

    uint32_t cnt[32];
    for (uint32_t e = 0; e < 32; ++e) {
        cnt[e] = 0;
    }
    const uint32_t page0 = h * IX_T + t0;
    noc.async_read(wl_acc, CoreLocalMem<uint32_t>(tile_l1), TILE_BYTES, {.page_id = page0}, {});
    for (uint32_t k = 0; k < nt; ++k) {
        noc.async_read_barrier();
        invalidate_l1_cache();
        if (k + 1 < nt) {
            noc.async_read(
                wl_acc,
                CoreLocalMem<uint32_t>(tile_l1 + ((k + 1) & 1) * TILE_BYTES),
                TILE_BYTES,
                {.page_id = page0 + k + 1},
                {});
        }
        volatile tt_l1_ptr uint32_t* lrow = meta + 32 + k * 32;
        for (uint32_t e = 0; e < 32; ++e) {
            lrow[e] = cnt[e];
        }
        volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + (k & 1) * TILE_BYTES);
        const uint32_t tok0 = h * IX_N + (t0 + k) * 32;
#if IX_MASK  // mtab row of the tile: token i's routed experts as bits (meta rows after the ltab rows)
        volatile tt_l1_ptr uint32_t* mrow = meta + 32 + (IX_NTMAX + k) * 32;
#endif
#if IX_BF16
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t mask = 0;
            // row i: faces (i / 16) * 2 + 0 / 1 (256 bf16 = 128 words each), row i % 16 (8 words)
            const uint32_t* row = const_cast<const uint32_t*>(tile) + (i >> 4) * 256 + (i & 15) * 8;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t* rw = row + half * 128;
                uint32_t any = 0;
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    any |= rw[q];
                }
                if (any == 0) {
                    continue;
                }
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint32_t w2 = rw[j];
                    if (w2 == 0) {
                        continue;
                    }
                    for (uint32_t s = 0; s < 2; ++s) {
                        const uint32_t b16 = (w2 >> (16 * s)) & 0xFFFFu;
                        if (b16 - 1u < 0x7F80u) {  // > 0 (positive, nonzero, not NaN)
                            const uint32_t e = half * 16 + 2 * j + s;
                            list[e * IX_LMAX + cnt[e]] = tok0 + i;
                            cnt[e]++;
                            mask |= 1u << e;
                        }
                    }
                }
            }
#if IX_MASK
            mrow[i] = mask;
#else
            (void)mask;
#endif
        }
#else
        for (uint32_t i = 0; i < 32; ++i) {
#if IX_MASK
            uint32_t mask = 0;
#endif
            // row i of the tile: faces (i / 16) * 2 + 0 / 1, row i % 16 (16 x 16 row-major faces)
            volatile tt_l1_ptr uint32_t* row = tile + (i >> 4) * 512 + (i & 15) * 16;
            for (uint32_t half = 0; half < 2; ++half) {
#if IX_FASTSCAN  // most weights are 0: skip a face row whose 16 words are all 0 (the same lists)
                const uint32_t* rw = const_cast<const uint32_t*>(row + half * 256);
                uint32_t any = 0;
#pragma GCC unroll 16
                for (uint32_t q = 0; q < 16; ++q) {
                    any |= rw[q];
                }
                if (any == 0) {
                    continue;
                }
#endif
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t bits = row[half * 256 + j];
                    if (bits - 1u < 0x7F800000u) {  // > 0 (positive, nonzero, not NaN)
                        const uint32_t e = half * 16 + j;
                        list[e * IX_LMAX + cnt[e]] = tok0 + i;
                        cnt[e]++;
#if IX_MASK
                        mask |= 1u << e;
#endif
                    }
                }
            }
#if IX_MASK
            mrow[i] = mask;
#endif
        }
#endif
    }
    for (uint32_t e = 0; e < 32; ++e) {
        meta[e] = cnt[e];
    }
    EX_STORE_FENCE();  // the cnt / ltab / mask rows' and lists' stores land in L1 before the NoC reads them
    noc.async_write(CoreLocalMem<uint32_t>(meta_l1), cnt_acc, ROW, {}, {.page_id = me});
    for (uint32_t k = 0; k < nt; ++k) {
        noc.async_write(CoreLocalMem<uint32_t>(meta_l1 + (1 + k) * ROW), ltab_acc, ROW, {}, {.page_id = page0 + k});
    }
#if IX_MASK
    {
        const uint32_t mtab_addr = get_common_arg_val<uint32_t>(4);
        const auto mtab_acc = TensorAccessor(ltab_args, mtab_addr, ROW);  // same shape / layout as ltab
        for (uint32_t k = 0; k < nt; ++k) {
            noc.async_write(
                CoreLocalMem<uint32_t>(meta_l1 + (1 + IX_NTMAX + k) * ROW), mtab_acc, ROW, {}, {.page_id = page0 + k});
        }
    }
#endif
    for (uint32_t e = 0; e < 32; ++e) {
        if (cnt[e] > 0) {
            const uint32_t bytes = (cnt[e] * 4 + 63) & ~63u;  // <= LMAX * 4 (a multiple of 64)
            noc.async_write(
                CoreLocalMem<uint32_t>(list_l1 + e * IX_LMAX * 4), list_acc, bytes, {}, {.page_id = me * 32 + e});
        }
    }
    noc.async_write_barrier();
}
