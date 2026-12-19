// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_TREE, dflash/verify.py FusedVerify.kv_move) after the 4-row batch-1 verify's merge: when the tree's second
// depth-1 candidate b was accepted (record [move, src, dst, ..] from kernels/argmax_merge.cpp TREE_VERIFY), every
// layer's K and V row of b moves from slot src = p + 3 to dst = p + 1 (b's logical position); a no-op otherwise.
// The tree is only drafted when src and dst share a 32-position chunk, so each (layer, K / V, kv head, head tile) is
// one cache tile: read, the row copied (BFP8_b: its face rows' shared exponents and mantissas; BF16: its face rows),
// written back. One core holds layers c, c + ncores, ..; one page-table entry per page-table kind (full / sliding ring).
//
// runtime args: [record, page table (full), page table (sliding), n layers, (k cache, v cache, sliding) x n]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nkv = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t pt_page = get_compile_time_arg_val(3);
    constexpr auto rec_args = TensorAccessorArgs<4>();
    constexpr auto kv_args = TensorAccessorArgs<rec_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr uint32_t tpb = block / 32;
    constexpr uint32_t head_tiles = 2;  // head_dim 64
    constexpr bool bfp8 = tile_bytes == 1088;
    static_assert(tile_bytes == 1088 || tile_bytes == 2048, "BFP8_b or BF16 cache tiles");

    const uint32_t n = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, 1);
    // (64-byte aligned: a DRAM read into an L1 address 32 mod 64 does not land)
    const uint32_t scr = (get_write_ptr(0) + 63) & ~63u;  // [record 64 | 64 | tiles (page-table rows first)]
    const uint32_t tl = scr + 128;
    noc_async_read(TensorAccessor(rec_args, get_arg_val<uint32_t>(0), 64).get_noc_addr(0), scr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* rec = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
    if (rec[0] == 0 || n == 0) {
        return;
    }
    const uint32_t src = static_cast<uint32_t>(rec[1]), dst = static_cast<uint32_t>(rec[2]);
    if (src / 32 != dst / 32) {
        return;  // (not drafted: the merge never moves across a chunk)
    }
    const uint32_t bi = src / block, tr = (src % block) / 32, rs = src % 32, rd = dst % 32;
    // the block's page-table entries (row 0: one user) of both tables: 64-byte aligned reads
    uint32_t blk[2];
    for (uint32_t k = 0; k < 2; ++k) {
        const auto s_pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(1 + k), pt_page);
        noc_async_read(s_pt.get_noc_addr(0) + ((bi * 4) & ~63u), tl + 64 * k, 64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    blk[0] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tl)[bi & 15];
    blk[1] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tl + 64)[bi & 15];

    for (uint32_t l = 0; l < n; ++l) {
        const uint32_t kc = get_arg_val<uint32_t>(4 + 3 * l), vc = get_arg_val<uint32_t>(5 + 3 * l);
        const uint32_t b = blk[get_arg_val<uint32_t>(6 + 3 * l) ? 1 : 0];
        const auto s_k = TensorAccessor(kv_args, kc, tile_bytes);
        const auto s_v = TensorAccessor(kv_args, vc, tile_bytes);
        // 2 (K / V) x nkv x head_tiles tiles
        uint32_t i = 0;
        for (uint32_t kv = 0; kv < 2; ++kv) {
            for (uint32_t h = 0; h < nkv; ++h) {
                for (uint32_t t = 0; t < head_tiles; ++t) {
                    const uint32_t id = ((b * nkv + h) * tpb + tr) * head_tiles + t;
                    noc_async_read((kv ? s_v : s_k).get_noc_addr(id), tl + i * tile_bytes, tile_bytes);
                    ++i;
                }
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j = 0; j < i; ++j) {
            const uint32_t T = tl + j * tile_bytes;
            for (uint32_t hh = 0; hh < 2; ++hh) {
                const uint32_t fs = (rs >> 4) * 2 + hh, fd = (rd >> 4) * 2 + hh;
                if constexpr (bfp8) {
                    volatile tt_l1_ptr uint8_t* e = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(T);
                    e[fd * 16 + (rd & 15)] = e[fs * 16 + (rs & 15)];
                    volatile tt_l1_ptr uint32_t* ms =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(T + 64 + fs * 256 + (rs & 15) * 16);
                    volatile tt_l1_ptr uint32_t* md =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(T + 64 + fd * 256 + (rd & 15) * 16);
                    for (uint32_t q = 0; q < 4; ++q) {
                        md[q] = ms[q];
                    }
                } else {
                    volatile tt_l1_ptr uint32_t* ms =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(T + fs * 512 + (rs & 15) * 32);
                    volatile tt_l1_ptr uint32_t* md =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(T + fd * 512 + (rd & 15) * 32);
                    for (uint32_t q = 0; q < 8; ++q) {
                        md[q] = ms[q];
                    }
                }
            }
        }
        i = 0;
        for (uint32_t kv = 0; kv < 2; ++kv) {
            for (uint32_t h = 0; h < nkv; ++h) {
                for (uint32_t t = 0; t < head_tiles; ++t) {
                    const uint32_t id = ((b * nkv + h) * tpb + tr) * head_tiles + t;
                    noc_async_write(tl + i * tile_bytes, (kv ? s_v : s_k).get_noc_addr(id), tile_bytes);
                    ++i;
                }
            }
        }
        noc_async_write_barrier();  // (the tiles' L1 is reused by the next layer)
    }
}
