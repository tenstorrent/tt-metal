// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a58 ring2 routing index, pass 1: scan (layout in r2_common.hpp). Core (head h, chunk c) reads its token tiles of the
// compact routing (ids + weights, all rows of the ring) twice: first the counts (per local slot of the own / previous
// group, per group for the balance plan) and the per-tile prefixes, then the token lists of each local slot, packed
// in L1 (64-byte aligned segments), written to list pages (h * P + c) * 64 + j.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"
#include "r2_common.hpp"

void kernel_main() {
    const uint32_t r2_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t dev_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_tile = get_compile_time_arg_val(0);  // 4 tiles (2 x ids + weights)
    constexpr uint32_t cb_list = get_compile_time_arg_val(1);  // packed lists
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);  // cnt row + ltab rows + dev row
    constexpr auto r2_args = TensorAccessorArgs<3>();
    constexpr auto cnt_args = TensorAccessorArgs<r2_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();
    constexpr auto dev_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();

    constexpr uint32_t TB = 32 * 32 * 2;  // bf16 tile
    constexpr uint32_t ROW = r2::ROW_WORDS * 4;

    const uint32_t me = get_absolute_logical_x() * IX_GRID_Y + get_absolute_logical_y();
    if (me >= IX_HL * IX_P) {
        return;
    }
    const uint32_t h = me / IX_P, c = me % IX_P;
    const uint32_t t0 = r2::chunk_t0(c), nt = r2::chunk_nt(c);

    const auto r2_acc = TensorAccessor(r2_args, r2_addr, TB);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto list_acc = TensorAccessor(list_args, list_addr, IX_LMAX * 4);
    const auto dev_acc = TensorAccessor(dev_args, dev_addr, 128);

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
    // meta: row 0 cnt, rows 1 .. nt ltab, then the dev row (32 words)
    const uint32_t dev_l1 = meta_l1 + (1 + IX_NTMAX) * ROW;
    noc.async_read(dev_acc, CoreLocalMem<uint32_t>(dev_l1), 128, {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t own = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dev_l1)[0];
    const uint32_t prev = (own + R2_SP - 1) % R2_SP;

    const uint32_t id_page0 = h * IX_T + t0, w_page0 = (IX_HL + h) * IX_T + t0;
    const auto issue = [&](uint32_t k) {
        const uint32_t b = tile_l1 + (k & 1) * 2 * TB;
        noc.async_read(r2_acc, CoreLocalMem<uint32_t>(b), TB, {.page_id = id_page0 + k}, {});
#if !R2_PACK1
        noc.async_read(r2_acc, CoreLocalMem<uint32_t>(b + TB), TB, {.page_id = w_page0 + k}, {});
#endif
    };

    uint32_t cnt[r2::SLOTS + 8];
    uint32_t off[r2::SLOTS];
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t e = 0; e < r2::SLOTS + 8; ++e) {
            cnt[e] = 0;
        }
        issue(0);
        for (uint32_t k = 0; k < nt; ++k) {
            noc.async_read_barrier();
            invalidate_l1_cache();
            if (k + 1 < nt) {
                issue(k + 1);
            }
            if (pass == 0) {
                volatile tt_l1_ptr uint32_t* lrow = meta + (1 + k) * r2::ROW_WORDS;
                for (uint32_t e = 0; e < r2::SLOTS + 8; ++e) {
                    lrow[e] = cnt[e];
                }
            }
            const uint32_t b = tile_l1 + (k & 1) * 2 * TB;
            volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b);
#if R2_PACK1  // ids in columns 0 .. K - 1, weights in K .. 2K - 1 of the same tile
            volatile tt_l1_ptr uint16_t* ws = ids + R2_K;
#else
            volatile tt_l1_ptr uint16_t* ws = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b + TB);
#endif
            const uint32_t tok0 = h * IX_N + (t0 + k) * 32;
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t base = (i >> 4) * 512 + (i & 15) * 16;
                for (uint32_t q = 0; q < R2_K; ++q) {
                    if (!r2::routed(ws[base + q])) {
                        continue;
                    }
                    const uint32_t id = r2::bf16_int(ids[base + q]);
                    const uint32_t grp = id >> 5;
                    uint32_t j;
                    if (grp == own) {
                        j = id & 31;
                    } else if (grp == prev) {
                        j = 32 + (id & 31);
                    } else {
                        if (pass == 0) {
                            cnt[r2::GRP0 + grp]++;
                        }
                        continue;
                    }
                    if (pass == 0) {
                        cnt[r2::GRP0 + grp]++;
                    } else {
                        list[off[j] + cnt[j]] = tok0 + i;
                    }
                    cnt[j]++;
                }
            }
        }
        if (pass == 0) {
            uint32_t o = 0;
            for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                off[j] = o;
                o += (cnt[j] + 15) & ~15u;  // 64-byte aligned segments
            }
            for (uint32_t e = 0; e < r2::SLOTS + 8; ++e) {
                meta[e] = cnt[e];
            }
            for (uint32_t e = r2::SLOTS + 8; e < r2::ROW_WORDS; ++e) {
                meta[e] = 0;
            }
        }
    }
    EX_STORE_FENCE();
    noc.async_write(CoreLocalMem<uint32_t>(meta_l1), cnt_acc, ROW, {}, {.page_id = me});
    for (uint32_t k = 0; k < nt; ++k) {
        noc.async_write(CoreLocalMem<uint32_t>(meta_l1 + (1 + k) * ROW), ltab_acc, ROW, {}, {.page_id = id_page0 + k});
    }
    for (uint32_t j = 0; j < r2::SLOTS; ++j) {
        if (cnt[j] > 0) {
            const uint32_t bytes = (cnt[j] * 4 + 63) & ~63u;
            noc.async_write(
                CoreLocalMem<uint32_t>(list_l1 + off[j] * 4), list_acc, bytes, {}, {.page_id = me * r2::SLOTS + j});
        }
    }
    noc.async_write_barrier();
}
