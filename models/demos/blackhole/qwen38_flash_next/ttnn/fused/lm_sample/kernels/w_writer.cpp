// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker BRISC of lm_sample (lm_head's worker writer plus the candidate scan): wait for the exchange core's `row` flag,
// expand the gathered packed row into the in0 tiles, then per output group write the logits tiles (row 0 into zeroed
// staging tiles) and scan their row 0 into this core's top `candidates` (value descending, local id ascending among
// equal keys: greedy_tail scan.cpp's insertion; this core's groups are contiguous vocabulary tiles in increasing
// order). The list [values (bf16 widened to fp32) | ids (0xFFFFFFFF: empty)] goes to slot `index` of the exchange
// core's outbox and its `lists` semaphore is raised (the exchange core has started: it cast the row). Compile-time
// args: 0 in0 cb, 1 out cb, 2 k_tiles, 3 kb, 4 row sem id, 5 nc, 6 staging cb, 7 candidates,
//   8 lists sem id, 9 list cb, 10.. accessor args (logits).
// Runtime args: 0 stage addr, 1 logits addr, 2 groups, 3 first tile, 4 index, 5-6 exchange core NoC (x, y), 7 outbox
// addr.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
constexpr uint32_t c_out = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t kb = get_compile_time_arg_val(3);
constexpr uint32_t row_sem = get_compile_time_arg_val(4);
constexpr uint32_t nc = get_compile_time_arg_val(5);
constexpr uint32_t staging_cb = get_compile_time_arg_val(6);
constexpr uint32_t candidates = get_compile_time_arg_val(7);
constexpr uint32_t lists_sem = get_compile_time_arg_val(8);
constexpr uint32_t list_cb = get_compile_time_arg_val(9);
constexpr auto out_args = TensorAccessorArgs<10>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t packed_tile_bytes = 64;

FORCE_INLINE uint16_t canonical(uint16_t bits) { return (bits & 0x7FFFu) ? bits : uint16_t(0); }
FORCE_INLINE uint32_t key_of(uint16_t bits) { return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u); }

void kernel_main() {
    const uint32_t stage = get_arg_val<uint32_t>(0);
    const uint32_t groups = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t staging = get_write_ptr(staging_cb);
    zero_l1(staging, nc * tile_bytes);
    Flag(row_sem).wait(1);
    if (groups != 0) {
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            cb_reserve_back(c_in0, kb);
            expand_row0(stage + k * packed_tile_bytes, kb, get_write_ptr(c_in0));
            cb_push_back(c_in0, kb);
        }
    }
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    uint32_t keys[candidates], ids[candidates];
    uint16_t bits_kept[candidates];
    uint32_t kept = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(c_out, nc);
        const uint32_t rd = get_read_ptr(c_out);
        for (uint32_t j = 0; j < nc; ++j) {
            row0_into(rd + j * tile_bytes, staging + j * tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < nc; ++j) {
            noc_async_write(staging + j * tile_bytes, out.get_noc_addr(first + g * nc + j), tile_bytes);
        }
        // the scan of row 0 (face 0 lanes 0-15, face 1 lanes 16-31) while the writes travel
        volatile tt_l1_ptr uint16_t* half = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging);
        for (uint32_t j = 0; j < nc; ++j) {
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint16_t b = canonical(half[j * 1024 + (lane < 16 ? lane : 256 + (lane - 16))]);
                const uint32_t key = key_of(b);
                if (kept == candidates && key <= keys[candidates - 1]) {
                    continue;
                }
                uint32_t at = kept < candidates ? kept : candidates - 1;
                while (at > 0 && keys[at - 1] < key) {
                    keys[at] = keys[at - 1];
                    bits_kept[at] = bits_kept[at - 1];
                    ids[at] = ids[at - 1];
                    --at;
                }
                keys[at] = key;
                bits_kept[at] = b;
                ids[at] = (first + g * nc + j) * 32 + lane;
                if (kept < candidates) {
                    ++kept;
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(c_out, nc);
    }
    const uint32_t list = get_write_ptr(list_cb);
    volatile tt_l1_ptr uint32_t* l = word(list);
    for (uint32_t i = 0; i < candidates; ++i) {
        l[i] = i < kept ? static_cast<uint32_t>(bits_kept[i]) << 16 : 0u;
        l[candidates + i] = i < kept ? ids[i] : 0xFFFFFFFFu;
    }
    const uint32_t xx = get_arg_val<uint32_t>(5), xy = get_arg_val<uint32_t>(6);
    noc_async_write(
        list,
        get_noc_addr(xx, xy, get_arg_val<uint32_t>(7) + get_arg_val<uint32_t>(4) * 8 * candidates),
        8 * candidates);
    noc_async_write_barrier();
    Flag(lists_sem).post(xx, xy);
    noc_async_atomic_barrier();
}
