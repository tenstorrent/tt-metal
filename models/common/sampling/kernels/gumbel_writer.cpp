// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the full-vocab Gumbel sampler (models/common/sampling/tt_gumbel.py), one noise core: scans this core's
// FP32 noised tiles (logits + w * G) and keeps the maximum of every row (user), ties to the lowest vocab id; writes
// the 32 (order key, vocab id) pairs into page `slot` of the device's candidate tensor (UINT32 [1, 1, slots, 64]
// row-major, one 256-byte page per core: words 2r, 2r + 1 = row r), then stores launch counter + 1 in this core's
// PRNG state page (the compute kernel seeds the next launch from it). In the maximum pass (advance = 0) it scans the
// one or two tiles of gumbel_max.cpp the same way (only the keys are used) and leaves the counter alone.
//
// Layout: element (row r, column c) of tile t holds local vocab id t * 32 + c of this device, i.e. global id
// id_base + t * 32 + c. A 32x32 FP32 tile is four 16x16 faces, row-major inside a face: face (h, g) holds rows
// 16h..16h+15 and columns 16g..16g+15. Each row is scanned in increasing column order and the tiles in increasing
// order, so a strict ">" keeps the lowest id among equal values. Only the first `last_cols` columns of the core's
// last tile are scanned (the rest is vocabulary padding: never drawn, whatever its value).
// Order key: the float bits mapped to an unsigned key with the same order as the values; 0 is below every key a
// value can get, so a row without candidates never wins. +NaN is skipped (a NaN logit is never drawn).
//
// compile-time args: [cb_noised, cb_res, cb_state, state_page_bytes, advance,
//                     TensorAccessorArgs(cand), TensorAccessorArgs(state)]
// runtime args: [cand_addr, state_addr, slot, n, id_base, last_cols]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr int32_t kPosInfKey = 0x7F800000;  // signed key of +inf; larger keys are +NaN
constexpr int32_t kNegZeroKey = -1;         // signed key of -0.0 (+0.0 has key 0)
// IEEE-754 bits as int32 -> signed key with the same order as the float values
inline int32_t signed_key(int32_t b) { return b ^ ((b >> 31) & 0x7FFFFFFF); }

// A new maximum with -0.0's key is kept as +0.0's key: -0.0 == +0.0, so a later +0.0 must not beat it and the pick
// must see equal keys (a greedy row, noise weight 0, can turn a -0.0 logit into +0.0 on some launches). Done only
// when the maximum changes: a check per element costs ~11% of the draw time in this scalar scan.
inline void scan_face_row(
    const volatile tt_l1_ptr int32_t* v, uint32_t cols, uint32_t id0, int32_t& best_key, uint32_t& best_id) {
    for (uint32_t c = 0; c < cols; ++c) {
        const int32_t k = signed_key(v[c]);
        if (k > best_key && k <= kPosInfKey) {
            best_key = k == kNegZeroKey ? 0 : k;
            best_id = id0 + c;
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t cand_addr = get_arg_val<uint32_t>(0);
    const uint32_t state_addr = get_arg_val<uint32_t>(1);
    const uint32_t slot = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t id_base = get_arg_val<uint32_t>(4);
    const uint32_t last_cols = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_noised = get_compile_time_arg_val(0);
    constexpr uint32_t cb_res = get_compile_time_arg_val(1);
    constexpr uint32_t cb_state = get_compile_time_arg_val(2);
    constexpr uint32_t state_page_bytes = get_compile_time_arg_val(3);
    constexpr bool advance = get_compile_time_arg_val(4) == 1;
    constexpr auto cand_args = TensorAccessorArgs<5>();
    constexpr auto state_args = TensorAccessorArgs<cand_args.next_compile_time_args_offset()>();
    const auto cand = TensorAccessor(cand_args, cand_addr, 256);
    const auto state = TensorAccessor(state_args, state_addr, state_page_bytes);

    int32_t best_key[32];
    uint32_t best_id[32];
    for (uint32_t r = 0; r < 32; ++r) {
        best_key[r] = INT32_MIN;
        best_id[r] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t base = id_base + i * 32;
        const uint32_t cols = (i + 1 == n) ? last_cols : 32;
        const uint32_t cols_left = cols < 16 ? cols : 16;
        const uint32_t cols_right = cols > 16 ? cols - 16 : 0;
        cb_wait_front(cb_noised, 1);
        const volatile tt_l1_ptr int32_t* v = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_read_ptr(cb_noised));
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t fr = 0; fr < 16; ++fr) {
                const uint32_t r = 16 * h + fr;
                int32_t key = best_key[r];
                uint32_t id = best_id[r];
                scan_face_row(v + (2 * h) * 256 + fr * 16, cols_left, base, key, id);
                scan_face_row(v + (2 * h + 1) * 256 + fr * 16, cols_right, base + 16, key, id);
                best_key[r] = key;
                best_id[r] = id;
            }
        }
        cb_pop_front(cb_noised, 1);
    }

    cb_reserve_back(cb_res, 1);
    const uint32_t res_l1 = get_write_ptr(cb_res);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res_l1);
    for (uint32_t r = 0; r < 32; ++r) {
        // unsigned key: same order as the signed one, 0 = no candidate
        const bool found = best_key[r] != INT32_MIN;
        out[2 * r] = found ? static_cast<uint32_t>(best_key[r]) ^ 0x80000000u : 0;
        out[2 * r + 1] = best_id[r];
    }
    noc_async_write(res_l1, cand.get_noc_addr(slot), 256);

    if (advance && n > 0) {
        cb_reserve_back(cb_state, 1);
        const uint32_t state_l1 = get_write_ptr(cb_state);
        noc_async_read(state.get_noc_addr(slot), state_l1, state_page_bytes);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state_l1);
        s[1] = s[1] + 1;
        noc_async_write(state_l1, state.get_noc_addr(slot), state_page_bytes);
    }
    noc_async_write_barrier();
}
