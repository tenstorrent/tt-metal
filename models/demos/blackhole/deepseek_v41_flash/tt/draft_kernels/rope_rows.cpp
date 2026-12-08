// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter step state: the full-width RoPE rows Ch / Sh / nSh [1,T,1,512] bf16 TILE of one position set from the compact
// [P,64] cos / sin tables, i.e. embedding x 2 + (concat + to_layout) x 2 + neg of the stock build (rope_compact.py full):
// row 0 of user t = [1.0 x 448 | cos(idx_t)] / [0 x 448 | sin(idx_t)] / the sign-flipped Sh row; padding rows 1..31 = 0
// (tilize pad value). Every zero is written as +0.0: the stock neg flips the sign in DST, but the packer stores zeros as +0.0
// (tt-llk ckernel_sfpu_fill_negative_zero.h), so nSh holds +0.0 wherever Sh is zero. One core per (set, user); it writes
// the 48 tiles of its user.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

// two bf16 per word: a zero half (either sign) becomes +0.0
inline uint32_t plus_zero(uint32_t x) {
    const uint32_t lo = (x & 0x7FFFu) ? (x & 0xFFFFu) : 0u;
    const uint32_t hi = (x & 0x7FFF0000u) ? (x & 0xFFFF0000u) : 0u;
    return hi | lo;
}

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr auto idx_args = TensorAccessorArgs<1>();
    constexpr auto tab_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    // scratch (bytes): 8 tiles C0 | Z | C14 | C15 | S14 | S15 | N14 | N15 (Z: all zero, the Sh and nSh tiles 0..13), then
    // index (64 B), cos row (128 B), sin row (128 B)
    constexpr uint32_t TB = 2048;
    constexpr uint32_t B_C0 = 0, B_Z = TB, B_C14 = 2 * TB, B_S14 = 4 * TB, B_N14 = 6 * TB;
    constexpr uint32_t B_IDX = 8 * TB, B_COS = B_IDX + 64, B_SIN = B_COS + 128;

    const uint32_t set = get_arg_val<uint32_t>(0);
    const uint32_t t = get_arg_val<uint32_t>(1);
    // common: idx address per set (2), cos table, sin table, then 3 outputs per set (Ch, Sh, nSh)
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(set);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t oc = get_common_arg_val<uint32_t>(4 + 3 * set);
    const uint32_t os = get_common_arg_val<uint32_t>(5 + 3 * set);
    const uint32_t on = get_common_arg_val<uint32_t>(6 + 3 * set);

    Noc noc;
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, 4);
    noc.async_read(idx_acc, cb, 4, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = B_IDX});
    noc.async_write_zeros(cb, 8 * TB, {.offset_bytes = B_C0});
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_IDX);
    const auto c_acc = TensorAccessor(tab_args, c_addr, 128);
    const auto s_acc = TensorAccessor(tab_args, s_addr, 128);
    noc.async_read(c_acc, cb, 128, {.page_id = pos, .offset_bytes = 0}, {.offset_bytes = B_COS});
    noc.async_read(s_acc, cb, 128, {.page_id = pos, .offset_bytes = 0}, {.offset_bytes = B_SIN});

    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    // C0 row 0: 1.0 in faces 0 and 1 (row 0 of a bf16 tile = 16 elements at byte 0 and 16 at byte 512)
    for (uint32_t i = 0; i < 8; ++i) {
        w[B_C0 / 4 + i] = 0x3F803F80u;
        w[B_C0 / 4 + 128 + i] = 0x3F803F80u;
    }
    noc.async_read_barrier();
    // rope tiles j = 0 / 1: table columns 32 j .. 32 j + 31 -> row 0 of tile 14 + j
    volatile tt_l1_ptr uint32_t* cr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_COS);
    volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_SIN);
    for (uint32_t j = 0; j < 2; ++j) {
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t src = j * 16 + f * 8 + i;  // word of the 64-element row
                const uint32_t dst = j * 512 + f * 128 + i;  // word of tile 14 + j, row 0 of face f
                w[B_C14 / 4 + dst] = plus_zero(cr[src]);
                w[B_S14 / 4 + dst] = plus_zero(sr[src]);
                w[B_N14 / 4 + dst] = plus_zero(sr[src] ^ 0x80008000u);
            }
        }
    }
    const auto c_out = TensorAccessor(out_args, oc, TB);
    const auto s_out = TensorAccessor(out_args, os, TB);
    const auto n_out = TensorAccessor(out_args, on, TB);
    for (uint32_t k = 0; k < 16; ++k) {
        const uint32_t pg = t * 16 + k;
        const uint32_t cs = k < 14 ? B_C0 : B_C14 + (k - 14) * TB;
        const uint32_t ss = k < 14 ? B_Z : B_S14 + (k - 14) * TB;
        const uint32_t ns = k < 14 ? B_Z : B_N14 + (k - 14) * TB;
        noc.async_write(cb, c_out, TB, {.offset_bytes = cs}, {.page_id = pg, .offset_bytes = 0});
        noc.async_write(cb, s_out, TB, {.offset_bytes = ss}, {.page_id = pg, .offset_bytes = 0});
        noc.async_write(cb, n_out, TB, {.offset_bytes = ns}, {.page_id = pg, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
