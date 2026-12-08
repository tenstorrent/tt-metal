// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter step states of one round (mtp.py DraftState.build_both) as ONE data-movement program, from the verify positions pos_v [T_v]
// and the frontier rows f_rows [T_d] (int32 row-major):
//   role 0, core per verify row t:  RoPE rows Ch / Sh / nSh of pos_v[t]                      (rope_rows.cpp, set 0)
//   role 1, core per draft row r:   RoPE rows of q_r = f_rows[r] + r / U + 1                  (rope_rows.cpp, set 1)
//                                   + the frontier mask: mask table row f_rows[r] in rows 0..NH-1 of 6 tiles, [T_d,1,NH,L_D]
//   role 2, one core:               ring_j[j][b] = pos_v[b] % RING if b % n == j else -1        (n int32 [T_v] pages)
// All integer values the stock chain computes in fp32 (positions < 2^24) or bf16 (slots < 256) are exact, so integer maths here
// gives the same bits. Every bf16 zero is written as +0.0 (the stock packer stores zeros as +0.0; see rope_rows.cpp).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

inline uint32_t plus_zero(uint32_t x) {
    const uint32_t lo = (x & 0x7FFFu) ? (x & 0xFFFFu) : 0u;
    const uint32_t hi = (x & 0x7FFF0000u) ? (x & 0xFFFF0000u) : 0u;
    return hi | lo;
}

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t TV = get_compile_time_arg_val(3);
    constexpr uint32_t POS_PB = get_compile_time_arg_val(4);   // pos_v page bytes
    constexpr uint32_t POS_EPP = get_compile_time_arg_val(5);  // pos_v elements per page
    constexpr uint32_t F_PB = get_compile_time_arg_val(6);
    constexpr uint32_t F_EPP = get_compile_time_arg_val(7);
    constexpr uint32_t NHR = get_compile_time_arg_val(8);      // mask rows per tile (heads)
    constexpr uint32_t MROW = get_compile_time_arg_val(9);     // mask table row bytes (L_D * 2)
    constexpr uint32_t RING = get_compile_time_arg_val(10);
    constexpr auto pos_args = TensorAccessorArgs<11>();
    constexpr auto f_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto tab_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();
    constexpr auto mtab_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<mtab_args.next_compile_time_args_offset()>();
    constexpr auto ring_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t MT = MROW / 64;  // mask tiles per row (32 bf16 columns each)

    // scratch (bytes): rope tiles C0 | Z | C14 | C15 | S14 | S15 | N14 | N15, mask tiles x MT, the pos_v pages (one 64 B aligned slot each:
    // a DRAM read keeps its source alignment), the f_rows page, cos row (128 B), sin row (128 B), mask row, ring pages (128 B each)
    constexpr uint32_t TB = 2048;
    constexpr uint32_t PSLOT = ((POS_PB + 63) / 64) * 64;
    constexpr uint32_t B_C0 = 0, B_Z = TB, B_C14 = 2 * TB, B_S14 = 4 * TB, B_N14 = 6 * TB, B_M = 8 * TB;
    constexpr uint32_t B_POS = B_M + MT * TB, B_F = B_POS + ((TV + POS_EPP - 1) / POS_EPP) * PSLOT;
    constexpr uint32_t B_COS = B_F + ((F_PB + 63) / 64) * 64, B_SIN = B_COS + 128, B_MROW = B_SIN + 128;
    constexpr uint32_t B_RING = B_MROW + ((MROW + 63) / 64) * 64;

    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t t = get_arg_val<uint32_t>(1);
    // common: pos_v, f_rows, C table, S table, mask table, Ch / Sh / nSh verify, Ch / Sh / nSh draft, mask out, ring_j x N
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t f_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);

    if (role == 2) {
        const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PB);
        for (uint32_t p = 0; p * POS_EPP < TV; ++p) {
            noc.async_read(pos_acc, cb, POS_PB, {.page_id = p, .offset_bytes = 0}, {.offset_bytes = B_POS + p * PSLOT});
        }
        noc.async_read_barrier();
        for (uint32_t j = 0; j < N; ++j) {
            const auto out = TensorAccessor(ring_args, get_common_arg_val<uint32_t>(12 + j), TV * 4);
            for (uint32_t b = 0; b < TV; ++b) {
                const uint32_t v = w[(B_POS + (b / POS_EPP) * PSLOT) / 4 + b % POS_EPP];
                w[B_RING / 4 + j * 32 + b] = (b % N == j) ? v % RING : 0xFFFFFFFFu;
            }
            noc.async_write(cb, out, TV * 4, {.offset_bytes = B_RING + j * 128}, {.page_id = 0, .offset_bytes = 0});
        }
        noc.async_write_barrier();
        return;
    }

    // position of this row: element t of pos_v (role 0) or f_rows[t] + t / U + 1 (role 1)
    uint32_t pos, f = 0;
    if (role == 0) {
        const auto acc = TensorAccessor(pos_args, pos_addr, POS_PB);
        noc.async_read(acc, cb, POS_PB, {.page_id = t / POS_EPP, .offset_bytes = 0}, {.offset_bytes = B_POS});
        noc.async_write_zeros(cb, 8 * TB, {.offset_bytes = B_C0});
        noc.write_zeros_l1_barrier();
        noc.async_read_barrier();
        pos = w[B_POS / 4 + t % POS_EPP];
    } else {
        const auto acc = TensorAccessor(f_args, f_addr, F_PB);
        noc.async_read(acc, cb, F_PB, {.page_id = t / F_EPP, .offset_bytes = 0}, {.offset_bytes = B_F});
        noc.async_write_zeros(cb, (8 + MT) * TB, {.offset_bytes = B_C0});
        noc.write_zeros_l1_barrier();
        noc.async_read_barrier();
        f = w[B_F / 4 + t % F_EPP];
        pos = f + t / U + 1;
        const auto mt = TensorAccessor(mtab_args, get_common_arg_val<uint32_t>(4), MROW);
        noc.async_read(mt, cb, MROW, {.page_id = f, .offset_bytes = 0}, {.offset_bytes = B_MROW});
    }
    const auto c_acc = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(2), 128);
    const auto s_acc = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(3), 128);
    noc.async_read(c_acc, cb, 128, {.page_id = pos, .offset_bytes = 0}, {.offset_bytes = B_COS});
    noc.async_read(s_acc, cb, 128, {.page_id = pos, .offset_bytes = 0}, {.offset_bytes = B_SIN});
    // C0 row 0: 1.0 in faces 0 and 1 (row 0 of a bf16 tile = 16 elements at byte 0 and 16 at byte 512)
    for (uint32_t i = 0; i < 8; ++i) {
        w[B_C0 / 4 + i] = 0x3F803F80u;
        w[B_C0 / 4 + 128 + i] = 0x3F803F80u;
    }
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* cr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_COS);
    volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_SIN);
    for (uint32_t j = 0; j < 2; ++j) {
        for (uint32_t fc = 0; fc < 2; ++fc) {
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t src = j * 16 + fc * 8 + i;    // word of the 64-element row
                const uint32_t dst = j * 512 + fc * 128 + i;  // word of tile 14 + j, row 0 of face fc
                w[B_C14 / 4 + dst] = plus_zero(cr[src]);
                w[B_S14 / 4 + dst] = plus_zero(sr[src]);
                w[B_N14 / 4 + dst] = plus_zero(sr[src] ^ 0x80008000u);
            }
        }
    }
    const uint32_t o = role == 0 ? 5 : 8;
    const auto c_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(o), TB);
    const auto s_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(o + 1), TB);
    const auto n_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(o + 2), TB);
    for (uint32_t k = 0; k < 16; ++k) {
        const uint32_t pg = t * 16 + k;
        const uint32_t cs = k < 14 ? B_C0 : B_C14 + (k - 14) * TB;
        const uint32_t ss = k < 14 ? B_Z : B_S14 + (k - 14) * TB;
        const uint32_t ns = k < 14 ? B_Z : B_N14 + (k - 14) * TB;
        noc.async_write(cb, c_out, TB, {.offset_bytes = cs}, {.page_id = pg, .offset_bytes = 0});
        noc.async_write(cb, s_out, TB, {.offset_bytes = ss}, {.page_id = pg, .offset_bytes = 0});
        noc.async_write(cb, n_out, TB, {.offset_bytes = ns}, {.page_id = pg, .offset_bytes = 0});
    }
    if (role == 1) {
        // mask tile c: columns 32 c .. 32 c + 31 of the table row in rows 0..NHR-1 (faces 0 / 1: 16 columns = 8 words per face row)
        volatile tt_l1_ptr uint32_t* mr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_MROW);
        for (uint32_t c = 0; c < MT; ++c) {
            for (uint32_t r = 0; r < NHR; ++r) {
                for (uint32_t i = 0; i < 8; ++i) {
                    w[(B_M + c * TB) / 4 + r * 8 + i] = plus_zero(mr[c * 16 + i]);
                    w[(B_M + c * TB) / 4 + 128 + r * 8 + i] = plus_zero(mr[c * 16 + 8 + i]);
                }
            }
        }
        const auto m_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(11), TB);
        for (uint32_t c = 0; c < MT; ++c) {
            noc.async_write(cb, m_out, TB, {.offset_bytes = B_M + c * TB}, {.page_id = t * MT + c, .offset_bytes = 0});
        }
    }
    noc.async_write_barrier();
}
