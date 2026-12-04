// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, writer: unit (hb, r) -> Dt = 4 output tiles.
//   q / k (hb < 2*HBQ): head-major [B_rec * HBQ, Rr * 32, 128]: page ((b_rec * HBQ + h) * Rr + c) * Dt + i with
//                       b_rec = r / Rr, c = r % Rr (Rr = row tiles per recurrence sequence, i.e. after row folding)
//   v:                  token-major [N, HV * 128]: page r * (HV * Dt) + h * Dt + i
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "conv2_prof.hpp"

void kernel_main() {
    C2INIT();
#ifdef CONV2_PROF
    const uint32_t c2_t0 = c2clk();
#endif
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t Rr = get_compile_time_arg_val(1);
    constexpr uint32_t HBQ = get_compile_time_arg_val(2);
    constexpr uint32_t HV = get_compile_time_arg_val(3);
    constexpr uint32_t MODE = get_compile_time_arg_val(4);  // debug: bit5 skip the DRAM writes
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    // GATES (gdn-pre): beta / g row tiles ([B, S, HV] fp32, page r) on the compute's schedule (gate gi before
    // conv unit gi * u_count / gn); beta's tile has b in columns 16..31: written face-swapped (0<->1, 2<->3)
    constexpr uint32_t GT = get_compile_time_arg_val(v_args.next_compile_time_args_offset());
    constexpr auto be_args = TensorAccessorArgs<v_args.next_compile_time_args_offset() + 1>();
    constexpr auto g_args = TensorAccessorArgs<be_args.next_compile_time_args_offset()>();
    constexpr uint32_t Dt = 4;
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t s0 = get_arg_val<uint32_t>(3), n0 = get_arg_val<uint32_t>(4);
    const uint32_t s1 = get_arg_val<uint32_t>(5), n1 = get_arg_val<uint32_t>(6);
    const uint32_t s2 = get_arg_val<uint32_t>(7), n2 = get_arg_val<uint32_t>(8);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };
    constexpr uint32_t cb_out = 16;
    const uint32_t TB = get_tile_size(cb_out);  // bf16 (2048) or bfp8_b (1088) q / k / v
    const auto q_acc = TensorAccessor(q_args, q_addr, TB);
    const auto k_acc = TensorAccessor(k_args, k_addr, TB);
    const auto v_acc = TensorAccessor(v_args, v_addr, TB);
    DataflowBuffer out(cb_out);
    constexpr uint32_t cb_be = 17, cb_g = 18, FB = 1024;
    const uint32_t gs = GT ? get_arg_val<uint32_t>(9) : 0, gn = GT ? get_arg_val<uint32_t>(10) : 1;  // (1: no division by a constant 0 when GATES is off)
    uint32_t gi = 0;
    auto gate_due = [&](uint32_t i) { return (i * u_count) / gn; };
    auto write_gate = [&](uint32_t i) {
        const auto be_acc = TensorAccessor(be_args, get_arg_val<uint32_t>(11));
        const auto g_acc = TensorAccessor(g_args, get_arg_val<uint32_t>(12));
        const uint32_t r = gs + i;
        cb_wait_front(cb_be, 1);
        const uint32_t sb = get_read_ptr(cb_be);
        for (uint32_t f = 0; f < 4; f++) {
            noc_async_write(sb + (f ^ 1) * FB, be_acc.get_noc_addr(r, f * FB), FB);
        }
        cb_wait_front(cb_g, 1);
        noc_async_write(get_read_ptr(cb_g), g_acc.get_noc_addr(r), 4 * FB);
        noc_async_writes_flushed();
        cb_pop_front(cb_be, 1);
        cb_pop_front(cb_g, 1);
    };
#ifdef CONV2_SPLIT
    // (PPLX_CONV2_SPLIT): this RISC fills column tiles 2..3 of every unit for the bfp8 reader (same code as
    // conv2_reader_bfp8.cpp for i = 0..1; scratch layout identical). The reader posts unit j (semaphore 0 = j + 1, 2 =
    // act write pointer) once its x tiles landed and act is reserved, and pushes act only after semaphore 1 = j + 1.
    // DEADLOCK RULE: never block on out(j) while the reader waits for help: compute produces out(j) only after
    // act(j + 1 or j + 2) is pushed. So the loop polls (help first, then gates, then out), never blocking on out.
    constexpr uint32_t mt = get_compile_time_arg_val(g_args.next_compile_time_args_offset());
    constexpr uint32_t T = 4, XB = 1088, EB = 64, FBM = 256, RB = 16, MSTRIP = 48 * RB, cb_scr = 3;
    const uint32_t sbase = (get_write_ptr(cb_scr) + 63) & ~63u;
    const uint32_t xin0 = sbase;
    const uint32_t mstr0 = xin0 + 2 * Dt * XB;
    const uint32_t estr0 = mstr0 + 2 * Dt * 2 * MSTRIP;
    const uint32_t stage0 = estr0 + 2 * Dt * 2 * 48;
    const uint32_t zeros = stage0 + 2 * Dt * XB;
    const uint8_t noc = noc_index;
    volatile tt_l1_ptr uint32_t* sp_posted = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sp_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* sp_abase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    auto range_start = [&](uint32_t j) { return j == 0 || j == n0 || j == n0 + n1; };
    auto mstrip = [&](uint32_t p, uint32_t i, uint32_t side) { return mstr0 + ((p * Dt + i) * 2 + side) * MSTRIP; };
    auto estrip = [&](uint32_t p, uint32_t i, uint32_t side) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(estr0 + ((p * Dt + i) * 2 + side) * 48);
    };
    auto set256 = [&]() { noc_async_read_one_packet_set_state(get_noc_addr(xin0, noc), FBM, 0, noc); };
    auto copy256 = [&](uint32_t src, uint32_t dst) { noc_async_read_one_packet_with_state(src, dst, 0, noc); };
    auto help = [&](uint32_t j) {
        const uint32_t u = unit_of(j);
        const uint32_t r = u % R;
        const uint32_t s = j & 1, parity = j & 1;
        const bool seq_start = (r % mt) == 0;
        const bool from_dram = range_start(j) || (u / R) != ((u - 1) / R);
        const uint32_t abase = *sp_abase;
        set256();
        for (uint32_t i = 2; i < Dt; i++) {
            const uint32_t xin = xin0 + (s * Dt + i) * XB;
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                copy256(xin + EB + side * FBM, m + 16 * RB);
                copy256(xin + EB + (2 + side) * FBM, m + 32 * RB);
            }
        }
        for (uint32_t i = 2; i < Dt; i++) {
            const uint32_t xin = xin0 + (s * Dt + i) * XB;
            noc_async_read(get_noc_addr(xin, noc), abase + (i * T) * XB, XB, noc);  // d = 0
            const uint32_t st = stage0 + (s * Dt + i) * XB;
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                const uint32_t hsrc = seq_start ? zeros
                                      : from_dram ? st + EB + (2 + side) * FBM + 13 * RB
                                                  : mstrip(parity ^ 1, i, side) + 45 * RB;
                noc_async_read(get_noc_addr(hsrc, noc), m + 13 * RB, 3 * RB, noc);
            }
        }
        invalidate_l1_cache();
        for (uint32_t i = 2; i < Dt; i++) {
            volatile tt_l1_ptr uint32_t* xe = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xin0 + (s * Dt + i) * XB);
            volatile tt_l1_ptr uint32_t* se = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage0 + (s * Dt + i) * XB);
            volatile tt_l1_ptr uint32_t* out0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(abase + (i * T) * XB);
#pragma GCC unroll 2
            for (uint32_t side = 0; side < 2; side++) {
                volatile tt_l1_ptr uint32_t* E = estrip(parity, i, side);
                const uint32_t e3 = seq_start ? 0u : (from_dram ? se[(2 + side) * 4 + 3] : estrip(parity ^ 1, i, side)[11]);
                const uint32_t e4 = xe[side * 4], e5 = xe[side * 4 + 1], e6 = xe[side * 4 + 2], e7 = xe[side * 4 + 3];
                const uint32_t e8 = xe[(2 + side) * 4], e9 = xe[(2 + side) * 4 + 1], e10 = xe[(2 + side) * 4 + 2],
                               e11 = xe[(2 + side) * 4 + 3];
                E[11] = e11;
#pragma GCC unroll 3
                for (uint32_t d = 1; d < T; d++) {
                    volatile tt_l1_ptr uint32_t* o = out0 + d * (XB / 4);
                    const uint32_t sh = (4 - d) * 8, sl = 32 - sh;
                    o[side * 4 + 0] = (e3 >> sh) | (e4 << sl);
                    o[side * 4 + 1] = (e4 >> sh) | (e5 << sl);
                    o[side * 4 + 2] = (e5 >> sh) | (e6 << sl);
                    o[side * 4 + 3] = (e6 >> sh) | (e7 << sl);
                    o[(2 + side) * 4 + 0] = (e7 >> sh) | (e8 << sl);
                    o[(2 + side) * 4 + 1] = (e8 >> sh) | (e9 << sl);
                    o[(2 + side) * 4 + 2] = (e9 >> sh) | (e10 << sl);
                    o[(2 + side) * 4 + 3] = (e10 >> sh) | (e11 << sl);
                }
            }
        }
        noc_async_read_barrier();
        set256();
        for (uint32_t i = 2; i < Dt; i++) {
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                for (uint32_t d = 1; d < T; d++) {
                    const uint32_t dst = abase + (i * T + d) * XB + EB;
                    for (uint32_t h = 0; h < 2; h++) {
                        copy256(m + (16 - d + 16 * h) * RB, dst + (side + 2 * h) * FBM);
                    }
                }
            }
        }
        noc_async_read_barrier();
    };
    uint32_t jh = 0;
#endif
    for (uint32_t j = 0; j < u_count; j++) {
#ifdef CONV2_SPLIT
#ifdef CONV2_PROF
        const uint32_t c2_w0 = c2clk();
#endif
        while (true) {
            invalidate_l1_cache();
            if (jh < u_count && *sp_posted > jh) {
                C2T(2, help(jh));
                jh++;
                *sp_done = jh;
                continue;
            }
            if (jh >= j) {  // the reader is at unit j or later: gates due at j are on their way (as before)
                if constexpr (GT) {
                    if (gi < gn && gate_due(gi) == j) {
                        write_gate(gi++);
                        continue;
                    }
                }
                if (jh > j && out.pages_available_at_front(Dt)) {
                    break;
                }
            }
#if CONV2_SPLIT > 0
            riscv_wait(CONV2_SPLIT);  // back off between polls (L1 port pressure on the TRISCs, define = cycles)
#endif
        }
#ifdef CONV2_PROF
        c2acc[3] += c2clk() - c2_w0;  // whole poll loop incl. helps (slot 2)
#endif
#else
        if constexpr (GT) {
            while (gi < gn && gate_due(gi) == j) {
                write_gate(gi++);
            }
        }
#endif
        const uint32_t u = unit_of(j);
        const uint32_t hb = u / R, r = u % R;
        C2T(0, out.wait_front(Dt));
        const uint32_t src = out.get_read_ptr();
        if (MODE & 32) {
        } else if (hb < 2 * HBQ) {
            const uint32_t h = hb < HBQ ? hb : hb - HBQ;
            const uint32_t page = (((r / Rr) * HBQ + h) * Rr + (r % Rr)) * Dt;
            for (uint32_t i = 0; i < Dt; i++) {
                const uint64_t dst = hb < HBQ ? q_acc.get_noc_addr(page + i) : k_acc.get_noc_addr(page + i);
                noc_async_write(src + i * TB, dst, TB);
            }
        } else {
            const uint32_t page = r * (HV * Dt) + (hb - 2 * HBQ) * Dt;
            for (uint32_t i = 0; i < Dt; i++) {
                noc_async_write(src + i * TB, v_acc.get_noc_addr(page + i), TB);
            }
        }
        C2T(1, noc_async_writes_flushed());
        out.pop_front(Dt);
    }
    if constexpr (GT) {
        while (gi < gn) {
            write_gate(gi++);
        }
    }
    noc_async_write_barrier();
#ifdef CONV2_PROF
    c2acc[6] = c2clk() - c2_t0;
#endif
    C2DUMP();
}
