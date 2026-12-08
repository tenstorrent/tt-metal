// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2 (tt/fused_engram_gate.py gate_exact), reader of both programs (PHASE 0: products, 1: gate
// and output). Core c of NC owns tile columns d in [d0, d0 + DPC) of D = 5120. Compact tile (rt, d): row r = 4 t' + i
// holds stream i of token t = 8 rt + t' (the rows of the stock [1, 1, 4T, D] reshape); rows of tokens >= T are 0.
//   X_c(rt, d): rows 0..3 of x tile (t, d) (face 0 / face 1, 2 x 256 B) -> compact face rows 4t'..4t'+3
//   PHASE 0: K_i(d) = kv tile (i * 160 + d), W(d) = page d of the [1, 1, 32, D] weight rows (row r = w'[r % 4]); both
//            resident (read in the rt = 0 pass)
//   PHASE 1: S = the 3 NRT row-sum tiles of the stock matmul (a, b, c; column 0), V(d) = kv tile (640 + d), resident
// Selection constants (bf16, 5 per rt): Sel_i,rt[r, s] = 1 iff r % 4 == i and s == 8 rt + r / 4 < T, Rep_rt = sum_i.
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3 PHASE, 4-6 (compute only), 7+ TensorAccessorArgs of x, kv, (w | s)
// Runtime args:      0 x addr, 1 kv addr, 2 w / s addr, 3 d0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_X = 0, CB_K = 1, CB_W = 2, CB_V = 3, CB_SEL = 4, CB_S = 5;
constexpr uint32_t DT = 160, T4 = 4096, T2 = 2048;

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        const uint32_t k = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, addr, k);
        addr += k;
        bytes -= k;
    }
}
// byte offset of row r, face column fc, of an fp32 tile
FORCE_INLINE uint32_t frow(uint32_t r, uint32_t fc) { return (((r >> 4) * 2 + fc) * 256 + (r & 15) * 16) * 4; }
FORCE_INLINE uint32_t b16_off(uint32_t r, uint32_t c) {
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * 2;
}
// rows r0..31 of an fp32 tile = 0
FORCE_INLINE void zero_rows(uint32_t tile, uint32_t r0) {
    if (r0 >= 32) {
        return;
    }
    if (r0 < 16) {
        zero_l1(tile + frow(r0, 0), (16 - r0) * 64);
        zero_l1(tile + frow(r0, 1), (16 - r0) * 64);
        zero_l1(tile + 2048, 2048);
    } else {
        zero_l1(tile + frow(r0, 0), (32 - r0) * 64);
        zero_l1(tile + frow(r0, 1), (32 - r0) * 64);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t PHASE = get_compile_time_arg_val(3);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto kv_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    static_assert(T >= 1 && T <= 32, "tokens fit one tile row of kv");
    const auto xa = TensorAccessor(x_args, get_arg_val<uint32_t>(0), T4);
    const auto kva = TensorAccessor(kv_args, get_arg_val<uint32_t>(1), T2);
    const auto ta = TensorAccessor(t_args, get_arg_val<uint32_t>(2), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(3);

    if constexpr (PHASE == 1) {  // the row sums first: the gate is computed before any output tile
        cb_reserve_back(CB_S, 3 * NRT);
        const uint32_t sb = get_write_ptr(CB_S);
        for (uint32_t j = 0; j < 3 * NRT; ++j) {
            noc_async_read(ta.get_noc_addr(j), sb + j * T4, T4);
        }
    }

    // ---- selection constants (zeroed by copying one zeroed 2 KiB tile)
    cb_reserve_back(CB_SEL, 5 * NRT);
    const uint32_t selb = get_write_ptr(CB_SEL);
    zero_l1(selb, T2);
    noc_async_read_barrier();
    const uint64_t zsrc = get_noc_addr(selb);
    for (uint32_t k = 1; k < 5 * NRT; ++k) {
        noc_async_read(zsrc, selb + k * T2, T2);
    }
    noc_async_read_barrier();
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t s = 8 * rt + r / 4;  // token of compact row r
            if (s < T) {
                const uint32_t sel = selb + (rt * 5 + (r % 4)) * T2, rep = selb + (rt * 5 + 4) * T2;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sel + b16_off(r, s)) = 0x3F80;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rep + b16_off(r, s)) = 0x3F80;
            }
        }
    }
    cb_push_back(CB_SEL, 5 * NRT);
    if constexpr (PHASE == 1) {
        cb_push_back(CB_S, 3 * NRT);
    }

    // ---- rt outer, d inner; the per-column operands are read once, in the rt = 0 pass, into resident pages (index d)
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        const uint32_t tv = (T - 8 * rt) < 8 ? (T - 8 * rt) : 8;  // valid tokens in this compact tile
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            const uint32_t d = d0 + dd;
            if (rt == 0) {
                if constexpr (PHASE == 0) {
                    cb_reserve_back(CB_K, 4);
                    cb_reserve_back(CB_W, 1);
                    const uint32_t kb = get_write_ptr(CB_K);
                    for (uint32_t i = 0; i < 4; ++i) {
                        noc_async_read(kva.get_noc_addr(i * DT + d), kb + i * T2, T2);
                    }
                    noc_async_read(ta.get_noc_addr(d), get_write_ptr(CB_W), T4);
                } else {
                    cb_reserve_back(CB_V, 1);
                    noc_async_read(kva.get_noc_addr(640 + d), get_write_ptr(CB_V), T2);
                }
            }
            cb_reserve_back(CB_X, 1);
            const uint32_t xb = get_write_ptr(CB_X);
            for (uint32_t tp = 0; tp < tv; ++tp) {
                const uint64_t src = xa.get_noc_addr((8 * rt + tp) * DT + d);
                noc_async_read(src, xb + frow(4 * tp, 0), 256);
                noc_async_read(src + 1024, xb + frow(4 * tp, 1), 256);
            }
            zero_rows(xb, 4 * tv);
            noc_async_read_barrier();
            if (rt == 0) {
                if constexpr (PHASE == 0) {
                    cb_push_back(CB_K, 4);
                    cb_push_back(CB_W, 1);
                } else {
                    cb_push_back(CB_V, 1);
                }
            }
            cb_push_back(CB_X, 1);
        }
    }
}
