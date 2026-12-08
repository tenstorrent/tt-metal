// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2 with DSV41_EGX_SPREAD=1 (tt/fused_engram_gate.py gate_exact), reader of both programs (PHASE
// 0: products, 1: gate and output). The egx_reader.cpp layout spread over the grid: core (g, c) owns the R compact row
// tiles [rt0, rt0 + R) and the ND <= DPC tile columns [d0, d0 + ND) of D = 5120. Every operand of the core is read
// with one barrier and stays resident (index r * ND + dd for x, dd for the per-column tiles).
//   X_c(rt, d): rows 0..3 of x tile (t, d) (face 0 / face 1, 2 x 256 B) -> compact face rows 4t'..4t'+3
//   PHASE 0: K_i(d) = kv tile (i * 160 + d), W(d) = page d of the [1, 1, 32, D] weight rows
//   PHASE 1: S = the 3 NRT row-sum tiles of the stock matmul (a, b, c; column 0), V(d) = kv tile (640 + d)
// Selection constants (bf16, 5 per own row tile r): Sel_i,r[q, s] = 1 iff q % 4 == i and s == 8 (rt0 + r) + q / 4 < T,
// Rep_r = sum_i.
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3 PHASE, 4-6 (compute only), 7 R, 8+ TensorAccessorArgs of x, kv, (w | s)
// Runtime args:      0 x addr, 1 kv addr, 2 w / s addr, 3 d0, 4 ND, 5 rt0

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
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto kv_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    static_assert(T >= 1 && T <= 32, "tokens fit one tile row of kv");
    const auto xa = TensorAccessor(x_args, get_arg_val<uint32_t>(0), T4);
    const auto kva = TensorAccessor(kv_args, get_arg_val<uint32_t>(1), T2);
    const auto ta = TensorAccessor(t_args, get_arg_val<uint32_t>(2), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(3);
    const uint32_t nd = get_arg_val<uint32_t>(4);
    const uint32_t rt0 = get_arg_val<uint32_t>(5);

    // ---- every read of the core (DRAM operands, zero fills) behind one barrier
    if constexpr (PHASE == 1) {
        cb_reserve_back(CB_S, 3 * NRT);
        const uint32_t sb = get_write_ptr(CB_S);
        for (uint32_t j = 0; j < 3 * NRT; ++j) {
            noc_async_read(ta.get_noc_addr(j), sb + j * T4, T4);
        }
    }
    if constexpr (PHASE == 0) {
        cb_reserve_back(CB_K, 4 * DPC);
        cb_reserve_back(CB_W, DPC);
        const uint32_t kb = get_write_ptr(CB_K), wb = get_write_ptr(CB_W);
        for (uint32_t dd = 0; dd < nd; ++dd) {
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(kva.get_noc_addr(i * DT + d0 + dd), kb + (dd * 4 + i) * T2, T2);
            }
            noc_async_read(ta.get_noc_addr(d0 + dd), wb + dd * T4, T4);
        }
    } else {
        cb_reserve_back(CB_V, DPC);
        const uint32_t vb = get_write_ptr(CB_V);
        for (uint32_t dd = 0; dd < nd; ++dd) {
            noc_async_read(kva.get_noc_addr(640 + d0 + dd), vb + dd * T2, T2);
        }
    }
    cb_reserve_back(CB_X, R * DPC);
    const uint32_t xb = get_write_ptr(CB_X);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t rt = rt0 + r;
        const uint32_t tv = (T - 8 * rt) < 8 ? (T - 8 * rt) : 8;  // valid tokens in this compact tile
        for (uint32_t dd = 0; dd < nd; ++dd) {
            const uint32_t tile = xb + (r * nd + dd) * T4;
            for (uint32_t tp = 0; tp < tv; ++tp) {
                const uint64_t src = xa.get_noc_addr((8 * rt + tp) * DT + d0 + dd);
                noc_async_read(src, tile + frow(4 * tp, 0), 256);
                noc_async_read(src + 1024, tile + frow(4 * tp, 1), 256);
            }
            zero_rows(tile, 4 * tv);
        }
    }

    // ---- selection constants: zeroed in the same round trip, then the ones written
    cb_reserve_back(CB_SEL, 5 * R);
    const uint32_t selb = get_write_ptr(CB_SEL);
    zero_l1(selb, 5 * R * T2);
    noc_async_read_barrier();
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t q = 0; q < 32; ++q) {
            const uint32_t s = 8 * (rt0 + r) + q / 4;  // token of compact row q
            if (s < T) {
                const uint32_t sel = selb + (r * 5 + (q % 4)) * T2, rep = selb + (r * 5 + 4) * T2;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sel + b16_off(q, s)) = 0x3F80;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rep + b16_off(q, s)) = 0x3F80;
            }
        }
    }
    cb_push_back(CB_SEL, 5 * R);
    if constexpr (PHASE == 1) {
        cb_push_back(CB_S, 3 * NRT);
        cb_push_back(CB_V, DPC);
    } else {
        cb_push_back(CB_K, 4 * DPC);
        cb_push_back(CB_W, DPC);
    }
    cb_push_back(CB_X, R * DPC);
}
