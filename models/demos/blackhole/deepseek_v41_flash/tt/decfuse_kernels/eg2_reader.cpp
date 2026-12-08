// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE (tt/fused_engram_gate.py). The ttsim bench kernel of case engram_gate (variant ok),
// clang-formatted (the case copy is the same text).
//
// Fused Engram gate v2 (compact layout), reader. Core c of NC owns tile columns d in [c*DPC, (c+1)*DPC) of D = 5120.
// Compact tile (rt, d): row r = 4 t' + i holds stream i of token t = 8 rt + t' (8 tokens x 4 streams per tile; NRT =
// ceil(T / 8) tiles per column); rows of tokens >= T are 0.
//   X_c(rt, d): x tile (t, d) face 0 / face 1 rows 0..3 (the 4 streams, 2 x 256 B contiguous, 64 B aligned) -> compact
//               face rows 4t'..4t'+3: 2 DRAM reads per token (round 1: 8 x 64 B per token and column, twice)
//   K_i(d) = kv tile (i*160 + d), V(d) = kv tile (640 + d) as stored (rows = tokens): re-laid by compute with selection
//               matmuls (exact), W_c(d) = page d of the [1,1,32,D] constant w_cmp (row r = w'[r % 4])
// Constants built here: SEL (bf16, 5 per rt: Sel_i,rt[r, s] = 1 iff r % 4 == i, s == 8 rt + r / 4 < T; Rep_rt = sum_i),
// E (fp32, 2 NRT tiles: O_rt = ones in column rt (row sums, then transposed to row rt), E_rt = ones in row rt (the
// root's sum of the Z' rows into row rt)).
// After phase 1: the root (core 0) waits for SEM_PART == NC and hands Z' to compute; every core waits for SEM_GATE and
// copies row rt of the multicast gate rows (CB_GST) into row 0 of gate tile rt (CB_G, rows 1..31 zero).
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3-5 (compute only), 6+ TensorAccessorArgs of x, kv, w_cmp
// Runtime args:      0 x addr, 1 kv addr, 2 w_cmp addr, 3 d0, 4 is_root
// EG_BROKEN_NOPUSH:  the first key tiles are never pushed: compute waits forever (S3 hang check).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_X = 0, CB_K = 1, CB_W = 2, CB_V = 3, CB_SEL = 4, CB_E = 5, CB_ZP = 10, CB_GST = 12, CB_G = 13;
constexpr uint32_t SEM_PART = 0, SEM_GATE = 1;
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
// byte offset of row r, face column fc, of an fp32 tile (bf16: half of it)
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
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t NB = (2 * NC + 31) / 32;
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto kv_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    static_assert(T >= 1 && T <= 32, "tokens fit one tile row of kv");
    const auto xa = TensorAccessor(x_args, get_arg_val<uint32_t>(0), T4);
    const auto kva = TensorAccessor(kv_args, get_arg_val<uint32_t>(1), T2);
    const auto wa = TensorAccessor(w_args, get_arg_val<uint32_t>(2), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(3);
    const bool is_root = get_arg_val<uint32_t>(4) != 0;

    // ---- constants: selection tiles, row-sum tiles (zeroed by copying one zeroed 2 KiB tile: 1 read per 2 KiB)
    cb_reserve_back(CB_SEL, 5 * NRT);
    cb_reserve_back(CB_E, 2 * NRT);
    const uint32_t selb = get_write_ptr(CB_SEL), eb = get_write_ptr(CB_E);
    zero_l1(selb, T2);
    noc_async_read_barrier();
    const uint64_t zsrc = get_noc_addr(selb);
    for (uint32_t k = 1; k < 5 * NRT; ++k) {
        noc_async_read(zsrc, selb + k * T2, T2);
    }
    for (uint32_t k = 0; k < 4 * NRT; ++k) {
        noc_async_read(zsrc, eb + k * T2, T2);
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
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb + rt * T4);
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb + (NRT + rt) * T4);
        for (uint32_t c = 0; c < 16; ++c) {
            o[c * 16 + rt] = 0x3F800000;        // O_rt: face 0 column rt (rows 0..15)
            o[512 + c * 16 + rt] = 0x3F800000;  // face 2 column rt (rows 16..31)
            e[rt * 16 + c] = 0x3F800000;        // E_rt: face 0 row rt
            e[256 + rt * 16 + c] = 0x3F800000;  // face 1 row rt
        }
    }
    cb_push_back(CB_SEL, 5 * NRT);
    cb_push_back(CB_E, 2 * NRT);

    // ---- phase 1 inputs, rt outer, d inner (compute reduces the DPC columns of one rt at once, overlapping
    // the reads);
    // K_i, V and W are read once, in the rt = 0 pass, into resident pages (index d)
    bool first = true;
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        const uint32_t tv = (T - 8 * rt) < 8 ? (T - 8 * rt) : 8;  // valid tokens in this compact tile
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            const uint32_t d = d0 + dd;
            if (rt == 0) {
                cb_reserve_back(CB_K, 4);
                cb_reserve_back(CB_V, 1);
                cb_reserve_back(CB_W, 1);
                const uint32_t kb = get_write_ptr(CB_K);
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_read(kva.get_noc_addr(i * DT + d), kb + i * T2, T2);
                }
                noc_async_read(kva.get_noc_addr(640 + d), get_write_ptr(CB_V), T2);
                noc_async_read(wa.get_noc_addr(d), get_write_ptr(CB_W), T4);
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
#ifdef EG_BROKEN_NOPUSH
                if (!first) {
                    cb_push_back(CB_K, 4);
                }
#else
                cb_push_back(CB_K, 4);
#endif
                first = false;
                cb_push_back(CB_V, 1);
                cb_push_back(CB_W, 1);
            }
            cb_push_back(CB_X, 1);
        }
    }

    // ---- gate tiles zeroed (row 0 is filled below); root: Z' rows no core writes (last block,
    // rows >= 2 NC % 32) zeroed
    cb_reserve_back(CB_G, NRT);
    const uint32_t gb = get_write_ptr(CB_G);
    zero_l1(
        gb, NRT * T4);  // (zsrc holds selection ones by now; MEM_ZEROS here, off the critical path: the root's gate)
    if constexpr ((2 * NC) % 32 != 0) {
        if (is_root) {
            const uint32_t zp = get_write_ptr(CB_ZP);
            for (uint32_t t = 0; t < 3 * NRT; ++t) {
                zero_rows(zp + (t * NB + NB - 1) * T4, (2 * NC) % 32);
            }
        }
    }
    noc_async_read_barrier();
    // ---- root: every core's partial rows have landed in Z'
    if (is_root) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PART)), NC);
        cb_reserve_back(CB_ZP, 3 * NRT * NB);
        cb_push_back(CB_ZP, 3 * NRT * NB);
    }
    // ---- every core: the gate rows (row rt = gate of compact tile rt) -> row 0 of gate tile rt
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATE)), 1);
    const uint32_t gst = get_write_ptr(CB_GST);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        noc_async_read(get_noc_addr(gst + frow(rt, 0)), gb + rt * T4, 64);
        noc_async_read(get_noc_addr(gst + frow(rt, 1)), gb + rt * T4 + 1024, 64);
    }
    noc_async_read_barrier();
    cb_push_back(CB_G, NRT);
}
