// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_KEY_CHAIN (tt/fused_key_chain.py). The ttsim bench kernel of case key_chain (variants ok and
// ok_x = KC_EXACT), clang-formatted (the case copy is the same text).
//
// Fused index-key chain (linear 512 -> 128 + typecast + rms_norm + RoPE rows), reader. 4 cores, core j = key tile
// column j (32 of the 128 dims): lat_pre's 16 tiles (the block's T rows), wk column j (16 tiles), k_norm tile j (row
// 0), iCg / iSg tile j, P tile (j, j) on j >= 2 (the pair swap acts on dims 64..127; pairs never straddle a tile).
// Constant tiles: CB_E page 0 = O (ones in column 0: partial row sums), page 1 = E2 (row 0 = 1/128 for the exchange
// sum, rows 1..15 pick up only the eps row so every rsqrt input is finite).
// Compile-time args: 0 T, 1 NC (4), 2 fp32 bits of 1/128, 3 (writer only), 4+ TensorAccessorArgs of lat_pre, wk,
//                    k_norm, iCg, iSg, P
// Runtime args:      0 lat_pre, 1 wk, 2 k_norm, 3 iCg, 4 iSg, 5 P addresses, 6 j
// KC_BROKEN_NOPUSH: core 0 never pushes its last wk tile.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_L = 0, CB_W = 1, CB_E = 4, CB_GAM = 7, CB_C = 9, CB_S = 10, CB_P = 11;
constexpr uint32_t T4 = 4096, T2 = 2048, KT = 16, NT = 4;

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        const uint32_t k = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, addr, k);
        addr += k;
        bytes -= k;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t INV_W = get_compile_time_arg_val(2);
    constexpr auto l_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto la = TensorAccessor(l_args, get_arg_val<uint32_t>(0), T2);
    const auto wa = TensorAccessor(w_args, get_arg_val<uint32_t>(1), T2);
    const auto ga = TensorAccessor(g_args, get_arg_val<uint32_t>(2), T2);
    const auto ca = TensorAccessor(c_args, get_arg_val<uint32_t>(3), T2);
    const auto sa = TensorAccessor(s_args, get_arg_val<uint32_t>(4), T2);
    const auto pa = TensorAccessor(p_args, get_arg_val<uint32_t>(5), T2);
    const uint32_t j = get_arg_val<uint32_t>(6);

    // ---- the linear's operands first (lat_pre: one tile row of 16 tiles; wk [512, 128]: page kt * 4 + j)
    cb_reserve_back(CB_L, KT);
    cb_reserve_back(CB_W, KT);
    const uint32_t lb = get_write_ptr(CB_L), wb = get_write_ptr(CB_W);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        noc_async_read(la.get_noc_addr(kt), lb + kt * T2, T2);
        noc_async_read(wa.get_noc_addr(kt * NT + j), wb + kt * T2, T2);
    }
    noc_async_read_barrier();
    cb_push_back(CB_L, KT);
#ifdef KC_BROKEN_NOPUSH
    cb_push_back(CB_W, j == 0 ? KT - 1 : KT);
#else
    cb_push_back(CB_W, KT);
#endif

    // ---- the rest
    cb_reserve_back(CB_GAM, 1);
    cb_reserve_back(CB_C, 1);
    cb_reserve_back(CB_S, 1);
    noc_async_read(ga.get_noc_addr(j), get_write_ptr(CB_GAM), T2);
    noc_async_read(ca.get_noc_addr(j), get_write_ptr(CB_C), T2);
    noc_async_read(sa.get_noc_addr(j), get_write_ptr(CB_S), T2);
    if (j >= 2) {
        cb_reserve_back(CB_P, 1);
        noc_async_read(pa.get_noc_addr(j * NT + j), get_write_ptr(CB_P), T2);
    }
    cb_reserve_back(CB_E, 2);
    const uint32_t eb = get_write_ptr(CB_E);
    zero_l1(eb, 2 * T4);
    noc_async_read_barrier();
    {
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
        for (uint32_t r = 0; r < 16; ++r) {
            e[r * 16] = 0x3F800000;  // O: column 0 = 1
            e[512 + r * 16] = 0x3F800000;
        }
        for (uint32_t c = 0; c < 16; ++c) {
            e[1024 + c] = INV_W;  // E2 row 0
            e[1024 + 256 + c] = INV_W;
        }
        for (uint32_t r = 1; r < 16; ++r) {
            e[1024 + 256 + r * 16] = INV_W;  // E2 rows 1..15: column 16 (the eps row of Z') only
        }
    }
    cb_push_back(CB_E, 2);
    cb_push_back(CB_GAM, 1);
    cb_push_back(CB_C, 1);
    cb_push_back(CB_S, 1);
    if (j >= 2) {
        cb_push_back(CB_P, 1);
    }
}
