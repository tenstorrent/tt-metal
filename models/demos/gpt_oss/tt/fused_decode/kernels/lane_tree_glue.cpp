// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_LANE_TREE, dflash/batched.py _lane_tree_glue) after the drafter's draws (lane_sample.cpp TREE_DRAFT: [ROWS,
// 32] FP32, column 0 the chain draws, columns 1 / 2 the siblings and the gate): per user u the tree gate (the draft
// gate bit, all siblings drawn, no lookup draft in rows 1 .. 7, every slot's K / V position allocated: start + 7 <=
// kcap < 1e6) and, for a tree user, slots 4 .. 7 = [a3', a2', b, b2] (lane_tree.hpp) in place of the chain's drafts
// 4 .. 7. Writes the drafts ([ROWS, 1] FP32, column 0), every row's logical position (vpos: start + depth for a tree
// user's slot, else its position; [1, ROWS] UINT32 as pos_rows) and the block attention's user-major positions with
// LT_FLAG on a tree user's first word ([ROWS] INT32 as pos[B]). One core.
//
// common runtime args: [dsamp, look, kcap, pos_rows, pos_um, out, vpos, pos_ba]
// compile-time args: [U, ROWS, cb, accessors (the 8 tensors)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "lane_tree.hpp"

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS = get_compile_time_arg_val(1);
    constexpr uint32_t cb = get_compile_time_arg_val(2);
    constexpr auto a_ds = TensorAccessorArgs<3>();
    constexpr auto a_lk = TensorAccessorArgs<a_ds.next_compile_time_args_offset()>();
    constexpr auto a_kc = TensorAccessorArgs<a_lk.next_compile_time_args_offset()>();
    constexpr auto a_pr = TensorAccessorArgs<a_kc.next_compile_time_args_offset()>();
    constexpr auto a_pu = TensorAccessorArgs<a_pr.next_compile_time_args_offset()>();
    constexpr auto a_o = TensorAccessorArgs<a_pu.next_compile_time_args_offset()>();
    constexpr auto a_vp = TensorAccessorArgs<a_o.next_compile_time_args_offset()>();
    constexpr auto a_pb = TensorAccessorArgs<a_vp.next_compile_time_args_offset()>();
    constexpr uint32_t ft = 4096, NRT = ROWS / 32, PB = (ROWS * 4 + 63) / 64 * 64;
    static_assert(ROWS == 8 * U && ROWS % 32 == 0, "8-row blocks, whole row tiles");
    const auto s_ds = TensorAccessor(a_ds, get_common_arg_val<uint32_t>(0), ft);
    const auto s_lk = TensorAccessor(a_lk, get_common_arg_val<uint32_t>(1), ft);
    const auto s_kc = TensorAccessor(a_kc, get_common_arg_val<uint32_t>(2), ft);
    const auto s_pr = TensorAccessor(a_pr, get_common_arg_val<uint32_t>(3), ROWS * 4);
    const auto s_pu = TensorAccessor(a_pu, get_common_arg_val<uint32_t>(4), ROWS * 4);
    const auto s_o = TensorAccessor(a_o, get_common_arg_val<uint32_t>(5), ft);
    const auto s_vp = TensorAccessor(a_vp, get_common_arg_val<uint32_t>(6), ROWS * 4);
    const auto s_pb = TensorAccessor(a_pb, get_common_arg_val<uint32_t>(7), ROWS * 4);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    // L1: [dsamp tiles | look tiles | kcap tile | pos_rows | pos_um]
    const uint32_t db = base, lb = db + NRT * ft, kb = lb + NRT * ft, prb = kb + ft, pub = prb + PB;
    for (uint32_t t = 0; t < NRT; ++t) {
        noc_async_read_tile(t, s_ds, db + t * ft);
        noc_async_read_tile(t, s_lk, lb + t * ft);
    }
    noc_async_read_tile(0, s_kc, kb);
    noc_async_read(s_pr.get_noc_addr(0), prb, ROWS * 4);
    noc_async_read(s_pu.get_noc_addr(0), pub, ROWS * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr float* D = reinterpret_cast<volatile tt_l1_ptr float*>(db);
    volatile tt_l1_ptr uint32_t* LK = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb);
    volatile tt_l1_ptr float* KC = reinterpret_cast<volatile tt_l1_ptr float*>(kb);
    volatile tt_l1_ptr uint32_t* PR = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prb);
    volatile tt_l1_ptr uint32_t* PU = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pub);
    // element (row x, column c < 16) of a [ROWS, *] FP32 tile tensor
    auto at = [](uint32_t x, uint32_t c) -> uint32_t {
        return (x / 32) * 1024 + ((x % 32) / 16) * 512 + (x % 16) * 16 + c;
    };
    for (uint32_t u = 0; u < U; ++u) {
        bool tree = D[at(U + u, 2)] == 1.0f;
        for (uint32_t s = 1; s <= 3; ++s) {
            tree = tree && D[at(s * U + u, 1)] >= 0.0f;
        }
        for (uint32_t s = 1; s < 8; ++s) {
            const uint32_t b = LK[at(s * U + u, 0)];
            tree = tree && (b >> 31) != 0 && (b & 0x7FFFFFFFu) != 0;  // (look < 0: the drafter's token)
        }
        const uint32_t start = PR[u];
        const float kc = KC[(u / 16) * 256 + (u % 16)];
        tree = tree && kc < 1.0e6f && static_cast<float>(start + 7) <= kc;
        if (tree) {
            const float a3p = D[at(3 * U + u, 1)], a2p = D[at(2 * U + u, 1)], b = D[at(U + u, 1)],
                        b2 = D[at(2 * U + u, 2)];
            D[at(4 * U + u, 0)] = a3p;
            D[at(5 * U + u, 0)] = a2p;
            D[at(6 * U + u, 0)] = b;
            D[at(7 * U + u, 0)] = b2;
            for (uint32_t s = 0; s < 8; ++s) {
                PR[s * U + u] -= s - LT_DEPTH[s];
            }
            PU[8 * u] |= LT_FLAG;
        }
    }
    for (uint32_t x = 0; x < ROWS; ++x) {  // (the [ROWS, 1] output: column 0 only, the padding zero)
        D[at(x, 1)] = 0.0f;
        D[at(x, 2)] = 0.0f;
    }
    for (uint32_t t = 0; t < NRT; ++t) {
        noc_async_write_tile(t, s_o, db + t * ft);
    }
    noc_async_write(prb, s_vp.get_noc_addr(0), ROWS * 4);
    noc_async_write(pub, s_pb.get_noc_addr(0), ROWS * 4);
    noc_async_write_barrier();
}
