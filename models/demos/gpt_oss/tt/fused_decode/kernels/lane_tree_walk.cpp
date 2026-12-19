// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_LANE_TREE, dflash/batched.py _lane_tree_walk) after the lane verify's draws (lane_sample.cpp LANE_TREE):
// per tree user (LT_FLAG on pos_ba[8 u]) the accepted path, walked from slot 0 by token (the node's draw equal to a
// child's token: down to that child; else the draw ends the round), rewritten in the chain's format so that the
// acceptance (_next_inputs), the device lookup and the host read it as a chain: d rows 1 .. k = the path's tokens, d
// row k + 1 != the final draw, v rows 0 .. k - 1 = the path's tokens, v row k = the final draw. Move records for
// lane_kv_move.cpp ([1, 16 U] INT32, user u's 16 words [n, (src, dst) x n, ..]: path slot s at depth j moves from
// position start + s to start + j; n = 0 for a chain user). One core.
//
// common runtime args: [pos_ba, d_tok, v_tok, mv]
// compile-time args: [U, ROWS, cb, accessors (pos_ba, d_tok, v_tok, mv)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "lane_tree.hpp"

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS = get_compile_time_arg_val(1);
    constexpr uint32_t cb = get_compile_time_arg_val(2);
    constexpr auto a_pb = TensorAccessorArgs<3>();
    constexpr auto a_d = TensorAccessorArgs<a_pb.next_compile_time_args_offset()>();
    constexpr auto a_v = TensorAccessorArgs<a_d.next_compile_time_args_offset()>();
    constexpr auto a_mv = TensorAccessorArgs<a_v.next_compile_time_args_offset()>();
    constexpr uint32_t ft = 4096, NRT = ROWS / 32, PB = (ROWS * 4 + 63) / 64 * 64, MB = (U * 64 + 63) / 64 * 64;
    static_assert(ROWS == 8 * U && ROWS % 32 == 0, "8-row blocks, whole row tiles");
    const auto s_pb = TensorAccessor(a_pb, get_common_arg_val<uint32_t>(0), ROWS * 4);
    const auto s_d = TensorAccessor(a_d, get_common_arg_val<uint32_t>(1), ft);
    const auto s_v = TensorAccessor(a_v, get_common_arg_val<uint32_t>(2), ft);
    const auto s_mv = TensorAccessor(a_mv, get_common_arg_val<uint32_t>(3), U * 64);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    // L1: [pos_ba | mv | d tiles | v tiles]
    const uint32_t pbb = base, mvb = pbb + PB, db = mvb + MB, vb = db + NRT * ft;
    noc_async_read(s_pb.get_noc_addr(0), pbb, ROWS * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* PB_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pbb);
    volatile tt_l1_ptr int32_t* MV = reinterpret_cast<volatile tt_l1_ptr int32_t*>(mvb);
    bool any = false;
    for (uint32_t u = 0; u < U; ++u) {
        any = any || (PB_[8 * u] & LT_FLAG) != 0;
        for (uint32_t w = 0; w < 16; ++w) {
            MV[16 * u + w] = 0;
        }
    }
    if (any) {
        for (uint32_t t = 0; t < NRT; ++t) {
            noc_async_read_tile(t, s_d, db + t * ft);
            noc_async_read_tile(t, s_v, vb + t * ft);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr float* D = reinterpret_cast<volatile tt_l1_ptr float*>(db);
        volatile tt_l1_ptr float* V = reinterpret_cast<volatile tt_l1_ptr float*>(vb);
        auto at = [](uint32_t x) -> uint32_t { return (x / 32) * 1024 + ((x % 32) / 16) * 512 + (x % 16) * 16; };
        for (uint32_t u = 0; u < U; ++u) {
            if ((PB_[8 * u] & LT_FLAG) == 0) {
                continue;
            }
            const uint32_t start = PB_[8 * u] & ~LT_FLAG;
            float dt[8], vt[8];
            for (uint32_t s = 0; s < 8; ++s) {
                dt[s] = D[at(s * U + u)];
                vt[s] = V[at(s * U + u)];
            }
            uint32_t path[4], k = 0, node = 0;
            float fin = vt[0];
            for (;;) {
                fin = vt[node];
                uint32_t nxt = 0xFF;
                if (LT_C1[node] != 0xFF && dt[LT_C1[node]] == fin) {
                    nxt = LT_C1[node];
                } else if (LT_C2[node] != 0xFF && dt[LT_C2[node]] == fin) {
                    nxt = LT_C2[node];
                }
                if (nxt == 0xFF || k == 3) {
                    break;
                }
                path[k++] = nxt;
                node = nxt;
            }
            for (uint32_t j = 0; j < k; ++j) {
                D[at((j + 1) * U + u)] = dt[path[j]];
                V[at(j * U + u)] = dt[path[j]];
            }
            V[at(k * U + u)] = fin;
            const uint32_t f = static_cast<uint32_t>(fin);
            D[at((k + 1) * U + u)] = static_cast<float>((f + 1) % 200000u);
            uint32_t n = 0;
            for (uint32_t j = 0; j < k; ++j) {
                if (path[j] != j + 1) {
                    MV[16 * u + 1 + 2 * n] = static_cast<int32_t>(start + path[j]);
                    MV[16 * u + 2 + 2 * n] = static_cast<int32_t>(start + j + 1);
                    ++n;
                }
            }
            MV[16 * u] = static_cast<int32_t>(n);
        }
        for (uint32_t t = 0; t < NRT; ++t) {
            noc_async_write_tile(t, s_d, db + t * ft);
            noc_async_write_tile(t, s_v, vb + t * ft);
        }
    }
    noc_async_write(mvb, s_mv.get_noc_addr(0), U * 64);
    noc_async_write_barrier();
}
