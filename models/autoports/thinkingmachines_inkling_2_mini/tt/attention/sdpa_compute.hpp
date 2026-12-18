// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "softmax.hpp"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

namespace ink::attn {
template <unsigned A, unsigned B, unsigned Out, unsigned K, bool Transpose>
inline void matmul_four(unsigned start = 0) {
    DataflowBuffer b(B), out(Out);
    matmul_block_init(A, B, Transpose, 4, 1, K);
    reconfig_data_format(B, A);
    pack_reconfig_data_format(Out);
    b.wait_front(K * 4);
    out.reserve_back(4);
    tile_regs_acquire();
    for (unsigned k = 0; k < K; ++k) {
        matmul_block(A, B, start + k, k * 4, 0, Transpose, 4, 1, K);
    }
    tile_regs_commit();
    b.pop_front(K * 4);
    tile_regs_wait();
    for (unsigned j = 0; j < 4; ++j) {
        pack_tile(j, Out);
    }
    tile_regs_release();
    out.push_back(4);
}

inline void sdpa_compute(unsigned worker, unsigned batch, bool full) {
    if (worker >= 64) {
        if (worker < 70) {
            DataflowBuffer gathered(30), out(31);
            gathered.wait_front(7);
            out.reserve_back(4);
            auto src = gathered.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            combine(
                *reinterpret_cast<Combination*>(src),
                reinterpret_cast<uint16_t*>(out.get_write_ptr() << 4),
                worker - 64,
                batch);
#endif
            out.push_back(4);
            gathered.pop_front(7);
        }
        return;
    }
    DataflowBuffer meta(20), query(18), scores(24), p(25), pv(27), partial(28);
    meta.wait_front(9);
    unsigned pos = read_tile_value(20, 0, (worker % 32) / (32 / batch));
    Schedule plan(pos, worker, batch, full);
    partial.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<PartialSet*>(partial.get_write_ptr() << 4);
    clear_partial(state);
#endif
    if (plan.count) {
        query.wait_front(5);
        for (unsigned i = 0; i < plan.count; ++i) {
            matmul_four<18, 21, 24, 4, true>();
            if (plan.relative(i)) {
                matmul_four<18, 23, 24, 1, true>(4);
            } else {
                // The score ring always advances by eight tiles, including pages with zero bias.
                scores.reserve_back(4);
                scores.push_back(4);
            }
            scores.wait_front(8);
            auto score_addr = scores.get_tile_address(0);
            p.reserve_back(4);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            unsigned page = plan.page(i) * 128;
            unsigned begin = page < plan.first ? plan.first - page : 0;
            unsigned end = (pos - page) < 128 ? (pos - page) + 1 : 128;
            probabilities(
                state,
                reinterpret_cast<float*>(score_addr),
                reinterpret_cast<uint16_t*>(p.get_write_ptr() << 4),
                begin,
                end,
                plan.relative(i));
#endif
            p.push_back(4);
            scores.pop_front(8);
            p.wait_front(4);
            matmul_four<25, 22, 27, 4, false>();
            p.pop_front(4);
            pv.wait_front(4);
            auto pv_addr = pv.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            accumulate(state, reinterpret_cast<const float*>(pv_addr));
#endif
            pv.pop_front(4);
        }
        query.pop_front(5);
    }
    partial.push_back(1);
    meta.pop_front(9);
}
}  // namespace ink::attn
