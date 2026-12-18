// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

namespace index_norm {
template <uint32_t Base, uint32_t Tiles, uint32_t Output = Base + 8>
struct LayerNorm {
    static_assert(Tiles == 1 || Tiles == 3);
    static constexpr uint32_t one = Base, gamma = Base + 1, beta = Base + 2, x = Base + 3;
    static constexpr uint32_t mean = Base + 4, centered = Base + 5, sq = Base + 6, inv = Base + 7, y = Output;

    template <uint32_t A, uint32_t B, uint32_t Out>
    static inline void configure() {
        reconfig_data_format(A, B);
        pack_reconfig_data_format(Out);
    }
    template <uint32_t Out, uint32_t N>
    static inline void publish() {
        tile_regs_commit();
        cb_reserve_back(Out, N);
        tile_regs_wait();
        for (uint32_t t = 0; t < N; ++t) {
            pack_tile(t, Out);
        }
        tile_regs_release();
        cb_push_back(Out, N);
    }

    template <uint32_t In, uint32_t Out, bool variance>
    static inline void moment() {
        configure<In, one, Out>();
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(In, one, Out);
        for (uint32_t t = 0; t < Tiles; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(In, one, t, 0, t);
        }
        reduce_uninit(In);
        if constexpr (Tiles == 3) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, Tiles == 3 ? 0x39aaaaab : 0x3a800000);
        if constexpr (variance) {
            add_unary_tile(0, 0x358637bd);
            rsqrt_tile_init();
            rsqrt_tile(0);
        }
        publish<Out, 1>();
        cb_wait_front(Out, 1);
    }

    static inline void parameters() {
        cb_wait_front(one, 1);
        cb_wait_front(gamma, Tiles);
        cb_wait_front(beta, Tiles);
    }

    static inline void row() {
        cb_wait_front(x, Tiles);
        moment<x, mean, false>();
        configure<x, mean, centered>();
        tile_regs_acquire();
        sub_bcast_scalar_init(x, mean);
        for (uint32_t t = 0; t < Tiles; ++t) {
            sub_tiles_bcast_scalar(x, mean, t, 0, t);
        }
        publish<centered, Tiles>();
        cb_pop_front(mean, 1);
        cb_pop_front(x, Tiles);
        cb_wait_front(centered, Tiles);
        configure<centered, centered, sq>();
        tile_regs_acquire();
        mul_init(centered, centered);
        for (uint32_t t = 0; t < Tiles; ++t) {
            mul_tiles(centered, centered, t, t, t);
        }
        publish<sq, Tiles>();
        cb_wait_front(sq, Tiles);
        moment<sq, inv, true>();
        cb_pop_front(sq, Tiles);
        configure<centered, inv, y>();
        tile_regs_acquire();
        mul_bcast_scalar_init(centered, inv);
        for (uint32_t t = 0; t < Tiles; ++t) {
            mul_tiles_bcast_scalar(centered, inv, t, 0, t);
        }
        reconfig_data_format_srca(gamma);
        for (uint32_t t = 0; t < Tiles; ++t) {
            copy_init(gamma);
            copy_tile(gamma, t, Tiles);
            mul_binary_tile_init();
            mul_binary_tile(t, Tiles, t);
            copy_init(beta);
            copy_tile(beta, t, Tiles);
            add_binary_tile_init();
            add_binary_tile(t, Tiles, t);
        }
        publish<y, Tiles>();
        cb_pop_front(inv, 1);
        cb_pop_front(centered, Tiles);
    }
};
}  // namespace index_norm
