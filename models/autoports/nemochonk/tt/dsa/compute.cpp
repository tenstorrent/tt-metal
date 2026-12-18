// SPDX-License-Identifier: Apache-2.0
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tilize.h"
#include "common.hpp"

namespace dsa {
ALWI void configure(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
}

template <uint32_t In, uint32_t Out, uint32_t Tiles>
ALWI void tilize_row() {
    configure(In, In, Out);
    tilize_init(In, Tiles, Out);
    cb_wait_front(In, Tiles);
    cb_reserve_back(Out, Tiles);
    tilize_block(In, Tiles, Out);
    tilize_uninit(In, Out);
    cb_push_back(Out, Tiles);
    cb_pop_front(In, Tiles);
}

template <uint32_t Out, uint32_t Tiles = 1>
ALWI void publish() {
    tile_regs_commit();
    cb_reserve_back(Out, Tiles);
    tile_regs_wait();
    for (uint32_t i = 0; i < Tiles; ++i) {
        pack_tile(i, Out);
    }
    tile_regs_release();
    cb_push_back(Out, Tiles);
}

template <uint32_t In, uint32_t Out, PoolType Op>
ALWI void statistic() {
    configure(In, ONES, Out);
    tile_regs_acquire();
    reduce_init<Op, ReduceDim::REDUCE_SCALAR>(In, ONES, Out);
    for (uint32_t t = 0; t < 2; ++t) {
        reduce_tile<Op, ReduceDim::REDUCE_SCALAR>(In, ONES, t, 0, 0);
    }
    reduce_uninit(In);
    if constexpr (Op == PoolType::SUM) {
        recip_tile_init();
        recip_tile(0);
    }
    publish<Out>();
    cb_wait_front(Out, 1);
}

ALWI void normalize() {
    cb_wait_front(LOGITS, 2);
    statistic<LOGITS, MAXIMUM, PoolType::MAX>();
    configure(LOGITS, MAXIMUM, EXP);
    tile_regs_acquire();
    sub_bcast_scalar_init(LOGITS, MAXIMUM);
    sub_tiles_bcast_scalar(LOGITS, MAXIMUM, 0, 0, 0);
    sub_tiles_bcast_scalar(LOGITS, MAXIMUM, 1, 0, 1);
    exp_tile_init();
    exp_tile(0);
    exp_tile(1);
    publish<EXP, 2>();
    cb_pop_front(LOGITS, 2);
    cb_pop_front(MAXIMUM, 1);
    cb_wait_front(EXP, 2);
    statistic<EXP, INV_SUM, PoolType::SUM>();
    configure(EXP, INV_SUM, PROBS);
    tile_regs_acquire();
    mul_bcast_scalar_init(EXP, INV_SUM);
    mul_tiles_bcast_scalar(EXP, INV_SUM, 0, 0, 0);
    mul_tiles_bcast_scalar(EXP, INV_SUM, 1, 0, 1);
    publish<PROBS, 2>();
    cb_pop_front(EXP, 2);
    cb_pop_front(INV_SUM, 1);
}
}  // namespace dsa

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(Q_RM, Q);
    const auto id = get_arg_val<uint32_t>(0);
    if (id < 4) {
        cb_wait_front(ONES, 1);
    }
    if (4 <= id && id < 12) {
        cb_wait_front(COMBINE, 1);
    }
    for (uint32_t b = 0; b < batch; ++b) {
        tilize_row<Q_RM, Q, 8>();
        tilize_row<KV_RM, KV, 16>();
        cb_wait_front(Q, 8);
        cb_wait_front(KV, 16);
        configure(KV, Q, SCORES);
        tile_regs_acquire();
        matmul_init(Q, KV, 1);
        for (uint32_t k = 0; k < 8; ++k) {
            matmul_tiles(Q, KV, k, k, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3d800000);  // 1 / sqrt(256)
        publish<SCORES>();
        cb_pop_front(Q, 8);
        if (id < 4) {
            normalize();
        }
        cb_wait_front(P, 1);
        configure(KV, P, PV);
        matmul_init(P, KV);
        for (uint32_t col = 0; col < 8; col += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                matmul_tiles(P, KV, 0, 8 + col + j, j);
            }
            publish<PV, 4>();
        }
        cb_pop_front(P, 1);
        cb_pop_front(KV, 16);
        if (4 <= id && id < 12) {
            cb_wait_front(PARTIALS, 8);
            configure(PARTIALS, COMBINE, OUT);
            tile_regs_acquire();
            matmul_init(COMBINE, PARTIALS);
            for (uint32_t k = 0; k < 8; ++k) {
                matmul_tiles(COMBINE, PARTIALS, 0, k, 0);
            }
            publish<OUT>();
            cb_pop_front(PARTIALS, 8);
        }
    }
}
