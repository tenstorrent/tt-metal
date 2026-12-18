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
#include "cache_compute.hpp"
#ifdef DSA_BATCH_NORM
#include "prefill/norm.hpp"
#endif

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

#ifdef TRISC_MATH
inline sfpi::vFloat weight(uint32_t bits) { return sfpi::vFloat(__builtin_bit_cast(float, bits)); }
inline void weighted_relu(uint32_t w01, uint32_t w23) {
    // Each adjacent register pair covers four rows of one 16-column
    // face, with even columns in the first and odd columns in the second.
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 2; ++i) {
        auto v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[0]), 0.0f) * weight(w01 << 16);
        v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[2]), 0.0f) * weight(w01 & 0xffff0000) + v;
        v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[4]), 0.0f) * weight(w23 << 16) + v;
        sfpi::dst_reg[0] = sfpi::max(sfpi::vFloat(sfpi::dst_reg[6]), 0.0f) * weight(w23 & 0xffff0000) + v;
        sfpi::dst_reg++;
    }
}
#endif

ALWI void index_scores() {
    uint32_t tiles = 0;
    UNPACK(tiles = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(tiles = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(tiles = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (tiles == 0) {
        return;
    }
    MATH(const auto lo = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(const auto hi = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    tilize_row<IQ_RM, IQ, 4>();
    cb_wait_front(IQ, 4);
    uint32_t i = 0;
#ifdef PAIR_SCORES
    // The eight Q tiles are idle until the complete index pass finishes.
    for (; i + 1 < tiles; i += 2) {
        configure(IK_RM, IK_RM, Q);
        tilize_init(IK_RM, 4, Q);
        cb_reserve_back(Q, 8);
        for (uint32_t j = 0; j < 2; ++j) {
            cb_wait_front(IK_RM, 4);
            tilize_block(IK_RM, 4, Q, 0, j * 4);
            cb_pop_front(IK_RM, 4);
        }
        tilize_uninit(IK_RM, Q);
        cb_push_back(Q, 8);
        cb_wait_front(Q, 8);
        configure(Q, IQ, RANK_SCORE);
        tile_regs_acquire();
        matmul_init(IQ, Q, 1);
        for (uint32_t j = 0; j < 2; ++j) {
            for (uint32_t k = 0; k < 4; ++k) {
                matmul_tiles(IQ, Q, k, 4 * j + k, j);
            }
        }
        binop_with_scalar_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(weighted_relu, 0, VectorMode::R, lo, hi)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(weighted_relu, 1, VectorMode::R, lo, hi)));
        publish<RANK_SCORE, 2>();
        cb_pop_front(Q, 8);
    }
#endif
    for (; i < tiles; ++i) {
#ifdef TILED_INDEX_CACHE
        constexpr uint32_t source = IK_RM;
        cb_wait_front(source, 4);
#else
        constexpr uint32_t source = IK;
        tilize_row<IK_RM, IK, 4>();
        cb_wait_front(IK, 4);
#endif
        configure(source, IQ, RANK_SCORE);
        tile_regs_acquire();
        matmul_init(IQ, source, 1);
        for (uint32_t k = 0; k < 4; ++k) {
            matmul_tiles(IQ, source, k, k, 0);
        }
        binop_with_scalar_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(weighted_relu, 0, VectorMode::R, lo, hi)));
        publish<RANK_SCORE>();
        cb_pop_front(source, 4);
    }
    cb_pop_front(IQ, 4);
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
#ifdef DSA_BATCH_NORM
    if (get_arg_val<uint32_t>(0) < 2 * batch) {
        using Norm = index_norm::LayerNorm<50, 3>;
        compute_kernel_hw_startup(Norm::x, Norm::one, Norm::mean);
        Norm::parameters();
        Norm::row();
    }
#endif
    compute_kernel_hw_startup(Q_RM, Q);
    const auto id = get_arg_val<uint32_t>(0) % N;
    if (id < HEADS) {
        cb_wait_front(ONES, 1);
    }
    if (combines(id)) {
        cb_wait_front(COMBINE, 1);
    }
    static_assert(batch % GROUPS == 0);
    for (uint32_t t = 0; t < rounds(batch); ++t) {
#ifdef BFP8_CACHE
        if (id == 0) {
            packed_kv::convert<45, 46, 1>();
        }
#endif
        index_scores();
        tilize_row<Q_RM, Q, 8>();
#if !(NEMO_KV_PIPELINE & 2)
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
#ifdef BFP8_CACHE
            packed_kv::convert<47, KV_RM, 16>();
#endif
            tilize_row<KV_RM, KV, 16>();
        }
#endif
        cb_wait_front(Q, 8);
#if !(NEMO_KV_PIPELINE & 2)
        cb_wait_front(KV, 16 * GROUPS);
#endif
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
#if NEMO_KV_PIPELINE & 2
            // Keep every stripe live until PV. Only the gather input wraps.
            tilize_row<KV_RM, KV, 16>();
            cb_wait_front(KV, 16 * (lane + 1));
#endif
            configure(KV, Q, SCORES);
            tile_regs_acquire();
            matmul_init(Q, KV, 1);
            for (uint32_t k = 0; k < 8; ++k) {
                matmul_tiles(Q, KV, k, lane * 16 + k, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x3d800000);  // 1 / sqrt(256)
            publish<SCORES>();
        }
        cb_pop_front(Q, 8);
        if (id < HEADS) {
            normalize();
        }
        cb_wait_front(P, GROUPS);
        configure(KV, P, PV);
        matmul_init(P, KV);
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            for (uint32_t col = 0; col < 8; col += 4) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(P, KV, lane, 16 * lane + 8 + col + j, j);
                }
                publish<PV, 4>();
            }
        }
        cb_pop_front(P, GROUPS);
        cb_pop_front(KV, 16 * GROUPS);
        if (combines(id)) {
            cb_wait_front(PARTIALS, 8 * COMBINATIONS);
            configure(PARTIALS, COMBINE, OUT);
            for (uint32_t r = 0; r < COMBINATIONS; ++r) {
                tile_regs_acquire();
                matmul_init(COMBINE, PARTIALS);
                for (uint32_t k = 0; k < 8; ++k) {
                    matmul_tiles(COMBINE, PARTIALS, 0, r * 8 + k, 0);
                }
                publish<OUT>();
            }
            cb_pop_front(PARTIALS, 8 * COMBINATIONS);
        }
    }
}
