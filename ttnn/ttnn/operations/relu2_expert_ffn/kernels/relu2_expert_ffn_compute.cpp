// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// relu2_expert_ffn compute.
//
// prep cores:    tilize each owned row-major x block [M_BLK x KB] (compute_kernel_lib::tilize).
// compute cores: per expert (weights fronted for the whole expert), per chunk:
//   mm1_activation_block  compute_kernel_lib::matmul_block: h = x . W1 slice (K-blocked over the x stream,
//                         packer L1 accumulation in cb_h_acc), PostCompute SFPU a = relu(softcap16(h))^2,
//                         packed to bf8 cb_a_local. in1 (W1) is caller-owned (NoWaitNoPop + per-K-block offset).
//   mm2_partial_block     raw LLK matmul_block (see the bypass note below) -> cb_partial [M_BLK x L_J].
//   owner sum             compute_kernel_lib::reduce<SUM, REDUCE_ROW, TileSum, Skip> over the G contributor
//                         partials of my T_OWN output tiles -> cb_y (bf8).
//
// Helper bypass (mm2): compute_kernel_lib::matmul_block walks in0 +1 per inner K step inside one K-block
// (matmul_block_helpers.inl:357-378) and packs the whole output once per K-block (inl:452-490). The gathered
// `a` lands member-major [S][M_BLK][N1] (each member's slice is one contiguous multicast), so the full
// K = S*N1 would need S K-blocks = S packs of the partial per chunk. The raw loop below keeps all K in DEST
// with a per-k in0 index and packs once per tile-row. Would close: an In0IndexFn hook on the helper.
// Activation bypass: the helper's packer-thread Activation slot (sfpu_activation_helpers.hpp
// ActivationInitHelper) has no softcap/relu/square chain, so the chain runs as the helper's PostComputeFn.

#include <stdint.h>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/softcap.h"
#include "api/compute/eltwise_unary/relu.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

namespace {

constexpr uint32_t N_EXPERTS = 16;
constexpr uint32_t TILE_ROWS = 32;

constexpr uint32_t M_BLK = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t KB = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t LT = get_named_compile_time_arg_val("lt");
constexpr uint32_t N1 = get_named_compile_time_arg_val("n1");
constexpr uint32_t LJ = get_named_compile_time_arg_val("lj");
constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t G = get_named_compile_time_arg_val("n_groups");
constexpr uint32_t T_OWN = get_named_compile_time_arg_val("t_own");
constexpr uint32_t SB_H = get_named_compile_time_arg_val("sb_h");
constexpr uint32_t N_PREP = get_named_compile_time_arg_val("n_prep");
constexpr uint32_t MM2_LAG = get_named_compile_time_arg_val("mm2_lag");
constexpr uint32_t I_I = S * N1;
constexpr uint32_t NKB = LT / KB;
constexpr uint32_t W1_TILES = LT * N1;
constexpr uint32_t W2_TILES = I_I * LJ;
constexpr uint32_t A_GATHERED_TILES = S * M_BLK * N1;

constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w1 = get_named_compile_time_arg_val("cb_w1");
constexpr uint32_t cb_w2 = get_named_compile_time_arg_val("cb_w2");
constexpr uint32_t cb_h_acc = get_named_compile_time_arg_val("cb_h_acc");
constexpr uint32_t cb_a_local = get_named_compile_time_arg_val("cb_a_local");
constexpr uint32_t cb_a_gathered = get_named_compile_time_arg_val("cb_a_gathered");
constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_red_in = get_named_compile_time_arg_val("cb_red_in");
constexpr uint32_t cb_red_zero = get_named_compile_time_arg_val("cb_red_zero");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
constexpr uint32_t cb_x_tilized = get_named_compile_time_arg_val("cb_x_tilized");

constexpr uint32_t SOFTCAP_BETA_BITS = 0x41800000u;        // 16.0f
constexpr uint32_t SOFTCAP_BETA_RECIP_BITS = 0x3d800000u;  // 0.0625f

// a = relu(16 * tanh(h / 16))^2 on the DEST tiles of the last K-block (MATH thread, before pack).
struct SoftcapRelu2 {
    ALWI void operator()(uint32_t num_tiles) const {
        ckernel::softcap_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            ckernel::softcap_tile(i, SOFTCAP_BETA_BITS, SOFTCAP_BETA_RECIP_BITS);
        }
        ckernel::relu_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            ckernel::relu_tile(i);
        }
        ckernel::square_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            ckernel::square_tile(i);
        }
    }
};

// mm1 in1 = the resident W1 slice [LT x N1]; K-block b reads rows [b*KB, (b+1)*KB).
struct W1KBlockOffset {
    ALWI uint32_t operator()(uint32_t block) const { return block * KB * N1; }
};

uint32_t row_tiles_of(uint32_t cnt) { return (cnt + TILE_ROWS - 1) / TILE_ROWS; }

// Read the 16 device-resident counts (mailboxed to MATH / PACK by read_tile_value).
void load_counts(uint32_t (&cnt)[N_EXPERTS]) {
    cb_wait_front(cb_meta, 1);
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        cnt[e] = ckernel::read_tile_value(cb_meta, 0, N_EXPERTS + e);
    }
}

// mm2_partial_block: partial[m, :] = sum_k a_gathered[m, k] * W2[k, :], K = I_I held in DEST.
ALWI void mm2_partial_block() {
    reconfig_data_format(cb_w2, cb_a_gathered);  // srcA = in1 (W2), srcB = in0 (a)
    pack_reconfig_data_format(cb_partial);
    ckernel::matmul_block_init(cb_a_gathered, cb_w2, 0, LJ, 1, N1);
    cb_wait_front(cb_a_gathered, A_GATHERED_TILES);
    for (uint32_t m = 0; m < M_BLK; ++m) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < S; ++b) {
            for (uint32_t kk = 0; kk < N1; ++kk) {
                ckernel::matmul_block(
                    cb_a_gathered, cb_w2, b * M_BLK * N1 + m * N1 + kk, (b * N1 + kk) * LJ, 0, 0, LJ, 1, N1);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_partial, LJ);
        tile_regs_wait();
        for (uint32_t j = 0; j < LJ; ++j) {
            pack_tile(j, cb_partial);
        }
        tile_regs_release();
        cb_push_back(cb_partial, LJ);
    }
    cb_pop_front(cb_a_gathered, A_GATHERED_TILES);
}

template <bool IS_PREP>
void run() {
    uint32_t cnt[N_EXPERTS];
    if constexpr (IS_PREP) {
        compute_kernel_hw_startup(cb_x_rm, cb_x_tilized);
        load_counts(cnt);
        const uint32_t q = get_arg_val<uint32_t>(2);
        uint32_t round = 0;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) {
            const uint32_t m_e = row_tiles_of(cnt[e]);
            const uint32_t n_chunks = (m_e + M_BLK - 1) / M_BLK;
            for (uint32_t c = 0; c < n_chunks; ++c) {
                for (uint32_t b = 0; b < NKB; ++b, ++round) {
                    if (round % N_PREP != q) {
                        continue;
                    }
                    MaybeDeviceZoneScope("prep-tilize");
                    compute_kernel_lib::tilize<KB, cb_x_rm, cb_x_tilized>(M_BLK);
                }
            }
        }
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w1, cb_a_local);
        load_counts(cnt);
        CircularBuffer x_buf(cb_x), w1_buf(cb_w1), a_local_buf(cb_a_local), h_acc_buf(cb_h_acc);
        constexpr auto mm1_shape = compute_kernel_lib::MatmulBlockShape::of(M_BLK / SB_H, 1, SB_H, N1, KB, NKB);
        // Stage 1 of chunk i (mm1 + activation) runs before stage 2 of chunk i - MM2_LAG (mm2 + owner sum), so
        // the group gather and the cross-group reduce of the previous chunk overlap this chunk's mm1. W1 and W2
        // slots are fronted / released independently (an expert's W1 is done before its last W2 use).
        auto stage1 =
            [&](uint32_t c, uint32_t n_chunks) {
                if (c == 0) {
                    MaybeDeviceZoneScope("c-wait-w1");
                    cb_wait_front(cb_w1, W1_TILES);  // caller-owned in1 for the whole expert
                }
                {
                    MaybeDeviceZoneScope("c-mm1-act");
                    compute_kernel_lib::matmul_block<
                        false,
                        true,
                        compute_kernel_lib::LastBlockTarget::Out,
                        compute_kernel_lib::OutputCBLayout::SubblockMajor,
                        compute_kernel_lib::matmul_config::InitMode::Short,
                        compute_kernel_lib::InputPolicy::WaitAndPopPerKBlock,
                        compute_kernel_lib::InputPolicy::NoWaitNoPop,
                        SoftcapRelu2,
                        compute_kernel_lib::NoPreKBlock,
                        compute_kernel_lib::NoPostKBlock,
                        0,
                        compute_kernel_lib::NoKBlockInnerDimFn,
                        compute_kernel_lib::NoIn0Source,
                        W1KBlockOffset>(
                        x_buf,
                        w1_buf,
                        a_local_buf,
                        h_acc_buf,
                        mm1_shape,
                        SoftcapRelu2{},
                        compute_kernel_lib::NoPreKBlock{},
                        N1,
                        0,
                        compute_kernel_lib::NoPostKBlock{},
                        compute_kernel_lib::NoKBlockInnerDimFn{},
                        compute_kernel_lib::NoIn0Source{},
                        W1KBlockOffset{});
                }
                if (c + 1 == n_chunks) {
                    cb_pop_front(cb_w1, W1_TILES);
                }
            };
        auto stage2 =
            [&](uint32_t c, uint32_t n_chunks) {
                if (c == 0) {
                    MaybeDeviceZoneScope("c-wait-w2");
                    cb_wait_front(cb_w2, W2_TILES);
                }
                {
                    MaybeDeviceZoneScope("c-mm2");
                    mm2_partial_block();
                }
                {
                    MaybeDeviceZoneScope("c-owner-sum");
                    compute_kernel_lib::reduce<
                        PoolType::SUM,
                        ReduceDim::REDUCE_ROW,
                        cb_red_in,
                        cb_red_zero,
                        cb_y,
                        compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
                        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                        ReduceFp32Mode::Fast,
                        compute_kernel_lib::ReduceAlgorithm::TileSum,
                        compute_kernel_lib::ReduceWithinTile::Skip>(
                        compute_kernel_lib::ReduceInputBlockShape::of(T_OWN, G));
                }
                if (c + 1 == n_chunks) {
                    cb_pop_front(cb_w2, W2_TILES);
                }
            };
        bool have_prev = false;
        uint32_t prev_c = 0, prev_n = 0;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) {
            const uint32_t m_e = row_tiles_of(cnt[e]);
            if (m_e == 0) {
                continue;
            }
            const uint32_t n_chunks = (m_e + M_BLK - 1) / M_BLK;
            for (uint32_t c = 0; c < n_chunks; ++c) {
                stage1(c, n_chunks);
                if constexpr (MM2_LAG == 0) {
                    stage2(c, n_chunks);
                } else {
                    if (have_prev) {
                        stage2(prev_c, prev_n);
                    }
                    have_prev = true;
                    prev_c = c;
                    prev_n = n_chunks;
                }
            }
        }
        if (have_prev) {
            stage2(prev_c, prev_n);
        }
    }
}

}  // namespace

void kernel_main() { run<get_named_compile_time_arg_val("is_prep") != 0>(); }
