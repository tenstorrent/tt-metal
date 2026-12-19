// SPDX-License-Identifier: Apache-2.0
// A core runs a fixed role for the program. Shared workers reuse the FPU for
// the expansion from the reduced latent. Latent input workers also accumulate
// ten expert down projections. Gate outputs stay in fp32 through selection.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

#include "multi.hpp"

#include "activation.hpp"
#include "expert_math.hpp"
#ifdef NEMO_FFN_TP
#include "../kernels/ffn_tp.hpp"
#endif
#if NEMO_ROUTED_PRECISION & 4
#include "../kernels/routed_tp.hpp"
#endif
#include "gate_math.hpp"
#ifdef NEMO_PARALLEL_SHORTCUT
#include "../terminal/readout.hpp"
#endif

template <uint32_t x, uint32_t w, uint32_t kt>
void dot() {
#if NEMO_REUSE
    cb_wait_front(8, 1);
    uint32_t offset = 0;
    UNPACK(({
        const uint32_t ptr = get_local_cb_interface(8).fifo_rd_ptr << 4;
        offset = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ptr);
    }));
#ifdef NEMO_ONE_K_PROBE
    constexpr uint32_t tiles = 1;
#else
    constexpr uint32_t tiles = kt;
#endif
    expert_stripe<x, w, tiles>(offset);
#ifdef NEMO_SPLIT_EXPERT
    // Both tiles unpack to the same exponent family, transpose and geometry.
#ifdef NEMO_FAST_DUAL
    reconfig_data_format_srca_skip_int8(14);
#else
    reconfig_data_format<SrcOrder::Reverse>(x, 14);
    expert_init(x, 14, 1);
#endif
    expert_stripe<x, 14, tiles>(offset);
#ifdef NEMO_FAST_DUAL
    reconfig_data_format_srca_skip_int8(w);
#else
    reconfig_data_format<SrcOrder::Reverse>(x, w);
    if constexpr (!routed) {
        expert_init(x, w, 1);
    }
#endif
#endif
    cb_pop_front(8, 1);
#else
    cb_wait_front(w, kt);
    for (uint32_t k = 0; k < kt; ++k) {
        expert_tile(x, w, k, k);
    }
    cb_pop_front(w, kt);
#endif
}

template <uint32_t out>
void emit() {
    tile_regs_commit();
    cb_reserve_back(out, 1);
    tile_regs_wait();
    pack_tile(0, out);
#ifdef NEMO_GATE_CAPTURE
    if constexpr (out == 16) {
        cb_reserve_back(30, 1);
        pack_tile(1, 30);
        cb_push_back(30, 1);
    }
#endif
    tile_regs_release();
    cb_push_back(out, 1);
}

template <uint32_t x, uint32_t w, uint32_t kt, uint32_t out, bool transpose = false>
void reused() {
    cb_wait_front(w, kt);
    for (uint32_t u = 0; u < batch; ++u) {
        matmul_init(x, w);
        tile_regs_acquire();
        constexpr uint32_t columns = x == 0 ? reader_tiles : kt;
        for (uint32_t k = 0; k < columns; ++k) {
            matmul_tiles(x, w, transpose ? k * batch + u : u * columns + k, k % kt, gate_dst(k));
        }
        if constexpr (role == shared && x == 0) {
            activate();
        }
        if constexpr (role == gate && x == 0) {
            gate_sigmoid();
        }
        if constexpr (x == 0) {
            round_projection();
        }
#ifdef NEMO_FFN_TP
        if constexpr (role == shared && out == 17) {
            ffn_tp::send();
        }
#endif
        emit<out>();
    }
    cb_pop_front(w, kt);
}

#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

void kernel_main() {
#if defined(NEMO_PARALLEL_SHORTCUT) && !defined(NEMO_ROUTE_STAGE)
    static_assert(role == expert);
    if (get_arg_val<uint32_t>(3) < batch) {
        normalize_residual<1, false, 0, false, 32>();
    }
#endif
    if constexpr (role != expert) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#if NEMO_MOE_STRIPE
#if !(NEMO_ROUTE_INPUT & 2)
        cb_wait_front(0, activation_offset + groups * reader_tiles);
#endif
#ifdef NEMO_BATCH_AHEAD
        constexpr uint32_t prefix = NEMO_BATCH_AHEAD;
        cb_wait_front(31, prefix);
#else
        constexpr uint32_t prefix = 0;
#endif
        cb_wait_front(1, 96 - prefix);
        for (uint32_t g = 0; g < groups; ++g) {
#if NEMO_ROUTE_INPUT & 2
            cb_wait_front(0, (g + 1) * reader_tiles);
#endif
            matmul_init(0, 1);
            tile_regs_acquire();
#ifdef NEMO_BATCH_AHEAD
            for (uint32_t begin = 0; begin < reader_tiles; begin += 96) {
                for (uint32_t k = 0; k < prefix; ++k) {
                    matmul_tiles(0, 31, activation_offset + g * reader_tiles + begin + k, k, gate_dst(begin + k));
                }
                for (uint32_t k = prefix; k < 96; ++k) {
                    matmul_tiles(
                        0, 1, activation_offset + g * reader_tiles + begin + k, k - prefix, gate_dst(begin + k));
                }
            }
#else
            for (uint32_t k = 0; k < reader_tiles; ++k) {
                matmul_tiles(0, 1, activation_offset + g * reader_tiles + k, k % 96, gate_dst(k));
            }
#endif
            if constexpr (role == gate) {
                gate_sigmoid();
            }
            round_projection();
            emit<16>();
        }
        cb_pop_front(1, 96 - prefix);
#ifdef NEMO_BATCH_AHEAD
        cb_pop_front(31, prefix);
#endif
        cb_pop_front(0, activation_offset + groups * reader_tiles);
#else
        cb_wait_front(0, batch * reader_tiles);
        reused<0, 1, 96, 16>();
        cb_pop_front(0, batch * reader_tiles);
#endif
    }
    if constexpr (role == shared) {
#ifdef NEMO_WIDE_SHARED
        pack_reconfig_data_format(17);
#endif
#if defined(NEMO_SHARED_W1_BFP) || defined(NEMO_WIDE_SHARED)
        reconfig_data_format<SrcOrder::Reverse>(2, 3);
#endif
        cb_wait_front(2, batch * 32);
        for (uint32_t c = 0; c < 3; ++c) {
            reused<2, 3, 32, 17, true>();
        }
        cb_pop_front(2, batch * 32);
#ifdef NEMO_MOE_TILED_OUT
        constexpr uint32_t tiles = batch / 8;
        compute_kernel_hw_startup<SrcOrder::Reverse>(4, 5, 18);
        pack_reconfig_data_format(18);
        matmul_init(4, 5);
#ifdef NEMO_SPLIT_EXPANSION
        static_assert(tiles == 2 && batch == 16);
        cb_wait_front(5, 72);
        // CB4, CB18 keep the same size. Each half comprises a full
        // eight-row tile. Column and K orders within each dot do not change.
        for (uint32_t g = 0; g < tiles; ++g) {
            cb_wait_front(4, 24);
            for (uint32_t c = 0; c < 3; ++c) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 24; ++k) {
                    matmul_tiles(4, 5, k, c * 24 + k, 0);
                }
                emit<18>();
            }
            cb_pop_front(4, 24);
        }
        cb_pop_front(5, 72);
#else
        cb_wait_front(4, tiles * 24);
        cb_wait_front(5, 72);
        for (uint32_t c = 0; c < 3; ++c) {
            tile_regs_acquire();
            for (uint32_t g = 0; g < tiles; ++g) {
                for (uint32_t k = 0; k < 24; ++k) {
                    matmul_tiles(4, 5, g * 24 + k, c * 24 + k, g);
                }
            }
            tile_regs_commit();
            cb_reserve_back(18, tiles);
            tile_regs_wait();
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_tile(i, 18);
            }
            tile_regs_release();
            cb_push_back(18, tiles);
        }
        cb_pop_front(5, 72);
        cb_pop_front(4, tiles * 24);
#endif
#else
#ifdef NEMO_WIDE_SHARED
        reconfig_data_format<SrcOrder::Reverse>(4, 5);
#endif
        cb_wait_front(4, batch * 24);
        for (uint32_t c = 0; c < 3; ++c) {
            reused<4, 5, 24, 18>();
        }
        cb_pop_front(4, batch * 24);
#endif
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(2, 3, 17);
        pack_reconfig_data_format(17);
#ifdef NEMO_SKIP_INACTIVE
        const uint32_t idle = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
#endif
        if constexpr (routed) {
#if NEMO_PUBLISH & 2
            static_assert(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE);
            expert_init(2, 3, NEMO_INPUT_GROUPS);
            tanh_tile_init_pack();
#elif defined(NEMO_STEADY_UP)
            // Blackhole tanh operates on ADDR_MOD_7. The row matmul
            // configuration uses only modifiers 0..6 and remains live.
#if NEMO_STEADY_UP == 2
            tanh_tile_init();
#endif
            expert_init(2, 3, NEMO_INPUT_GROUPS);
#endif
            for (uint32_t u = 0; u < batch; ++u) {
                cb_wait_front(2, 24);
#if NEMO_BATCH_IDLE == 2
                if (idle & (1u << u)) {
                    cb_pop_front(2, 24);
                    continue;
                }
#endif
                for (uint32_t e = 0; e < 10; ++e) {
#if defined(NEMO_SKIP_INACTIVE) && NEMO_BATCH_IDLE != 2
                    if (e && (idle & (1u << u))) {
                        // Preserve the producer's lookahead and slot lifetime.
                        cb_wait_front(8, 1);
                        cb_pop_front(8, 1);
                        continue;
                    }
#endif
#if !defined(NEMO_STEADY_UP) && !(NEMO_PUBLISH & 2)
                    expert_init(2, 3, NEMO_INPUT_GROUPS);
#endif
                    tile_regs_acquire();
                    dot<2, 3, 24>();
#if NEMO_PUBLISH & 2
                    tile_regs_commit();
                    cb_reserve_back(17, 1);
                    // The mailbox order is idle mask, then one weight per
                    // emitted term, including any dummy term on idle rows.
#ifdef TRISC_PACK
                    uint32_t score = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
                    TTI_SEMWAIT(
                        p_stall::STALL_TDMA | p_stall::STALL_CFG,
                        semaphore::t6_sem(semaphore::MATH_PACK),
                        p_stall::STALL_ON_ZERO);
                    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
                    _llk_math_eltwise_unary_sfpu_params_(row_activation, 0, VectorMode::R, score);
                    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
                    pack_tile(0, 17);
                    tile_regs_release();
                    cb_push_back(17, 1);
#else
                    activate_expert();
                    emit<17>();
#endif
                }
                cb_pop_front(2, 24);
            }
        } else {
            expert_init(2, 3, NEMO_INPUT_GROUPS);
            for (uint32_t u = 0; u < batch; ++u) {
#if NEMO_BATCH_IDLE == 2
                if (idle & (1u << u)) {
                    // Advance one whole activation row and one output page.
                    // BRISC substitutes a zero stripe for this unwritten page.
                    cb_wait_front(2, 320);
                    cb_pop_front(2, 320);
                    cb_reserve_back(17, 1);
                    cb_push_back(17, 1);
                    continue;
                }
#endif
                tile_regs_acquire();
                for (uint32_t e = 0; e < 10; ++e) {
                    cb_wait_front(2, 32);
#if defined(NEMO_SKIP_INACTIVE) && NEMO_BATCH_IDLE != 2
                    // The first term has a zero gate on idle rows and
                    // initializes the entire result tile to a finite value.
                    if (e && (idle & (1u << u))) {
                        cb_wait_front(8, 1);
                        cb_pop_front(8, 1);
                    } else
#endif
                    {
                        dot<2, 3, 32>();
                    }
                    cb_pop_front(2, 32);
                }
#if NEMO_ROUTED_PRECISION & 4
                routed_tp::send();
#endif
                emit<17>();
            }
        }
    }
}
