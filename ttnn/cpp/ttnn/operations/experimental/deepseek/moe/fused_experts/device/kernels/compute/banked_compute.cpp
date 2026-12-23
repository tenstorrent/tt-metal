// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/debug/kernel_profiler.hpp"
#include "../persistent.h"

// Banked expert path (FE_BANKED), compute; see banked_reader.cpp for the layout.
//
// Bank core b, per expert (the shared one first, then the hits in order): its K-partial of the expert's gate/up row,
// x[16b, 16b + 16) @ W[16 x 8] -> 8 fp32 (rows x 32) tiles (g0 u0 g1 u1 g2 u2 g3 u3) into cb_part, for the writer to
// hand to the helpers. Then, once the helpers' activation tiles are all in (cb_act: expert slot e's I-tile i at 4e + i,
// already SwiGLU'd and weighted), its D columns [16b, 16b + 16) of the output: sum_e act_e @ Down_e[4 x 16], one
// DEST chain over every expert, into cb_out.
// Helper (set, I-tile i), for each of its expert slots (persistent.h kFeHelperSets): sums the 12 banks' [gate | up]
// partials, act = silu(min(g, L)) * clamp(u, -L, L)
// * w, into cb_hout.
//
// A weight chunk is one exponents-first run (all its tiles' exponents, then all their mantissas: persistent_moe.py), so
// the unpacker steps through its tiles by itself.
//
// With several cores a bank (kFeBankSplit), core h of bank b computes slice h of those 8 gate/up and 16 output columns.
//
// The Wormhole custom_mm accumulates in an fp32 DEST (full sync); the Dense layout keeps 16 tiles of up to 8 rows
// in it.
//
// Compile-time args: 0 cb_input, 1 cb_w, 2 cb_ws, 3 cb_part, 4 cb_act, 5 cb_out (bank) / cb_hout (helper),
// 6 cb_hin, 7 cb_hw, 8 k_tiles, 9 num_routed (the most hits), 10 limit_bits, 11 shared_limit_bits, 12 num_banks,
// 13 batch (token rows).
// Runtime args: role (0 idle, 1 bank, 2 helper), b + num_banks * h (role 1) / 4 set + i (role 2).

#ifndef FE_B_DEBUG
#define FE_B_DEBUG 0
#endif

namespace {
constexpr uint32_t cb_input = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_ws = get_compile_time_arg_val(2);
constexpr uint32_t cb_part = get_compile_time_arg_val(3);
constexpr uint32_t cb_act = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr uint32_t cb_hin = get_compile_time_arg_val(6);
constexpr uint32_t cb_hw = get_compile_time_arg_val(7);
constexpr uint32_t k_tiles = get_compile_time_arg_val(8);
constexpr uint32_t num_routed = get_compile_time_arg_val(9);
constexpr uint32_t limit_bits = get_compile_time_arg_val(10);
constexpr uint32_t shared_limit_bits = get_compile_time_arg_val(11);
constexpr uint32_t num_banks = get_compile_time_arg_val(12);
constexpr uint32_t batch = get_compile_time_arg_val(13);

constexpr uint32_t kRoutedChunk = 32;
constexpr uint32_t kSharedChunk = 16;
// A bank core's share of its bank's 8 gate/up and 16 output columns.
constexpr uint32_t kGuCols = 8 / kFeBankSplit;
constexpr uint32_t kOutCols = 16 / kFeBankSplit;
constexpr uint32_t kBankK = 16;
constexpr uint32_t kITiles = 4;
constexpr uint32_t kNegInfBits = 0xFF800000u;
// Dense: a one-row output tile's second face at DEST row 16, where the packer looks for it (Compact's row 8 is not);
// 16 tiles of it fit the fp32 DEST in full-sync mode.
constexpr auto kLayout = CustomMmDestLayout::Dense;
}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t arg1 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_input, cb_w, cb_part);
    custom_mm_block_init<false, kLayout>(cb_input, cb_w, cb_part, kGuCols);
    // Bank cores re-init per block; the others go back to the plain packer for good.
    custom_mm_block_uninit<kLayout>(cb_part);

    for (uint32_t iter = 0; fe_wait_go(iter); ++iter) {
        fe_rewind_cbs();
        cb_wait_front(cb_input, k_tiles);
        if (role == 1u) {
            const uint32_t k0 = kBankK * (arg1 % num_banks);
            // ---- gate/up K-partials, one expert at a time ----
            uint32_t hits = num_routed;
            for (uint32_t e = 0; e <= hits; ++e) {
                DeviceZoneScopedN("FE_B_GU");
                if (e == 1u) {
                    hits = fe_banked_hits<batch>(iter, num_routed);
                }
                const uint32_t wcb = e == 0u ? cb_ws : cb_w;
                const uint32_t chunk = e == 0u ? kSharedChunk : kRoutedChunk;
                const uint32_t chunk_k = chunk / kGuCols;
                reconfig_full_operand(wcb, cb_input);
                pack_reconfig_data_format(cb_part);
                custom_mm_block_init_short<false, kLayout>(cb_input, wcb, cb_part, kGuCols);
                custom_mm_block_exps_first_begin(chunk);
                cb_reserve_back(cb_part, kGuCols);
                tile_regs_acquire();
                for (uint32_t c = 0; c < kBankK / chunk_k; ++c) {
                    cb_wait_front(wcb, chunk);
                    custom_mm_block_exps_first<kLayout>(cb_input, wcb, k0 + c * chunk_k, 0, chunk_k, kGuCols);
                    cb_pop_front(wcb, chunk);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t n = 0; n < kGuCols; ++n) {
                    pack_tile<true>(n, cb_part, n);
                }
                tile_regs_release();
                custom_mm_block_uninit<kLayout>(cb_part);
                cb_push_back(cb_part, kGuCols);
            }
            // ---- down: every expert's [4 x 16] block, chained ----
            {
                DeviceZoneScopedN("FE_B_ACT_WAIT");
                cb_wait_front(cb_act, (hits + 1u) * kITiles);
            }
            DeviceZoneScopedN("FE_B_DOWN");
#ifdef FE_B_DEBUG_OUT_ACT
            // Debug: the output is activation tiles FE_B_DEBUG_OUT_ACT + n, the down weights consumed unread.
            for (uint32_t e = 0; e <= hits; ++e) {
                const uint32_t wcb = e == 0u ? cb_ws : cb_w;
                const uint32_t chunk = e == 0u ? kSharedChunk : kRoutedChunk;
                for (uint32_t c = 0; c < kITiles / (chunk / kOutCols); ++c) {
                    cb_wait_front(wcb, chunk);
                    cb_pop_front(wcb, chunk);
                }
            }
            copy_init(cb_act);
            reconfig_full_operand(cb_act, cb_act);
            pack_reconfig_data_format(cb_out);
            cb_reserve_back(cb_out, kOutCols);
            for (uint32_t n = 0; n < kOutCols; ++n) {
                tile_regs_acquire();
                copy_tile(cb_act, (FE_B_DEBUG_OUT_ACT + n) % ((hits + 1u) * kITiles), 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, kOutCols);
            cb_pop_front(cb_act, (hits + 1u) * kITiles);
            cb_pop_front(cb_input, k_tiles);
            continue;
#endif
            cb_reserve_back(cb_out, kOutCols);
            tile_regs_acquire();
            for (uint32_t e = 0; e <= hits; ++e) {
                const uint32_t wcb = e == 0u ? cb_ws : cb_w;
                const uint32_t chunk = e == 0u ? kSharedChunk : kRoutedChunk;
                const uint32_t chunk_k = chunk / kOutCols;
                if (e <= 1u) {
                    reconfig_full_operand(wcb, cb_act);
                    pack_reconfig_data_format(cb_out);
                    custom_mm_block_init_short<false, kLayout>(cb_act, wcb, cb_out, kOutCols);
                    custom_mm_block_exps_first_begin(chunk);
                }
                for (uint32_t c = 0; c < kITiles / chunk_k; ++c) {
                    cb_wait_front(wcb, chunk);
                    custom_mm_block_exps_first<kLayout>(cb_act, wcb, kITiles * e + c * chunk_k, 0, chunk_k, kOutCols);
                    cb_pop_front(wcb, chunk);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < kOutCols; ++n) {
                pack_tile<true>(n, cb_out, n);
            }
            tile_regs_release();
            custom_mm_block_exps_first_end();
            custom_mm_block_uninit<kLayout>(cb_out);
            cb_push_back(cb_out, kOutCols);
            cb_pop_front(cb_act, (hits + 1u) * kITiles);
        } else if (role == 2u) {
            DeviceZoneScopedN("FE_B_HELPER");
            const uint32_t set = arg1 / kITiles;
            for (uint32_t wave = 0; fe_helper_has_slot<batch>(iter, num_routed, set, wave); ++wave) {
                const uint32_t lim = wave == 0u && set == 0u ? shared_limit_bits : limit_bits;
                cb_wait_front(cb_hw, 1);
                cb_wait_front(cb_hin, 2u * num_banks);
                copy_init(cb_hin);
                reconfig_full_operand(cb_hin, cb_hin);
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, 1);
                tile_regs_acquire();
                copy_tile(cb_hin, 0, 0);
                copy_tile(cb_hin, 1, 1);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_hin);
                for (uint32_t b = 1; b < num_banks; ++b) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_hin, 2u * b, 0);
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_hin, 2u * b + 1u, 1);
                }
                copy_init(cb_hw);
                reconfig_data_format_srca(cb_hin, cb_hw);
                copy_tile(cb_hw, 0, 2);
#if FE_B_DEBUG == 1
                // act = w: the output is sum_e w_e * colsum(Down_e)
                copy_tile(cb_hw, 0, 0);
#elif FE_B_DEBUG == 2
                // act = gate * w: linear
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
#else
                clamp_tile_init();
                clamp_tile(0, kNegInfBits, lim);
                silu_tile_init();
                silu_tile(0);
                clamp_tile_init();
                clamp_tile(1, lim ^ 0x80000000u, lim);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(0, 2, 0);
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
                cb_pop_front(cb_hin, 2u * num_banks);
                cb_pop_front(cb_hw, 1);
            }
        }
        cb_pop_front(cb_input, k_tiles);
    }
}
