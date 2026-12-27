// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

static_assert(GQA_PV_WIDTH == 0 && GQA_PV_BITS == 5);

#ifdef TRISC_PACK
namespace ckernel::sfpu {
// Two complete FP32 tiles in slots 4,5. The replay uses the same
// add/subtract and residual instructions as split_probability<5,0>.
// Keep the coarse grid in place and put its residual at +2 tiles.
inline void split_two_probabilities() {
    constexpr uint32_t body = 14;
    load_replay_buf<Exec>(0, body, [] {
        constexpr auto mode = InstrModLoadStore::DEFAULT;
        constexpr uint32_t low = 2 * 64;  // Raw DEST rows in two FP32 tiles.
        TTI_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, 2);
        TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG1, 2);
        TTI_SFPADDI(0x48c0, p_sfpu::LREG1, 0);
        TTI_SFPADDI(0xc8c0, p_sfpu::LREG1, 0);
        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 2);
        TTI_SFPADDI(0x48c0, p_sfpu::LREG0, 0);
        TTI_SFPADDI(0xc8c0, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, 2);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, 1);
        // Increment with the two SFPU stores. INCRWC issues on
        // MATH, which is simultaneously executing the matmul MOP.
        TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_6, low);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG0, 1);
        TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_6, low);
    });
    for (uint32_t i = 1; i < 32; ++i) {
        TTI_REPLAY(0, body, 0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

namespace cascade_prefill {
// The writer's sixteen-tile append scratch is retired before it
// publishes metadata. Reuse it as a double buffer, eight tiles per
// head, preserving the same four coarse then four residual tiles.
template <uint32_t scores, uint32_t v>
inline void pipelined_output(uint32_t h, uint32_t out) {
    constexpr uint32_t parts = 2;
    if (!h) {
        cb_reserve_back(parts, 8);
        reconfig_data_format_srca(scores);
        copy_init(scores);
        pack_reconfig_data_format(parts);
        tile_regs_acquire();
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(scores, i, i);
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_probability, (5, 0), i, VectorMode::RC));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 8; ++i) {
            pack_tile(i, parts);
        }
        tile_regs_release();
        cb_push_back(parts, 8);
    }
    cb_wait_front(parts, 8);
    if (h + 1 < heads) {
        cb_reserve_back(parts, 8);
        pack_reconfig_data_format(parts);
        tile_regs_acquire();
        for (uint32_t pair = 0; pair < 4; pair += 2) {
            reconfig_data_format_srca(scores);
            copy_init(scores);
            copy_tile(scores, (h + 1) * 4 + pair, 4);
            copy_tile(scores, (h + 1) * 4 + pair + 1, 5);
            // An FP32 unpack into 4,5 issues CLR_16 with bank-local
            // face indices for 0,1. It can make the retired contents
            // visible in the lower bank. Establish the initial zero
            // only after those copies. Pair two accumulates on pair one.
            if (!pair) {
                MATH(TTI_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 0));
            }
            tile_regs_commit();
            tile_regs_wait();
            // Retain the accumulator in 0..3 between the two rounds.
            // Release MATH immediately to consume this head's planes.
            PACK((_llk_packer_set_math_semaphore_<p_stall::NONE>()));
            tile_regs_acquire();
            reconfig_data_format(v, parts);
            matmul_block_init<true>(parts, v, false, 4, 1, 4);
            matmul_block_k<true>(parts, v, 0, pair * 8, 0, false, 4, 1, 4, 4, 4);
            matmul_block_k<true>(parts, v, 4, pair * 8, 0, false, 4, 1, 4, 4, 4);
            tile_regs_commit();

            // PACK owns only 4..7 while the FPU operates on 0..3.
            PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, true>()));
            PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                DST_SYNC_MODE, DST_ACCUM_MODE, split_two_probabilities, 4, VectorMode::None)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_tile<true>(4, parts, pair);
            pack_tile<true>(5, parts, pair + 1);
            pack_tile<true>(6, parts, pair + 4);
            pack_tile<true>(7, parts, pair + 5);
            tile_regs_wait();
            PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
            tile_regs_acquire();
        }
        cb_push_back(parts, 8);
    } else {
        reconfig_data_format(v, parts);
        matmul_block_init<true>(parts, v, false, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(parts, v, 0, 0, 0, false, 4, 1, 4, 4, 4);
        matmul_block_k<true>(parts, v, 4, 0, 0, false, 4, 1, 4, 4, 4);
        matmul_block_k<true>(parts, v, 0, 16, 0, false, 4, 1, 4, 4, 4);
        matmul_block_k<true>(parts, v, 4, 16, 0, false, 4, 1, 4, 4, 4);
    }
    cb_pop_front(parts, 8);
    pack_reconfig_data_format(out);
}
}  // namespace cascade_prefill
