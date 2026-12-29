// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// Custom init for the blocked sub+bcast(col) unpack flow.
// @param tensor_shape Shape of the operand tile (2 faces for 16x32 tiny tiles, 4 faces for full 32x32 tiles).
inline void _llk_unpack_AB_sub_bcast_col_init_custom_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0, 0>(); // transpose within the face

    // Force both unpackers to unpack all faces of the operand. Full 32x32 tile = 4 faces = 1024
    // datums, 16x32 tiny tile = 2 faces = 512 datums.
    const std::uint32_t x_end = tensor_shape.total_tensor_size() - 1;
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = x_end}}.for_clients<adc::Client::Unpacker0>());
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = x_end}}.for_clients<adc::Client::Unpacker1>());
}

// Unpacks one tile and hands the Src register to the math thread. At namespace scope: GCC ICEs on a
// local constexpr object used as a template argument inside a function template.
inline constexpr hal::unpack::Transfer sub_bcast_col_unpack_tile {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};

// Custom blocked unpack: one SrcB tile + ct_dim SrcA tiles.
// @tparam is_block_float_a Whether SrcA is a block float format. Then tile i is read from
//         address_a + i * tile_size_a: stepping the W counter only advances the datum index within
//         the data section, while each block float tile in L1 starts with its own exponent section.
//         Other formats step the W counter, which is cheaper.
// @param address_a L1 address of the first SrcA tile; the ct_dim SrcA tiles are contiguous.
// @param address_b L1 address of the SrcB tile.
// @param ct_dim Number of SrcA tiles.
// @param tile_size_a Size of one SrcA tile in L1, in 16-byte words. Used only when is_block_float_a.
template <bool is_block_float_a>
inline void _llk_unpack_AB_sub_bcast_col_custom_(
    const std::uint32_t address_a, const std::uint32_t address_b, const std::uint32_t ct_dim = 1, const std::uint32_t tile_size_a = 0)
{
    LLK_ASSERT(!is_block_float_a || ct_dim == 1 || (tile_size_a > 0 && tile_size_a <= 0xffff), "SrcA tile size must fit the address-step register");

    namespace sync   = hal::sync;
    namespace adc    = hal::counters::adc;
    namespace unpack = hal::unpack;

    // Reset counters
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    // Program srcA and srcB base addresses

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // Wait for free context
    hal_lib::wait_for_next_context(2);

    // Validate and configure addresses
    _llk_unpack_configure_addresses_(address_a, address_b, bank);

    // Trisc::SEMPOST for context acquire
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    // Stall unpacker until pending CFG writes from Trisc have completed
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    // SrcA base address register of the context this call programmed.
    [[maybe_unused]] const std::uint32_t base_address_a_reg = !is_block_float_a        ? 0
                                                              : (0 == unp_cfg_context) ? THCON_SEC0_REG3_Base_address_ADDR32
                                                                                       : THCON_SEC0_REG3_Base_cntx1_address_ADDR32;
    if constexpr (is_block_float_a)
    {
        if (ct_dim > 1)
        {
            // TMP0 holds the current SrcA tile address, TMP1 the step to the next tile.
            TT_SETDMAREG(0 /*Payload_SigSelSize*/, LOWER_HALFWORD(address_a), 0 /*SetSignalsMode*/, LO_16(p_gpr_unpack::TMP0));
            TT_SETDMAREG(0 /*Payload_SigSelSize*/, UPPER_HALFWORD(address_a), 0 /*SetSignalsMode*/, HI_16(p_gpr_unpack::TMP0));
            TT_SETDMAREG(0 /*Payload_SigSelSize*/, LOWER_HALFWORD(tile_size_a), 0 /*SetSignalsMode*/, LO_16(p_gpr_unpack::TMP1));
            TT_SETDMAREG(0 /*Payload_SigSelSize*/, 0, 0 /*SetSignalsMode*/, HI_16(p_gpr_unpack::TMP1));
        }
    }

    // Unpack srcB once (it will be reused via broadcast for all srcA tiles)
    unpack::Unpacker1.transfer<sub_bcast_col_unpack_tile>();

    // Unpack srcA tiles sequentially
    for (std::uint32_t i = 0; i < ct_dim; i++)
    {
        if constexpr (is_block_float_a)
        {
            if (i > 0)
            {
                // Point the SrcA base address at the next tile.
                TTI_ADDDMAREG(0 /*OpBisConst*/, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP1);
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                TT_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, base_address_a_reg);
                TTI_NOP; // WRCFG takes 2 cycles
            }
        }
        unpack::Unpacker0.transfer<sub_bcast_col_unpack_tile>();
        if constexpr (!is_block_float_a)
        {
            // SrcA ch0_w += 1
            adc::set<adc::AddrCounter {.action = adc::Action::Increment, .channel0 = {.w = 1}}.for_clients<adc::Client::Unpacker0>()>();
        }
    }

    // T6::SEMGET for context release
    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    // Switch unpacker config context
    hal_lib::switch_config_context(unp_cfg_context);
}

inline void _llk_unpack_AB_sub_bcast_col_uninit_custom_()
{
    // No state to restore: the multi-face unpack X span set in the custom init is transient — every
    // generic unpack op re-establishes its own X span (config_unpacker_x_end / SETADCXX) in its init.
}
