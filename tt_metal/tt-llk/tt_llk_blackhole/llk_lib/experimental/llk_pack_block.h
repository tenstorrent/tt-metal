// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/pack.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

using namespace ckernel;
using namespace ckernel::packer;

/*************************************************************************
 * LLK PACK BLOCK CONTIGUOUS
 *
 * Packs multiple tiny tiles from sparse DEST (Tile32x32 slot convention)
 * to dense L1 (contiguous output) in a single _llk_pack_ call.
 *
 * MOP structure:
 *   OUTER = num_tiles (runtime-patchable via mop_cfg[0])
 *   INNER = 1
 *   START_OP  = REPLAY(all-but-last PACRs for one tile)
 *   last_inner= last PACR with hal::AddressModifier::AddrMod2 (non-last tile)
 *   last_outer= last PACR with hal::AddressModifier::AddrMod1 + Last=1 (final tile)
 *   END_OP0   = INCADCZW(W++) to advance to next Tile32x32 slot
 *   END_OP1   = SETADCZW(Z=0) to reset Z for next tile (non-BFP only)
 *
 * REPLAY buffer stores num_faces * pacrs_per_face - 1 PACR instructions
 * encoding the complete per-tile face traversal. The final PACR of each
 * tile lives in the MOP template (last_inner / last_outer) so it can
 * carry the Last=1 bit on the final tile.
 *
 * BFP output (bfp_output = true) closes every tile with Last=1 (the exponent section holds one tile)
 * using hal::AddressModifier::AddrMod3 (y_dst += 1, which also clears Z, so END_OP1 is not needed); the channel-1 Y stride,
 * set to one tile for the call, advances the L1 destination, so a whole block is still one MOP
 * (see _llk_pack_block_contiguous_).
 * bfp_output must be the same for the mop config and for _llk_pack_block_contiguous_.
 *
 * Precondition: _llk_pack_init_ or _llk_pack_configure_addrmod_ +
 * set_packer_strides must have been called to establish the normal
 * pack hal::AddressModifier::AddrMod0/1/2 and strides. This function only replaces the MOP.
 *************************************************************************/

// Program the REPLAY buffer and MOP for block-contiguous packing.
// Always inlined: the REPLAY recording must stay in the caller, where the SFPI compiler's replay
// optimization sees it. In an out-of-line copy the compiler's own recordings can overwrite it (#58433).
template <bool zero_output = false, bool bfp_output = false>
__attribute__((always_inline)) inline void _llk_pack_block_contiguous_mop_config_(
    const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4)
{
    constexpr auto packer = hal::pack::Packer0.operation();
    namespace adc         = hal::counters::adc;

    constexpr hal::pack::DatumOverride ZERO_OUTPUT_FLAG = zero_output ? hal::pack::DatumOverride::Zero : hal::pack::DatumOverride::None;

    const hal::pack::ReadInterfaces PACK_INTF_SEL =
        face_r_dim == 1 ? hal::pack::ReadInterfaces::Row0 : (face_r_dim == 2 ? hal::pack::ReadInterfaces::Row0To1 : hal::pack::ReadInterfaces::All);

    const std::uint32_t pacrs_per_face = (face_r_dim < 4) ? 1 : face_r_dim >> 2;
    const std::uint32_t total_pacrs    = num_faces * pacrs_per_face;

    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(total_pacrs >= 1, "At least 1 PACR required per tile");
    LLK_ASSERT(total_pacrs <= 16, "Replay buffer overflow: max 16 PACRs per tile");

    // Guard the subtraction to avoid unsigned underflow — the compiler's
    // intrinsic range checker on __builtin_rvtt_ttreplay rejects UINT32_MAX
    // even in dead code paths.
    const std::uint32_t replay_len = (total_pacrs > 1) ? (total_pacrs - 1) : 0;

    // BFP output: every tile ends with Last=1 (one exponent section per tile) and the L1 destination
    // advances by one tile through the channel-1 Y counter (AddrMod3 y_dst += 1), so a whole block is one MOP.
    constexpr hal::pack::TileBoundary TILE_LAST_INNER = bfp_output ? hal::pack::TileBoundary::Last : hal::pack::TileBoundary::NotLast;
    constexpr hal::AddressModifier INNER_ADDR_MOD     = bfp_output ? hal::AddressModifier::AddrMod3 : hal::AddressModifier::AddrMod2;
    constexpr hal::AddressModifier OUTER_ADDR_MOD     = bfp_output ? hal::AddressModifier::AddrMod3 : hal::AddressModifier::AddrMod1;
    if constexpr (bfp_output)
    {
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, hal_lib::addr_mod::Pack {.y_src = {.clr = 1}, .y_dst = {.incr = 1}, .z_src = {.clr = 1}}>();
    }

    hal::pack::Transfer transfer {
        .address_modifier = hal::AddressModifier::AddrMod0,
        .interfaces       = PACK_INTF_SEL,
        .datum_override   = ZERO_OUTPUT_FLAG,
    };
    const hal::Operation pacr_mod0 = packer.transfer(transfer);
    transfer.address_modifier      = hal::AddressModifier::AddrMod2;
    const hal::Operation pacr_mod2 = packer.transfer(transfer); // face transition inside the replay
    transfer.address_modifier      = INNER_ADDR_MOD;
    transfer.boundary              = TILE_LAST_INNER;
    const std::uint32_t pacr_inner = packer.transfer(transfer); // last_inner: final PACR of a non-last tile (Last=0, Last=1 for BFP)
    transfer.address_modifier      = OUTER_ADDR_MOD;
    transfer.boundary              = hal::pack::TileBoundary::Last;
    const std::uint32_t pacr_last  = packer.transfer(transfer); // last_outer: final PACR of the last tile (Last=1)

    // --- Load REPLAY buffer with the per-tile PACR sequence ---
    // Contains: for each face, (pacrs_per_face - 1) PACRs with ADDR_MOD_0
    // followed by 1 PACR with ADDR_MOD_2 (face transition: Y clear, Z += 1).
    // The very last PACR of the tile is NOT in the replay — it goes in the
    // MOP template as last_inner / last_outer.
    if (replay_len > 0)
    {
        hal::replay::record(
            hal::replay::BufferRange {0, replay_len},
            [&]
            {
                // Emit instructions into replay buffer via instrn_buffer (runtime-safe)
                for (std::uint32_t face = 0; face < num_faces; face++)
                {
                    const bool is_last_face          = (face == num_faces - 1);
                    const std::uint32_t replay_pacrs = is_last_face ? (pacrs_per_face - 1) : pacrs_per_face;

                    for (std::uint32_t p = 0; p < replay_pacrs; p++)
                    {
                        const bool is_last_pacr_of_face = (p == pacrs_per_face - 1);
                        hal::run(is_last_pacr_of_face ? pacr_mod2 : pacr_mod0);
                    }
                }
            });
    }

    // --- Program MOP ---
    // OUTER = num_tiles (placeholder 1, overwritten in _llk_pack_block_contiguous_), INNER = 1
    // START_OP: replay the per-tile PACR sequence (all but last PACR), or NOP if the tile has only 1 PACR
    // last_inner / last_outer: the final PACR of a non-last / the last tile
    // END_OP0: W++ (next Tile32x32 slot)
    // END_OP1: Z=0 (reset for next tile's face traversal), non-BFP only (BFP: AddrMod3 already clears it)
    const std::uint32_t start_op = (replay_len > 0) ? hal::replay::get_operation(hal::replay::BufferRange {0, replay_len}) : hal::nop::thread_operation();
    constexpr std::uint32_t next_slot =
        adc::AddrCounter {.action = adc::Action::Increment, .channel0 = {.w = 1}}.for_clients<adc::Client::Packers>().operation();
    constexpr std::uint32_t z_to_zero = adc::AddrCounter {.channel0 = {.z = 0}}.for_clients<adc::Client::Packers>().operation();

    // The outer count is a placeholder that _llk_pack_block_contiguous_ overwrites with num_tiles.
    constexpr auto inner = hal::mop::loop(1, hal::nop::thread_operation());
    const auto config    = bfp_output ? hal::mop::loop(1, start_op, inner, next_slot) : hal::mop::loop(1, start_op, inner, next_slot, z_to_zero);
    hal::mop::program(config.patch(hal::mop::last_outer, pacr_last).patch(hal::mop::last_inner, pacr_inner));
}

// Execute the block-contiguous pack.
// bfp_output: the pack output format is BFP (IS_BFP_FORMAT)
// tile_index: starting tile in DEST (sets W counter)
// address: L1 destination address for the contiguous output block
// num_tiles: number of tiles to pack (1-8, runtime parameter)
// tile_size: L1 size of one output tile in 16 B units, the stride between BFP tiles
template <DstSync Dst, bool is_fp32_dest_acc_en, bool bfp_output>
inline void _llk_pack_block_contiguous_(
    const std::uint32_t tile_index, const std::uint32_t address, const std::uint32_t num_tiles, [[maybe_unused]] const std::uint32_t tile_size)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;

    set_dst_write_addr(tile_index);

    adc::set<adc::AddrCounter {.channel0 = {.z = 0}}.for_clients<adc::Client::Packers>()>(); // Z = 0

    if constexpr (bfp_output)
    {
        // The exponent section holds one tile, so each BFP tile ends with Last=1 and needs its own L1
        // destination (#69565). The MOP closes every tile with AddrMod3 (y_dst += 1); with the channel-1
        // Y stride set to one tile, the packer carries that offset onto the base L1 address.
        LLK_ASSERT(num_tiles == 1 || tile_size != 0, "BFP block pack needs the per-tile L1 size");
        constexpr auto Ch1 = cfg::Packer[0].AddrCtrl[cfg::PackerReg::Reg1];
        // Channel-1 output Y counter
        constexpr adc::AddrCounter ch1_y_to_zero = adc::AddrCounter {.channel1 = {.y = 0}}.for_clients<adc::Client::Packers>();

        hal_lib::program_packer_destination(address);
        // Patch outer loop count to num_tiles before running the MOP (mop_sync, then mop_cfg[0] = num_tiles).
        hal::mop::update(hal::mop::outer_count, num_tiles);
        if (num_tiles > 1)
        {
            const std::uint32_t tile_bytes = tile_size << 4;
            hal::scalar::set(hal::gpr<p_gpr_pack::TMP0>(), hal_lib::place<Ch1.Ystride>(tile_bytes));
            sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
            cfg::write<cfg::Access::TensixCfgUnit, Ch1.Xstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
                hal::gpr<p_gpr_pack::TMP0>());
            adc::set<ch1_y_to_zero>();
            hal::nop::thread();
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            adc::set<ch1_y_to_zero>();
            // channel-1 strides stay zero
            cfg::write<cfg::Access::TensixCfgUnit, Ch1.Xstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
                hal::gpr<p_gpr::ZERO>());
            hal::nop::thread();
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
    }
    else
    {
        hal_lib::program_packer_destination(address);

        // Patch outer loop count to num_tiles before running the MOP (mop_sync, then mop_cfg[0] = num_tiles).
        hal::mop::update(hal::mop::outer_count, num_tiles);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }

    // Reset Z/W
    adc::set<adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}.for_clients<adc::Client::Packers>()>();
}
