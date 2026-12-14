// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// BH Fast-Untilize Unpack.
//
// This is the standard unpack_A face stream specialized for fast_untilize. It
// still emits the same real SrcA face payload as regular unpack_A, but the
// common 16-bit DEST path skips the generic unpack_A zero-SrcB dvalid sideband.
// Native fp32 DEST is the exception: math uses ELWADD as SrcA + zero-SrcB, so
// unpack emits one valid zero SrcB face alongside each real SrcA face. Compressed
// BFP inputs use a unit_dim=1 MOP internally because each tile must be addressed
// explicitly to skip exponent sections, while the block-level chunk size still
// follows the 2/3/4-tile fast-untilize decomposition.

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

namespace hal_lib
{
namespace fast_untilize_unpack
{

// One face into SrcA, handed to math.
inline constexpr std::uint32_t UNPACK_SRCA = hal::unpack::Unpacker0.operation().transfer(hal::unpack::Transfer {
    .increments = {.channel0 = {.z = 1}},
    .context    = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

inline constexpr std::uint32_t UNPACK_SRCB_SET_DVALID =
    hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();

// Z and W of both channels of both unpackers.
template <typename = void>
inline __attribute__((always_inline)) void reset_zw_counters()
{
    namespace adc = hal::counters::adc;
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
}

} // namespace fast_untilize_unpack
} // namespace hal_lib

namespace ckernel
{

template <bool is_fp32_dest_acc_en>
inline void _llk_unpack_fast_untilize_mop_config_(const std::uint32_t unit_dim)
{
    namespace mop                  = hal::mop;
    namespace fast_untilize_unpack = hal_lib::fast_untilize_unpack;

    LLK_ASSERT(unit_dim >= 1 && unit_dim <= 4, "fast_untilize unpack supports unit_dim 1, 2, 3, or 4");

    const std::uint32_t outerloop     = unit_dim * 4;
    constexpr std::uint32_t innerloop = 1;

    // One MOP covers every face in the chunk: unit_dim tiles x 4 faces/tile.
    // The 16-bit DEST path copies SrcA to DEST with MOVA2D, so the loop body
    // only needs real SrcA UNPACRs. The fp32 DEST path copies with ELWADD,
    // which is a binary op and therefore needs a dummy zero SrcB dvalid for
    // every real SrcA face.
    if constexpr (is_fp32_dest_acc_en)
    {
        // Native fp32 DEST math uses ELWADD as a SrcA->DEST copy, which needs
        // a valid zero SrcB face alongside each real SrcA face.
        mop::program(mop::loop(outerloop, mop::loop(innerloop, fast_untilize_unpack::UNPACK_SRCA, fast_untilize_unpack::UNPACK_SRCB_SET_DVALID)));
    }
    else
    {
        mop::program(mop::loop(outerloop, mop::loop(innerloop, fast_untilize_unpack::UNPACK_SRCA)));
    }
}

template <bool is_fp32_dest_acc_en>
inline void _llk_unpack_fast_untilize_init_(const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format, const std::uint32_t init_unit_dim)
{
    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(
        0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, unpack_src_format, unpack_dst_format);
    _llk_unpack_fast_untilize_mop_config_<is_fp32_dest_acc_en>(init_unit_dim);
}

template <bool is_fp32_dest_acc_en>
inline void _llk_unpack_fast_untilize_reinit_unit_dim_(const std::uint32_t unit_dim)
{
    _llk_unpack_fast_untilize_mop_config_<is_fp32_dest_acc_en>(unit_dim);
}

template <typename = void>
inline void _llk_unpack_fast_untilize_block_(const std::uint32_t address, const std::uint32_t unit_dim)
{
    namespace sync                 = hal::sync;
    namespace fast_untilize_unpack = hal_lib::fast_untilize_unpack;

    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
    LLK_ASSERT(unit_dim >= 1 && unit_dim <= 4, "fast_untilize unpack supports unit_dim 1, 2, 3, or 4");

    // Reset both SrcA/SrcB Z/W counters before each block so the MOP is
    // stateless across calls. SrcB is included here because fp32 DEST mode uses
    // the same MOP shape with a zero-SrcB dvalid sideband.
    fast_untilize_unpack::reset_zw_counters();

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    hal_lib::wait_for_next_context(2);

    bank.write_indexed<hal::cfg::Sec::S0, hal::cfg::Unpacker[0].Cntx[0].Base, hal::cfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
    // The base-address store above is a RISCV write to Tensix backend config,
    // and the following MOP expands to UNPACR instructions that consume it.
    // STALL_UNPACK blocks those UNPACRs; TRISC_CFG is STALLWAIT C10, which waits
    // until the current TRISC's config/GPR/TDMA write requests are processed.
    // ISA: BlackholeA0/TensixTile/TensixCoprocessor/STALLWAIT.md,
    // BlackholeA0/TensixTile/BabyRISCV/MemoryOrdering.md.
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
    hal_lib::switch_config_context(unp_cfg_context);
}

template <typename = void>
inline void _llk_unpack_fast_untilize_bfp_block_(const std::uint32_t address, const std::uint32_t tile_stride_16B, const std::uint32_t unit_dim)
{
    namespace cfg                  = hal::cfg;
    namespace sync                 = hal::sync;
    namespace fast_untilize_unpack = hal_lib::fast_untilize_unpack;

    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
    LLK_ASSERT(is_valid_L1_address(address + tile_stride_16B * (unit_dim - 1)), "L1 address must be in valid L1 memory region");
    LLK_ASSERT(tile_stride_16B > 0, "fast_untilize BFP tile stride must be greater than zero");
    LLK_ASSERT(unit_dim >= 2 && unit_dim <= 4, "fast_untilize BFP unpack supports unit_dim 2, 3, or 4");

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    hal_lib::wait_for_next_context(2);

    const bool use_context_0 = unp_cfg_context == 0;
    bank.write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

    // SCRATCH_SEC0_val is not context-double-buffered and is consumed by the per-tile
    // CFGSHIFTMASK updates below. Program it with an ordered Tensix WRCFG (as in
    // llk_unpack_tilize.h) rather than a raw MMIO store, so it is stream-ordered after a
    // prior call's still-in-flight CFGSHIFTMASK that reads it (a trailing TRISC_CFG stall
    // only orders the write before the next run, not against that prior consumer).
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TMP0>(), LOWER_HALFWORD(tile_stride_16B));
    hal::scalar::set_high(hal::gpr<p_gpr_unpack::TMP0>(), UPPER_HALFWORD(tile_stride_16B));
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP0>());

    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
    // Order the RISCV MMIO write to the unpack base address before any UNPACR from the MOP
    // can start (the scratch stride above is already ordered via WRCFG).
    // ISA: STALLWAIT C10 plus the RISCV-store-to-Tensix-instruction ordering rule.
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    // Compressed BFP tiles are not laid out as one dense multi-tile payload:
    // each tile has its own exponent section. Run the same per-tile face MOP,
    // then advance the unpack base register by the CB page stride before the
    // next tile. Non-BFP input can use one wider base address for the chunk.
    for (std::uint32_t tile = 0; tile < unit_dim; tile++)
    {
        fast_untilize_unpack::reset_zw_counters();
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        if (tile + 1 < unit_dim)
        {
            // Base address += SCRATCH_SEC0_val.
            if (use_context_0)
            {
                cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_address, cfg::Sec::S0, cfg::ScratchSec::Thread>();
            }
            else
            {
                cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_cntx1_address, cfg::Sec::S0, cfg::ScratchSec::Thread>();
            }
            // CFGSHIFTMASK updates the unpack base register for the next tile.
            // Keep the scheduling bubble local to the address update so the next
            // loop iteration can issue its UNPACR MOP without reasoning about the
            // two-cycle config write. ISA: CFGSHIFTMASK.md.
            hal::nop::thread();
        }
    }

    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
    hal_lib::switch_config_context(unp_cfg_context);
}

inline void _llk_unpack_fast_untilize_uninit_()
{
}

} // namespace ckernel
