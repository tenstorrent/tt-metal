// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_unpack_AB.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

using namespace ckernel;

/*************************************************************************
 * LLK MUL REDUCE SCALAR UNPACK - Unpacker operations for fused mul+reduce
 *************************************************************************/

namespace hal_lib
{
namespace mul_reduce_scalar
{

// Config context the multiply tiles use. @ref _llk_unpack_mul_reduce_scalar_init_ leaves the context of the
// two-context handshake at 0, so the next op on the handshake stores its base addresses to the other context.
inline constexpr std::uint8_t tile_config_context = 1;

// Upper halves of the two base address GPRs as last written, plus 1; 0 before the first write. An L1 address counts
// 16-byte words, so the sum does not wrap. A type of its own: a store to the instruction buffer cannot alias it, and
// a tile loop keeps it in a register.
enum class BaseAddressHigh : std::uint32_t
{
};
inline BaseAddressHigh written_base_address_high {};

} // namespace mul_reduce_scalar
} // namespace hal_lib

/**
 * @brief Initialize the unpacker for the multiply tiles of mul_reduce_scalar
 *
 * Programs the two-operand unpack of @ref _llk_unpack_AB_init_ with no broadcast and no transpose, on the config
 * context that @ref _llk_unpack_mul_reduce_scalar_tile_ writes.
 *
 * @param tensor_shape_a: Tensor shape of source A
 * @param tensor_shape_b: Tensor shape of source B
 * @note Call before the first @ref _llk_unpack_mul_reduce_scalar_tile_ of every reduction, with no other unpack
 *       op between this call and @ref _llk_unpack_mul_reduce_scalar_switch_to_reduce_.
 * @ref _llk_math_eltwise_mul_reduce_scalar_init_ is the matching init on the math thread.
 */
inline void _llk_unpack_mul_reduce_scalar_init_(const ckernel::TensorShape tensor_shape_a, const ckernel::TensorShape tensor_shape_b)
{
    _llk_unpack_AB_init_<BroadcastType::NONE, hal_lib::mul_reduce_scalar::tile_config_context>(tensor_shape_a, tensor_shape_b, ckernel::Transpose::None);

    // The tile UNPACRs name their config context, and the context offset adds to it: clear the offset that an op
    // on the two-context handshake leaves at 1 after every other call. That op used context 0, which the next op on
    // the handshake now stores to again, so it has to finish first.
    if (unp_cfg_context != 0)
    {
        hal_lib::wait_for_idle();
        hal_lib::reset_config_context();
    }
}

/**
 * @brief Unpack one pair of multiply tiles from L1 memory into SrcA and SrcB
 *
 * Writes both base addresses through the Tensix stream and runs the MOP. The stream orders the addresses with the
 * UNPACRs of this tile and of the tile before, so the call does not wait for a free unpack config context.
 *
 * @param address_a: L1 memory address of source A tile
 * @param address_b: L1 memory address of source B tile
 * @note Call @ref _llk_unpack_mul_reduce_scalar_init_ before the first tile of a reduction and
 *       @ref _llk_unpack_mul_reduce_scalar_switch_to_reduce_ after the last one, with no other unpack op in between:
 *       the tiles are not counted in UNPACK_SYNC until the switch.
 * @ref _llk_math_eltwise_mul_reduce_scalar_ on the math thread consumes the SrcA/SrcB tiles unpacked here.
 */
inline void _llk_unpack_mul_reduce_scalar_tile_(const std::uint32_t address_a, const std::uint32_t address_b)
{
    namespace adc    = hal::counters::adc;
    namespace cfg    = hal::cfg;
    namespace scalar = hal::scalar;
    namespace op     = hal_lib::mul_reduce_scalar;

    constexpr auto base_a = hal::gpr<p_gpr_unpack::SRCA_BASE_ADDR>();
    constexpr auto base_b = hal::gpr<p_gpr_unpack::SRCB_BASE_ADDR>();

    LLK_ASSERT(is_valid_L1_address(address_a), "L1 address_a must be in valid L1 memory region");
    LLK_ASSERT(is_valid_L1_address(address_b), "L1 address_b must be in valid L1 memory region");
    LLK_ASSERT(unp_cfg_context == 0, "an unpack op on the two-context handshake ran after _llk_unpack_mul_reduce_scalar_init_");

    // An UNPACR takes its configuration at the Wait Gate (UNPACR_Regular.md, "Instruction scheduling"), so a base
    // address written from the stream cannot reach the UNPACRs queued ahead of it.
    scalar::set_low(base_a, address_a & 0xffffu);
    scalar::set_low(base_b, address_b & 0xffffu);
    // The tiles of a buffer share the upper halves: write them when they change.
    const op::BaseAddressHigh high {1u + ((address_a >> 16) | (address_b & 0xffff0000u))};
    if (high != op::written_base_address_high) [[unlikely]]
    {
        scalar::set_high(base_a, address_a >> 16);
        scalar::set_high(base_b, address_b >> 16);
        op::written_base_address_high = high;
    }
    // WRCFG reads the GPRs at another unit than the one writing them (ScalarUnit.md).
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    cfg::write<
        cfg::Access::TensixCfgUnit,
        cfg::Unpacker[0].Cntx[op::tile_config_context].Base,
        cfg::Sec::S0,
        cfg::GprTransferSize::Bits32,
        cfg::WrcfgCompletion::Deferred>(base_a);
    cfg::write<
        cfg::Access::TensixCfgUnit,
        cfg::Unpacker[1].Cntx[op::tile_config_context].Base,
        cfg::Sec::S0,
        cfg::GprTransferSize::Bits32,
        cfg::WrcfgCompletion::Deferred>(base_b);

    // Reset Z and W of both unpackers, channels 0 and 1. It is also the instruction WRCFG needs between itself and
    // the UNPACRs that read what it wrote (WRCFG.md).
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

/**
 * @brief Switch UNPACK state for mul_reduce_scalar reduce phase
 *
 * Prepares for the reduce phase where the math thread reuses destination
 * registers as source operands. Resets UNPACK counters, signals context switch,
 * and sets DVALID flags for srcA and srcB.
 *
 * Must be called after multiply phase and before reduce phase.
 *
 * @note Counts the reduction in UNPACK_SYNC: the post is a RISC store and the release is queued behind the tiles of
 *       @ref _llk_unpack_mul_reduce_scalar_tile_, so wait_for_next_context and wait_for_idle wait for them.
 */
inline void _llk_unpack_mul_reduce_scalar_switch_to_reduce_()
{
    namespace adc = hal::counters::adc;

    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
    // semaphore_post(semaphore::UNPACK_SYNC) (MMIO)
    hal::sync::semaphore::post<hal::sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
    // Stall_Clr_Cntrl=1: wait on Unpackers[i].SrcBank -- the bank actually cleared and published --
    // not MatrixUnit.Src?Bank, which is a different bank once double-buffering reaches steady state.
    hal::unpack::Unpacker0.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
    hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
    // Release the unpack context: consume one UNPACK_SYNC post.
    hal::sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
}
