// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "hal/counters/adc.h"
#include "hal/sync.h"
#include "hal/unpack.h"
#include "hal/utils/operation.h"

// The custom_mm UNPACR encodings and the counter reset, shared by llk_unpack_AB_custom_mm.h and
// llk_unpack_AB_compressed_custom_mm.h.
namespace hal_lib
{

// A full weight tile into SrcA, no counter increments, set dvalid.
inline constexpr hal::Operation custom_mm_unpack_a = hal::unpack::Unpacker0.operation().transfer(hal::unpack::Transfer {
    .context = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

// First SrcB face, CH0 Z += 1 and CH1 Z += 1, keep the bank.
inline constexpr hal::Operation custom_mm_unpack_b_face0 = hal::unpack::Unpacker1.operation().transfer(hal::unpack::Transfer {
    .increments = {.channel0 = {.z = 1}, .channel1 = {.z = 1}},
    .context    = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff    = hal::unpack::SrcHandoff::Keep,
});

// Second SrcB face, CH0 Y += 1 and CH1 Z += 3 (wraps back to row 0), set dvalid.
inline constexpr hal::Operation custom_mm_unpack_b_face1 = hal::unpack::Unpacker1.operation().transfer(hal::unpack::Transfer {
    .increments = {.channel0 = {.y = 1}, .channel1 = {.z = 3}},
    .context    = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

// Z and W of both channels, then Y of both channels, for both unpackers.
inline __attribute__((always_inline)) void custom_mm_reset_unpack_counters()
{
    namespace adc = hal::counters::adc;
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
    adc::set<adc::AddrCounter {.channel0 = {.y = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
}

// Zero both SrcB banks once both are free. It must run alone: a both-bank SrcB clear drops SrcA writes that
// unpacker 0 makes while it runs.
inline __attribute__((always_inline)) void custom_mm_clear_srcb_both_banks()
{
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::Unpacker0Idle | sync::StallCondition::Unpacker1Idle>();
    hal::unpack::experimental::clear_both_banks<hal::unpack::experimental::BothBanksClear {}>(hal::unpack::Unpacker1);
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::Unpacker1Idle>();
}

} // namespace hal_lib
