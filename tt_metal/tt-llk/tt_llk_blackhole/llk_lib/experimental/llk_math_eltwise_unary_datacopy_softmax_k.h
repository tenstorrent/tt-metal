// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "llk_math_common.h"

using namespace ckernel;

inline void _llk_math_eltwise_unary_datacopy_softmax_k_(const std::uint32_t dst_index)
{
    namespace move = hal::move;
    namespace rwc  = hal::counters::rwc;

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    // Copy row 0 from SrcB, then broadcast its first scalar into DEST row 8.
    hal::fpu::MatrixUnit.transfer<move::Transfer<move::SrcB, move::Dst> {
        .from_row = hal::move::face(0).row(0), .to_row = 0, .number_of_rows = move::rows::One, .address_modifier = hal::AddressModifier::AddrMod0}>();
    hal::fpu::MatrixUnit.transfer<move::Transfer<move::SrcB, move::Dst> {
        .from_row         = hal::move::face(0).row(0),
        .to_row           = 0,
        .number_of_rows   = move::rows::One,
        .broadcast        = move::Broadcast::Column0,
        .address_modifier = hal::AddressModifier::AddrMod0}>();
    rwc::set<rwc::MathCounter {.flip = rwc::Src::A | rwc::Src::B}>();

    hal_lib::clear_dst_reg_addr();
}

inline void _llk_math_eltwise_unary_datacopy_softmax_k_init_()
{
    namespace cfg = hal::cfg;

    constexpr hal_lib::addr_mod::Math step_dest_rows {.dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, step_dest_rows>();

    // Both fields of the word
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());
    hal_lib::reset_counters_abd_f();
}
