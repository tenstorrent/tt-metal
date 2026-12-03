// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/fpu.h"
#include "hal/tensix_counters.h"
#include "llk_math_common.h"

// Uses ADDR_MOD_4 only ({srca=8, dest=8}), preserving matmul's ADDR_MOD 0,1,2
// and reduce's ADDR_MOD 2,3. ADDR_MOD_4 is a "don't care" — matmul restores it
// on next reinit. Assumes full 32x32 tile (4 faces, 8 rows each).
inline void _llk_math_eltwise_unary_datacopy_custom_(const std::uint32_t dest_index = 0)
{
    namespace cfg  = hal::cfg;
    namespace rwc  = hal::counters::rwc;
    namespace move = hal::move;

    constexpr hal_lib::addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, step_rows>();
    // Both fields of the word
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());
    hal_lib::reset_counters_abd_f();
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dest_index);

    constexpr move::Transfer<move::SrcA, move::Dst> srca_8_rows_to_dest {
        .from_row = 0, .to_row = 0, .number_of_rows = move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod4};
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++)
    {
        hal::fpu::MatrixUnit.transfer<srca_8_rows_to_dest>();
    }
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A}>();
}
