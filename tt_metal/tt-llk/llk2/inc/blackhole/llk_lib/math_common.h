// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What every FPU op's configure programs first: the Dest mode, signed math off, no Src format override, and the
// two address modifiers every math op shares (7: no step, 6: Dest += 2). Not an op on its own.

#include <cstdint>

#include "hal/sync.h"
#include "llk_lib/configured.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/issue.h"

namespace llk::llk_lib
{

// No math or SFPU instruction may still read the config being changed.
inline __attribute__((always_inline)) void math_configure_stall()
{
#if !defined(LLK2_ABL_MS) // timing ablation: no math / SFPU idle wait before a math configure
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SfpuIdle>();
#endif
}

template <bool DestFp32, bool IntMath = false>
inline __attribute__((always_inline)) void math_configure_common()
{
    configured::forget(); // every FPU op's configure starts here
    math_configure_stall();

    platform::set_math_addr_mod(ckernel::ADDR_MOD_7, 0, 0, 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);

    platform::rmw<LLK2_FIELD(DEST_ACCESS_CFG_zeroacc_absolute_tile_mode)>(0);
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_INT8_math_enabled)>(IntMath ? 1 : 0);
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_Fp32_enabled)>(DestFp32 ? 1 : 0);
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_SFPU_Fp32_enabled)>(DestFp32 ? 1 : 0);
    // Src formats are inferred from the unpacker's: no override.
    platform::rmw<platform::state_field<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32, 0, 0x3ff>>(0);
}

// What a skipped FPU configure still does (configured state, llk_lib/configured.h): the Src/Dest counters and the
// fidelity phase from zero, as every FPU configure ends.
inline __attribute__((always_inline)) void math_configured_counters_reset()
{
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
}

// An FPU op's configure: the common part, or (Common false: configured state, the thread holds this common part)
// only the wait before the op's own part.
template <bool Common, bool DestFp32, bool IntMath = false>
inline __attribute__((always_inline)) void math_configure_common_or_stall()
{
    if constexpr (Common)
    {
        math_configure_common<DestFp32, IntMath>();
    }
    else
    {
        math_configure_stall();
    }
}

// The common part's tag (configured state, two-part form): one per Dest mode and integer math switch.
template <bool DestFp32, bool IntMath>
inline char math_common_configured_tag = 0;

// The Src zero flag: 1 keeps Src zeros as they are (data movement), 0 substitutes them (compute).
inline __attribute__((always_inline)) void math_src_zero_flag(const std::uint32_t keep)
{
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_Zero_Flag_disabled_src)>(keep);
}

// Math writes Dest at this row (Dest row units of 16 datums, as 1.0 counts them in both Dest modes).
inline __attribute__((always_inline)) void math_dest_row(const std::uint32_t row)
{
    platform::setc16<DEST_TARGET_REG_CFG_MATH_Offset_ADDR32>(row);
}

} // namespace llk::llk_lib
