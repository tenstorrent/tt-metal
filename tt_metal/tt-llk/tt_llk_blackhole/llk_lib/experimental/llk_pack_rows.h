// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "cpack_common.h"

// Packs of single 1x32 rows from DEST to L1, a row's two 16-datum halves (faces 0 and 1) with one PACR each, under a
// pack init for a [1, 32] tile (weighted_reduce_pack's). The packer ADC Y picks the DEST row; a run of row packs steps
// the packer's L1 destination by a fixed row step between rows. Pack thread only.

namespace ckernel
{

// Sets the packer ADC Y (the DEST row the next PACR reads) to y and X to 0.
template <std::uint32_t y>
inline __attribute__((always_inline)) void _llk_pack_set_row_()
{
    TTI_SETADCXY(p_setadc::PAC, 0, 0, y, 0, 0b0010);
}

// Sets the packer ADC Y to a runtime row y and X to 0.
inline __attribute__((always_inline)) void _llk_pack_set_row_(const std::uint32_t y)
{
    TT_SETADCXY(p_setadc::PAC, 0, 0, y, 0, 0b0010);
}

// One row's two PACRs, as weighted_reduce_pack issues them, the second ending the pack. NextAddrMod ADDR_MOD_1 leaves
// the ADC Y and Z at 0 (and resets Z here); a row-run mode (_llk_pack_row_run_addrmod_) instead moves Y to the next
// row and clears Z, so the next row pack writes no ADC.
template <std::uint32_t NextAddrMod = ADDR_MOD_1>
inline __attribute__((always_inline)) void _llk_pack_row_pacrs_()
{
    TTI_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_NORMAL_MODE,
        ADDR_MOD_3,
        p_pacr::ADDR_CNT_CTXT_0,
        p_pacr::P_ZERO_OUTPUT_DISABLED,
        p_pacr::SINGLE_INTF_ACTIVE,
        0,
        0,
        0,
        0,
        0);
    TTI_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_NORMAL_MODE,
        NextAddrMod,
        p_pacr::ADDR_CNT_CTXT_0,
        p_pacr::P_ZERO_OUTPUT_DISABLED,
        p_pacr::SINGLE_INTF_ACTIVE,
        0,
        0,
        0,
        0,
        1);
    if constexpr (NextAddrMod == ADDR_MOD_1)
    {
        TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    }
}

// A run of row packs borrows ADDR_MOD_2, the default pack MOP's face step, as its row step: Y += YStep, Z cleared. The
// packer must be done with the PACRs that read the slot before it changes.
template <std::uint32_t YStep>
inline __attribute__((always_inline)) void _llk_pack_row_run_addrmod_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    addr_mod_pack_t {.y_src = {.incr = YStep}, .z_src = {.incr = 0, .clr = 1}}.set(ADDR_MOD_2);
}

// ADDR_MOD_2 back to _llk_pack_configure_addrmod_<PackMode::Default>'s, for the next pack MOP.
inline __attribute__((always_inline)) void _llk_pack_restore_default_addrmod_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    addr_mod_pack_t {.y_src = {.incr = 0, .clr = 1, .cr = 0}, .z_src = {.incr = 1, .clr = 0}}.set(ADDR_MOD_2);
}

// Loads the packer's L1 row step (SCRATCH_SEC2, in 16 B words) that _llk_pack_step_l1_dest_ adds, as
// _llk_pack_untilize_init_ loads its row offset.
inline __attribute__((always_inline)) void _llk_pack_set_l1_dest_step_(const std::uint32_t step)
{
    TT_SETDMAREG(0, LOWER_HALFWORD(step), 0, LO_16(p_gpr_pack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(step), 0, HI_16(p_gpr_pack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::TMP0, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_NOP;
}

// Moves the packer's L1 destination one row step on. Each PACR latches the destination at its start, so the step can
// come straight after the last row's PACRs; one instruction must sit between it and the next PACR that reads it.
inline __attribute__((always_inline)) void _llk_pack_step_l1_dest_()
{
    TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
}

// Sets the packer's L1 destination to addr (16 B words) for the first row of a run.
inline __attribute__((always_inline)) void _llk_pack_set_l1_dest_(const std::uint32_t addr)
{
    packer::program_packer_destination(addr);
}

} // namespace ckernel
