// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"

// Named Tensix stalls, DEST offsets, counters and clears that kernels issue between LLK calls. Each function is
// one or two instructions; call it from the thread its name gives, inside that thread's MATH(( )) / PACK(( )) /
// UNPACK(( )) wrapper.

namespace ckernel
{

// ---- Stalls on the SFPU ------------------------------------------------------------------------------------------

// PACK waits until the SFPU has retired every instruction issued so far, so a pack reads the SFPU's DEST writes.
inline void _llk_pack_wait_for_sfpu_()
{
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

// MATH waits until the SFPU has retired every instruction issued so far.
inline void _llk_math_wait_for_sfpu_()
{
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// The SFPU waits until MATH has handed a DEST section to PACK (the MATH_PACK semaphore is nonzero). Use it when PACK
// owns the SFPU and runs SFPU work on a section MATH just committed.
inline void _llk_sfpu_wait_for_math_dest_()
{
    TTI_SEMWAIT(p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
}

// PACK's TDMA and config writes wait until MATH has handed a DEST section to PACK. Unlike
// _llk_packer_wait_for_math_done_, the mask names STALL_CFG, not STALL_SYNC: it guards the DEST-offset write
// (_llk_set_math_dest_offset_ to the packer's section) that PACK issues before its SFPU work on that section.
inline void _llk_pack_cfg_wait_for_math_dest_()
{
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
}

// ---- Stalls on the packer ----------------------------------------------------------------------------------------

// PACK waits until its own earlier packs have finished.
inline void _llk_pack_wait_for_pack_()
{
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK);
}

// ---- Stalls before a config write --------------------------------------------------------------------------------

// Config writes wait until MATH is idle.
inline void _llk_cfg_wait_for_math_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
}

// Config writes wait until both unpackers are idle.
inline void _llk_cfg_wait_for_unpack_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
}

// Config writes wait until unpacker 0 is idle.
inline void _llk_cfg_wait_for_unpack0_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
}

// Config writes wait until the packer is idle.
inline void _llk_cfg_wait_for_pack_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
}

// Config writes wait until THCON is idle.
inline void _llk_cfg_wait_for_thcon_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
}

// The unpackers wait until this thread's earlier config writes have landed.
inline void _llk_unpack_wait_for_cfg_()
{
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
}

// ---- DEST offset and fidelity ------------------------------------------------------------------------------------

// Points the issuing thread's FPU / SFPU DEST accesses at dest_offset (rows, DEST_TARGET_REG_CFG_MATH_Offset). PACK
// running SFPU work on the section it is about to pack passes packer::get_packer_dest_offset().
inline void _llk_set_math_dest_offset_(const std::uint32_t dest_offset)
{
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dest_offset);
}

// Sets the math fidelity phase the next MVMULs start from.
inline void _llk_set_fidelity_phase_(const std::uint32_t phase)
{
    TT_SETC16(FIDELITY_BASE_Phase_ADDR32, phase);
}

// Rewinds the issuing thread's DEST read/write counter to row 0, leaving the SrcA/SrcB counters alone.
inline void _llk_reset_dest_counter_()
{
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// ---- DEST clears (MATH) ------------------------------------------------------------------------------------------

// Zeroes all of DEST, through ADDR_MOD_7. Under half sync this also wipes the half PACK owns.
template <bool fp32_dest>
inline void _llk_math_clear_dest_()
{
    TTI_ZEROACC(p_zeroacc::CLR_ALL, fp32_dest, 0, ADDR_MOD_7, 0);
}

// Zeroes one half of DEST (dest_half 0 or 1), through ADDR_MOD_7.
template <bool fp32_dest>
inline void _llk_math_clear_dest_half_(const std::uint32_t dest_half)
{
    TT_ZEROACC(p_zeroacc::CLR_HALF, fp32_dest, 0, ADDR_MOD_7, dest_half);
}

// ---- Packer and unpacker geometry --------------------------------------------------------------------------------

// Sets how many datums of each face row the packer reads (its X end), 1 to FACE_C_DIM.
template <std::uint32_t row_datums>
inline void _llk_pack_set_row_datums_()
{
    static_assert(row_datums >= 1 && row_datums <= FACE_C_DIM, "packer row datums must be 1 to FACE_C_DIM");
    TTI_SETADCXX(p_setadc::PAC, row_datums - 1, 0x0);
}

// Turns unpacker 0's in-face 16x16 transpose off once its earlier unpacks finish.
inline void _llk_unpack_srca_transpose_off_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
}

} // namespace ckernel
