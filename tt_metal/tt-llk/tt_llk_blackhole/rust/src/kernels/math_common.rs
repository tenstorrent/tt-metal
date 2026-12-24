// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What the math kernels share (llk_math_common.h, hal_lib/math_common.h, cmath_common.h): the math thread's
//! configuration, its hand-over of Dst to the packer, where in Dst a tile goes, and the Src zero flag.
use core::sync::atomic::{AtomicU32, Ordering};

use crate::llk::helpers::addr_mod;
use crate::llk::helpers::cfg;
use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::defs::*;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::sync::{self, SEM_MATH_DONE, SEM_MATH_PACK, SEM_UNPACK_TO_DEST, THREAD_UNPACK, sem};

/// Which Dst bank math writes: 0 or 1 (ckernel::dest_offset_id).
static DEST_OFFSET_ID: AtomicU32 = AtomicU32::new(0);

/// The Src zero flag (ALU_ACC_CTRL_Zero_Flag_disabled_src) as last written, 0xff before the first write, and the
/// operand formats the compute default follows.
static SRC_ZERO_FLAG_HW: AtomicU32 = AtomicU32::new(0xff);
static SRC_ZERO_FLAG_SRCA_FMT: AtomicU32 = AtomicU32::new(0xff);
static SRC_ZERO_FLAG_SRCB_FMT: AtomicU32 = AtomicU32::new(0xff);

/// The first Dst row of the bank math writes.
#[inline(always)]
pub fn get_dest_buffer_base() -> u32 {
    if DEST_OFFSET_ID.load(Ordering::Relaxed) != 0 { DEST_REGISTER_HALF_SIZE } else { 0 }
}

// The Src zero flag -----------------------------------------------------------------------------------------------
//
// With the flag clear, a Src datum whose exponent is zero reads as zero; with it set, datums pass as they are. Every
// op sets the value it needs, and a value already there costs no instruction.

#[inline(never)]
fn apply_src_zero_flag(value: u32) {
    SRC_ZERO_FLAG_HW.store(value, Ordering::Relaxed);
    cfg::rmw(ALU_ACC_CTRL_Zero_Flag_disabled_src, value);
}

#[inline(always)]
fn configure_src_zero_flag(disable: bool) {
    let value = disable as u32;
    if SRC_ZERO_FLAG_HW.load(Ordering::Relaxed) != value {
        apply_src_zero_flag(value);
    }
}

/// The SrcB format the thread was configured for (ckernel::math::src_zero_flag_srcb_fmt), which is also the format the
/// SFPU reads Dst in; 0xff before the first `hw_configure`.
#[inline(always)]
pub fn srcb_format() -> u32 {
    SRC_ZERO_FLAG_SRCB_FMT.load(Ordering::Relaxed)
}

/// The flag as compute ops want it, from the operand formats: set only where a UInt16 operand needs its datums kept.
pub fn configure_default_zero_flag_state() {
    let uint16 = SRC_ZERO_FLAG_SRCA_FMT.load(Ordering::Relaxed) == format::UINT16
        || SRC_ZERO_FLAG_SRCB_FMT.load(Ordering::Relaxed) == format::UINT16;
    configure_src_zero_flag(uint16);
}

/// The flag as data movement wants it: set, so that -0.0 and integers pass unchanged.
pub fn configure_preserve_zero_flag_state() {
    configure_src_zero_flag(true);
}

/// The flag for a copy from a source of `src_dst_format`: set, but clear for the 8-bit float formats, whose zero
/// widens to a datum with a nonzero residue that only the zero substitution removes.
pub fn configure_copy_zero_flag_state(src_dst_format: u32) {
    let fmt = src_dst_format & 0x1f;
    configure_src_zero_flag(!(fmt == format::FP8_E4M3 || fmt == format::LF8));
}

// Configuration ---------------------------------------------------------------------------------------------------

/// Configures the math thread for an operation on operands of these formats (_llk_math_hw_configure_).
pub fn hw_configure(is_fp32_dest_acc_en: bool, srca_data_format: u32, srcb_data_format: u32) {
    // The SFPU reads SFPU_Fp32_enabled, so it drains too.
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_MATH | WAIT_SFPU });
    // ZEROACC finds the Dst bank by itself.
    cfg_rmw!(DEST_ACCESS_CFG_zeroacc_absolute_tile_mode, 0);
    let int8_math_enabled = is_int8_or_int32_format(srca_data_format) || is_int8_or_int32_format(srcb_data_format);
    // Three writes, as the C++ keeps them: one grouped write costs the math thread cycles.
    cfg::rmw(ALU_ACC_CTRL_INT8_math_enabled, int8_math_enabled as u32);
    cfg::rmw(ALU_ACC_CTRL_Fp32_enabled, is_fp32_dest_acc_en as u32);
    cfg::rmw(ALU_ACC_CTRL_SFPU_Fp32_enabled, is_fp32_dest_acc_en as u32);

    addr_mod::set_invariants();

    // No override of the SrcA and SrcB formats: the formats the unpacker left with each bank apply. The Dstacc
    // fields of the same word are the pack thread's.
    cfg_rmw!(
        ALU_FORMAT_SPEC_REG_SrcA_val.addr,
        ALU_FORMAT_SPEC_REG_SrcA_val.mask
            | ALU_FORMAT_SPEC_REG_SrcA_override.mask
            | ALU_FORMAT_SPEC_REG_SrcB_val.mask
            | ALU_FORMAT_SPEC_REG_SrcB_override.mask,
        0
    );

    SRC_ZERO_FLAG_SRCA_FMT.store(srca_data_format, Ordering::Relaxed);
    SRC_ZERO_FLAG_SRCB_FMT.store(srcb_data_format, Ordering::Relaxed);
    configure_default_zero_flag_state();
}

// Dst between math and pack -----------------------------------------------------------------------------------------

/// Takes Dst for this operation (_llk_math_pack_sync_init_): waits out earlier packs, and sets the semaphore math
/// and pack meet on to the number of sections Dst has.
pub fn pack_sync_init(dst_sync: DstSync) {
    sync::tensix_sync();
    while sync::semaphore_read(SEM_MATH_PACK) > 0 {}
    if dst_sync == DstSync::Full {
        tti!(SemInit { max_value: 1, init_value: 0, sem_sel: sem(SEM_MATH_PACK) });
    } else {
        tti!(SemInit { max_value: 2, init_value: 0, sem_sel: sem(SEM_MATH_PACK) });
    }
    DEST_OFFSET_ID.store(0, Ordering::Relaxed);
    tti!(SetC16 { reg: DEST_TARGET_REG_CFG_MATH_Offset.addr, value: 0 });
}

/// Holds math and the SFPU until the packer has freed a Dst section (_llk_math_wait_for_dest_available_).
#[inline(always)]
pub fn wait_for_dest_available() {
    tti!(SemWait { stall: STALL_MATH | STALL_SFPU | STALL_SYNC, sem_sel: sem(SEM_MATH_PACK), cond: SEM_WHILE_MAX });
}

/// Hands the section math filled to the packer (_llk_math_dest_section_done_); with two sections, math moves on to
/// the other one.
pub fn dest_section_done(dst_sync: DstSync) {
    tti!(StallWait { stall: STALL_SYNC, wait: WAIT_MATH | WAIT_SFPU });
    tti!(SemPost { sem_sel: sem(SEM_MATH_PACK) });
    if dst_sync == DstSync::Half {
        let id = 1 - DEST_OFFSET_ID.load(Ordering::Relaxed);
        DEST_OFFSET_ID.store(id, Ordering::Relaxed);
        tti!(StallWait { stall: STALL_CFG, wait: WAIT_MATH | WAIT_SFPU });
        if id == 0 {
            tti!(SetC16 { reg: DEST_TARGET_REG_CFG_MATH_Offset.addr, value: 0 });
        } else {
            tti!(SetC16 { reg: DEST_TARGET_REG_CFG_MATH_Offset.addr, value: DEST_REGISTER_HALF_SIZE });
        }
    }
}

/// Where in Dst math writes the 32x32 tile `tile_index` of its section.
#[inline(always)]
pub fn set_dst_write_addr(tile_index: u32) {
    cfg::setc16(DEST_TARGET_REG_CFG_MATH_Offset.addr, (tile_index << 6) + get_dest_buffer_base());
}

/// The same for a tile the unpacker writes to Dst: the row goes to the unpack thread's mailbox.
#[inline(always)]
pub fn send_dst_write_addr_to_unpack(tile_index: u32) {
    sync::mailbox_write(THREAD_UNPACK, (tile_index << 6) + get_dest_buffer_base());
}

/// The row counters of SrcA, SrcB and Dst, and the fidelity phase, to zero (hal_lib::reset_counters_abd_f).
#[inline(always)]
pub fn reset_counters() {
    tti!(SetRwc {
        flip: FLIP_NONE,
        cr: 0,
        dst: 0,
        srcb: 0,
        srca: 0,
        set: RWC_SRCA | RWC_SRCB | RWC_DST | RWC_FIDELITY
    });
}

/// The Dst row counter back to the tile's first row.
#[inline(always)]
pub fn clear_dst_reg_addr() {
    tti!(SetRwc { flip: FLIP_NONE, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_DST });
}

// Unpack to Dst ------------------------------------------------------------------------------------------------------

/// Tells the unpacker that math is done with Dst for the tile before (hal_lib::math_unpack_to_dest_math_ready), and
/// waits until the post has taken effect.
pub fn unpack_to_dest_math_ready() {
    tti!(SemWait { stall: STALL_SYNC, sem_sel: sem(SEM_MATH_DONE), cond: SEM_WHILE_MAX });
    tti!(StallWait { stall: STALL_SYNC, wait: WAIT_MATH | WAIT_SFPU });
    tti!(SemPost { sem_sel: sem(SEM_MATH_DONE) });
    while sync::semaphore_read(SEM_MATH_DONE) == 0 {}
    sync::semaphore_get(SEM_MATH_DONE);
}

/// Holds this thread's semaphore instructions until the unpacker has written its tile to Dst, then takes the tile.
pub fn unpack_to_dest_tile_ready() {
    tti!(SemWait { stall: STALL_SYNC, sem_sel: sem(SEM_UNPACK_TO_DEST), cond: SEM_WHILE_ZERO });
    tti!(StallWait { stall: STALL_SYNC, wait: WAIT_MATH | WAIT_SFPU });
    tti!(SemGet { sem_sel: sem(SEM_UNPACK_TO_DEST) });
}
