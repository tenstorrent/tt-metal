// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What the unpack kernels share (llk_unpack_common.h and hal_lib/unpack_common.h): the unpackers' configuration,
//! the two config contexts a TRISC alternates between so that it can set up the next tile while one is in flight,
//! and the handshake of a tile that goes to Dst directly.
use core::sync::atomic::{AtomicU32, Ordering};

use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::cfg::{self, Field};
use crate::llk::helpers::defs::*;
use crate::llk::helpers::hw::{cfg_wr, gpr_sync, gpr_wr, push};
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::scalar;
use crate::llk::helpers::sync::{self, MUTEX_REG_RMW, SEM_UNPACK_SYNC, SEM_UNPACK_TO_DEST, THREAD_MATH, sem};

/// The config context the next unpack uses: 0 or 1.
static UNP_CFG_CONTEXT: AtomicU32 = AtomicU32::new(0);

#[inline(always)]
pub fn unp_cfg_context() -> u32 {
    UNP_CFG_CONTEXT.load(Ordering::Relaxed)
}

// The tile descriptor (THCON_SEC0_REG0, two words here) by field; cfg_defines.h has it as one 128-bit field.
const TILE_DESC_IN_DATA_FORMAT: Field = Field { addr: THCON_SEC0_REG0_TileDescriptor.addr, shamt: 0, mask: 0xf };
const TILE_DESC_UNCOMPRESSED: Field = Field { addr: THCON_SEC0_REG0_TileDescriptor.addr, shamt: 4, mask: 0x10 };
pub const TILE_DESC_X_DIM: Field = Field { addr: THCON_SEC0_REG0_TileDescriptor.addr, shamt: 16, mask: 0xffff_0000 };
const TILE_DESC_Y_DIM: Field = Field { addr: THCON_SEC0_REG0_TileDescriptor.addr + 1, shamt: 0, mask: 0xffff };
pub const TILE_DESC_Z_DIM: Field =
    Field { addr: THCON_SEC0_REG0_TileDescriptor.addr + 1, shamt: 16, mask: 0xffff_0000 };

/// SrcA's channel 1 (register side) strides in bytes, from the format it is unpacked to: a datum, a face row, a face.
pub const fn canonical_unp_a_x_stride(unpack_dst_format: u32) -> u32 {
    datum_size_in_bytes(unpack_dst_format)
}

pub const fn canonical_unp_a_y_stride(unpack_dst_format: u32) -> u32 {
    FACE_R_DIM * canonical_unp_a_x_stride(unpack_dst_format)
}

pub const fn canonical_unp_a_z_stride(unpack_dst_format: u32) -> u32 {
    FACE_C_DIM * FACE_R_DIM * canonical_unp_a_x_stride(unpack_dst_format)
}

/// Waits until fewer than `num_contexts` config contexts are in use.
#[inline(always)]
pub fn wait_for_next_context(num_contexts: u32) {
    while sync::semaphore_read(SEM_UNPACK_SYNC) >= num_contexts {}
}

/// Waits until the unpacker has released every context: nothing of this thread's is in flight.
#[inline(always)]
pub fn wait_for_idle() {
    while sync::semaphore_read(SEM_UNPACK_SYNC) > 0 {}
}

/// The other context for the next tile.
#[inline(always)]
pub fn switch_config_context() {
    let context = 1 - unp_cfg_context();
    UNP_CFG_CONTEXT.store(context, Ordering::Relaxed);
    // CfgContextOffset_0 and CfgContextOffset_1, the two unpackers' context, in one thread word
    if context == 0 {
        tti!(SetC16 { reg: UNPACK_MISC_CFG_CfgContextOffset_0.addr, value: 0x0000 });
    } else {
        tti!(SetC16 { reg: UNPACK_MISC_CFG_CfgContextOffset_0.addr, value: 0x0101 });
    }
}

#[inline(always)]
pub fn reset_config_context() {
    UNP_CFG_CONTEXT.store(0, Ordering::Relaxed);
    tti!(SetC16 { reg: UNPACK_MISC_CFG_CfgContextOffset_0.addr, value: 0x0000 });
}

/// The L1 address unpacker 0 reads from in the current context (in 16-byte words, as the test's operands give it).
#[inline(always)]
pub fn set_unpacker0_base(address: u32) {
    let base = if unp_cfg_context() == 0 { THCON_SEC0_REG3_Base_address } else { THCON_SEC0_REG3_Base_cntx1_address };
    cfg_wr(base.addr, address);
}

/// The X range of the `adcs` unpackers: one face of `face_r_dim` rows.
#[inline(always)]
pub fn config_unpacker_x_end(adcs: Adcs, face_r_dim: u32) {
    llk_assert!(matches!(face_r_dim, 1 | 2 | 4 | 8 | 16));
    let rows = if matches!(face_r_dim, 1 | 2 | 4 | 8) { face_r_dim } else { FACE_R_DIM };
    push(SetAdcXx { adcs, x_end: rows * FACE_C_DIM - 1, x_start: 0 });
}

/// Configures both unpackers for an operation (hal_lib::configure_unpack_AB): formats, tile shape, strides, and the
/// first context. Call once before the op's init; nothing of this thread's may be in flight after it returns from
/// its first wait.
pub fn configure_unpack_ab(
    unp_a_src_format: u32,
    unp_b_src_format: u32,
    unp_a_dst_format: u32,
    unp_b_dst_format: u32,
    unp_a_face_r_dim: u32,
    unp_b_face_r_dim: u32,
    transpose_xy_srca_en: bool,
    unp_a_num_faces: u32,
    unp_b_num_faces: u32,
) {
    llk_assert!(matches!(unp_a_num_faces, 1 | 2 | 4));
    llk_assert!(matches!(unp_b_num_faces, 1 | 2 | 4));

    // The config words below are stored by the RISC, which no instruction orders: the unpackers are done first.
    wait_for_idle();

    // Unpacker counters to zero: channel 0 X and Y and channel 1 Y, then Z and W of both channels.
    tti!(SetAdcXy {
        adcs: ADC_UNPACK0 | ADC_UNPACK1,
        ch1_y: 0,
        ch1_x: 0,
        ch0_y: 0,
        ch0_x: 0,
        set: CH0_X | CH0_Y | CH1_Y
    });
    tti!(SetAdcZw {
        adcs: ADC_UNPACK0 | ADC_UNPACK1,
        ch1_w: 0,
        ch1_z: 0,
        ch0_w: 0,
        ch0_z: 0,
        set: CH0_Z | CH0_W | CH1_Z | CH1_W
    });

    let unp_a_src = masked_data_format(unp_a_src_format);
    let unp_b_src = masked_data_format(unp_b_src_format);
    let unp_a_dst = masked_data_format(unp_a_dst_format);
    let unp_b_dst = masked_data_format(unp_b_dst_format);

    // Channel 1 Z strides: a 16-row face in the register, whatever the operand's face height.
    cfg_wr(
        UNP0_ADDR_CTRL_ZW_REG_1_Zstride.addr,
        UNP0_ADDR_CTRL_ZW_REG_1_Zstride.place(FACE_C_DIM * FACE_R_DIM * datum_size_in_bytes(unp_a_dst)),
    );
    cfg_wr(
        UNP1_ADDR_CTRL_ZW_REG_1_Zstride.addr,
        UNP1_ADDR_CTRL_ZW_REG_1_Zstride.place(FACE_C_DIM * FACE_R_DIM * datum_size_in_bytes(unp_b_dst)),
    );
    cfg::rmw(UNP0_ADDR_CTRL_XY_REG_1_Ystride, canonical_unp_a_y_stride(unp_a_dst));

    // The ALU word is shared with the other threads' read-modify-writes.
    tti!(AtGetM { mutex: MUTEX_REG_RMW });
    // No stochastic rounding (Fpu, Gasket, Packer), and the sources' signedness: one write per byte of the word.
    cfg::rmw_word(
        ALU_ROUNDING_MODE_Fpu_srnd_en.addr,
        ALU_ROUNDING_MODE_Fpu_srnd_en.mask
            | ALU_ROUNDING_MODE_Gasket_srnd_en.mask
            | ALU_ROUNDING_MODE_Packer_srnd_en.mask
            | ALU_FORMAT_SPEC_REG0_SrcAUnsigned.mask
            | ALU_FORMAT_SPEC_REG0_SrcBUnsigned.mask,
        ALU_FORMAT_SPEC_REG0_SrcAUnsigned.place((unp_a_src_format == format::UINT8) as u32)
            | ALU_FORMAT_SPEC_REG0_SrcBUnsigned.place((unp_b_src_format == format::UINT8) as u32),
    );
    cfg::rmw(THCON_SEC0_REG1_Unp_LF8_4b_exp, is_fp8_e4m3(unp_a_src_format) as u32);
    cfg::rmw(THCON_SEC0_REG1_Unp_LF8_4b_exp.thcon_sec(1), is_fp8_e4m3(unp_b_src_format) as u32);
    tti!(AtRelM { mutex: MUTEX_REG_RMW });

    // Tile descriptors: uncompressed input. Unpacker 0 takes its X dim per context (below), unpacker 1 from here.
    let desc = THCON_SEC0_REG0_TileDescriptor.addr;
    cfg_wr(
        desc,
        TILE_DESC_IN_DATA_FORMAT.place(unp_a_src) | TILE_DESC_UNCOMPRESSED.place(1) | TILE_DESC_X_DIM.place(0),
    );
    cfg_wr(desc + 1, TILE_DESC_Y_DIM.place(1) | TILE_DESC_Z_DIM.place(unp_a_num_faces));
    cfg_wr(
        desc + 48,
        TILE_DESC_IN_DATA_FORMAT.place(unp_b_src)
            | TILE_DESC_UNCOMPRESSED.place(1)
            | TILE_DESC_X_DIM.place(unp_b_face_r_dim * FACE_C_DIM),
    );
    cfg_wr(desc + 49, TILE_DESC_Y_DIM.place(1) | TILE_DESC_Z_DIM.place(unp_b_num_faces));

    // Unpacker config: output format, throttle mode 2, and no zero compression in any of the eight contexts.
    const UNCOMPRESS_ALL: u32 = 0x000f_000f;
    let config = THCON_SEC0_REG2_Out_data_format.addr;
    cfg_wr(
        config,
        THCON_SEC0_REG2_Out_data_format.place(unp_a_dst)
            | THCON_SEC0_REG2_Throttle_mode.place(2)
            | THCON_SEC0_REG2_Haloize_mode.place(transpose_xy_srca_en as u32),
    );
    cfg_wr(config + 1, UNCOMPRESS_ALL);
    cfg_wr(config + 48, THCON_SEC0_REG2_Out_data_format.place(unp_b_dst) | THCON_SEC0_REG2_Throttle_mode.place(2));
    cfg_wr(config + 49, UNCOMPRESS_ALL);

    // Each context's destination address in SrcA: the fixed offset of 4 * 16; a face of no rows goes to an unused
    // location.
    let dest_address = if unp_a_face_r_dim == 0 { 22 * 16 } else { 4 * 16 };
    cfg_wr(
        THCON_SEC0_REG5_Dest_cntx0_address.addr,
        THCON_SEC0_REG5_Dest_cntx0_address.place(dest_address) | THCON_SEC0_REG5_Dest_cntx1_address.place(dest_address),
    );
    // Unpacker 0's X dim per context: the face size in L1.
    let face_dim = unp_a_face_r_dim * FACE_C_DIM;
    cfg_wr(
        THCON_SEC0_REG5_Tile_x_dim_cntx0.addr,
        THCON_SEC0_REG5_Tile_x_dim_cntx0.place(face_dim) | THCON_SEC0_REG5_Tile_x_dim_cntx1.place(face_dim),
    );

    // Face sizes of partial faces in both halves of a GPR, for WRCFG into the word above.
    const FACE_DIM_16X16: u32 = FACE_R_DIM * FACE_C_DIM;
    gpr_wr(gpr_unpack::FACE_DIM_8X16, (FACE_DIM_16X16 / 2) | (FACE_DIM_16X16 / 2) << 16);
    gpr_wr(gpr_unpack::FACE_DIM_4X16, (FACE_DIM_16X16 / 4) | (FACE_DIM_16X16 / 4) << 16);
    gpr_wr(gpr_unpack::FACE_DIM_2X16, (FACE_DIM_16X16 / 8) | (FACE_DIM_16X16 / 8) << 16);
    gpr_wr(gpr_unpack::FACE_DIM_1X16, (FACE_DIM_16X16 / 16) | (FACE_DIM_16X16 / 16) << 16);
    gpr_sync(gpr_unpack::FACE_DIM_1X16);

    // The unpacker's output address picks the SrcA row.
    tti!(SetC16 { reg: SRCA_SET_Base.addr, value: SRCA_SET_SetOvrdWithAddr.place(1) });
    // Channel 1's counters add to the context's destination address: face by face into SrcA.
    cfg_wr(UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr.addr, UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr.place(1));

    reset_config_context();
}

/// Configures the unpackers for an operation (_llk_unpack_hw_configure_).
pub fn hw_configure(
    unp_a_src_format: u32,
    unp_b_src_format: u32,
    unp_a_dst_format: u32,
    unp_b_dst_format: u32,
    unp_a_face_r_dim: u32,
    unp_b_face_r_dim: u32,
    unp_a_num_faces: u32,
    unp_b_num_faces: u32,
) {
    configure_unpack_ab(
        unp_a_src_format,
        unp_b_src_format,
        unp_a_dst_format,
        unp_b_dst_format,
        unp_a_face_r_dim,
        unp_b_face_r_dim,
        false,
        unp_a_num_faces,
        unp_b_num_faces,
    );
    // No tile sizes: the operands' addresses come tile by tile.
    scalar::set_low(gpr_unpack::TILE_SIZE_A, 0);
    scalar::set_low(gpr_unpack::TILE_SIZE_B, 0);
}

/// The Z stride word of unpacker 0's channel 1, through a GPR: in order with the unpacks around it.
#[inline(always)]
fn write_canonical_z_stride(unpack_dst_format: u32) {
    scalar::set_low(
        gpr_unpack::TMP_LO,
        UNP0_ADDR_CTRL_ZW_REG_1_Zstride.place(canonical_unp_a_z_stride(unpack_dst_format)) & 0xffff,
    );
    cfg::wrcfg(gpr_unpack::TMP_LO, UNP0_ADDR_CTRL_ZW_REG_1_Zstride.addr);
}

/// Points the current context's unpack at Dst, at the row math sent through the mailbox
/// (hal_lib::set_dst_write_addr). `unpack_to_dest_tile_done` undoes it.
pub fn set_dst_write_addr(unpack_dst_format: u32) {
    // A fixed offset of four rows, as in the SrcA destination address
    let dst_byte_addr = 16 * (4 + sync::mailbox_read(THREAD_MATH));
    // The unpacker's address no longer picks the SrcA row.
    tti!(SetC16 { reg: SRCA_SET_Base.addr, value: 0 });
    write_canonical_z_stride(unpack_dst_format);
    if unp_cfg_context() == 0 {
        cfg_rmw!(THCON_SEC0_REG2_Unpack_if_sel_cntx0, 1);
        cfg::rmw(THCON_SEC0_REG5_Dest_cntx0_address, dst_byte_addr);
    } else {
        cfg_rmw!(THCON_SEC0_REG2_Unpack_if_sel_cntx1, 1);
        cfg::rmw(THCON_SEC0_REG5_Dest_cntx1_address, dst_byte_addr);
    }
}

/// Holds the unpacker until math has freed Dst for the tile.
#[inline(always)]
pub fn wait_for_dest_available() {
    tti!(SemWait { stall: STALL_UNPACK, sem_sel: sem(SEM_UNPACK_TO_DEST), cond: SEM_WHILE_MAX });
}

/// Tells math the tile is in Dst, and points the current context back at SrcA (hal_lib::unpack_to_dest_tile_done).
/// The caller releases its context after this, so that a later configure waits for these writes too.
pub fn unpack_to_dest_tile_done(unpack_dst_format: u32) {
    tti!(StallWait { stall: STALL_SYNC, wait: WAIT_UNPACK0 });
    tti!(SemPost { sem_sel: sem(SEM_UNPACK_TO_DEST) });
    write_canonical_z_stride(unpack_dst_format);
    if unp_cfg_context() == 0 {
        cfg_rmw!(THCON_SEC0_REG2_Unpack_if_sel_cntx0, 0);
        cfg_rmw!(THCON_SEC0_REG5_Dest_cntx0_address, 4 * 16);
    } else {
        cfg_rmw!(THCON_SEC0_REG2_Unpack_if_sel_cntx1, 0);
        cfg_rmw!(THCON_SEC0_REG5_Dest_cntx1_address, 4 * 16);
    }
    tti!(SetC16 { reg: SRCA_SET_Base.addr, value: SRCA_SET_SetOvrdWithAddr.place(1) });
}

/// The semaphore's bit for the T6 instructions of this file's users.
pub const UNPACK_SYNC: u32 = sem(SEM_UNPACK_SYNC);
