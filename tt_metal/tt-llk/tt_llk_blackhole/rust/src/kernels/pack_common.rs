// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What the pack kernels share (llk_pack_common.h and hal_lib/pack_common.h): the packer's configuration, its side
//! of the Dst hand-over with math, and where a pack reads and writes.
use core::sync::atomic::{AtomicU32, Ordering};

use crate::llk::helpers::cfg;
use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::defs::*;
use crate::llk::helpers::hw::{cfg_wr, gpr_sync, gpr_wr, push};
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::scalar;
use crate::llk::helpers::sync::{self, MUTEX_REG_RMW, SEM_MATH_PACK, sem};

/// Which Dst bank the packer reads: 0 or 1.
static DEST_OFFSET_ID: AtomicU32 = AtomicU32::new(0);

/// The packer's source (Dst) strides for datums of `pack_src_format` (hal_lib::set_packer_strides). In tilize mode
/// two read interfaces are active, so Z steps two faces.
pub fn set_packer_strides(pack_mode: PackMode, pack_src_format: u32, tile_c_dim: u32) {
    // Datum size in bytes: 4 for Float32 (code 0), 2 for Float16 (1), 1 otherwise
    let x_stride = (0x1124 >> ((pack_src_format & 0x3) << 2)) & 0xf;
    let y_stride = FACE_C_DIM * x_stride;
    let w_stride = TILE_NUM_FACES * FACE_C_DIM * FACE_R_DIM * x_stride;
    let z_stride = if pack_mode != PackMode::Default && tile_c_dim == TILE_C_DIM {
        2 * FACE_R_DIM * y_stride
    } else {
        FACE_R_DIM * y_stride
    };

    // The X stride is not used.
    scalar::set_low(gpr_pack::TMP0, 0);
    scalar::set_high(gpr_pack::TMP0, PCK0_ADDR_CTRL_XY_REG_0_Ystride.place(y_stride) >> 16);
    scalar::set(
        gpr_pack::TMP1,
        PCK0_ADDR_CTRL_ZW_REG_0_Zstride.place(z_stride) | PCK0_ADDR_CTRL_ZW_REG_0_Wstride.place(w_stride),
    );
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_THCON });
    tti!(WrCfg { gpr: gpr_pack::TMP0, wr128b: false, cfg_reg: PCK0_ADDR_CTRL_XY_REG_0_Xstride.addr });
    tti!(WrCfg { gpr: gpr_pack::TMP1, wr128b: false, cfg_reg: PCK0_ADDR_CTRL_ZW_REG_0_Zstride.addr });
    // Channel 1 (L1) has no strides: the output goes where L1_Dest_addr and the packer's write pointer say.
    tti!(WrCfg { gpr: GPR_ZERO, wr128b: false, cfg_reg: PCK0_ADDR_CTRL_XY_REG_1_Xstride.addr });
    tti!(WrCfg { gpr: GPR_ZERO, wr128b: false, cfg_reg: PCK0_ADDR_CTRL_ZW_REG_1_Zstride.addr });
    tti!(Nop);
    tti!(Nop);
}

/// With an FP32 Dst, a datum too small for the 5-bit exponent of a block-float A format packs as zero
/// (budabackend#1394): the packer compares the exponent with 113.
fn reconfigure_exp_threshold(is_fp32_dest_acc_en: bool, pack_dst_format: u32) {
    let mask = THCON_SEC0_REG1_Exp_threshold_en.mask | THCON_SEC0_REG1_Exp_threshold.mask;
    if is_fp32_dest_acc_en {
        // Bfp8, Bfp4, Bfp2
        let enable = (0x080C >> (pack_dst_format & 0xf)) & 1;
        cfg::rmw_word(
            THCON_SEC0_REG1_Exp_threshold_en.addr,
            mask,
            THCON_SEC0_REG1_Exp_threshold_en.place(enable) | THCON_SEC0_REG1_Exp_threshold.place(enable * 113),
        );
    } else {
        cfg_rmw!(
            THCON_SEC0_REG1_Exp_threshold_en.addr,
            THCON_SEC0_REG1_Exp_threshold_en.mask | THCON_SEC0_REG1_Exp_threshold.mask,
            0
        );
    }
}

/// No accumulation onto what L1 holds (hal_lib::reconfigure_packer_l1_acc<0>).
fn disable_packer_l1_acc() {
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_PACK });
    cfg_rmw!(THCON_SEC0_REG1_Pack_L1_Acc, 0);
    cfg_rmw!(PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain, 0);
}

fn set_packer_config(
    is_fp32_dest_acc_en: bool,
    pack_src_format: u32,
    pack_dst_format: u32,
    num_faces: u32,
    partial_face: bool,
) {
    let pack_output_src_format = masked_data_format(pack_src_format);
    let pack_output_dst_format = masked_data_format(pack_dst_format);
    // The gasket converts Float16_b to Float16 ahead of the packer for an Fp8 output.
    let pack_hw_src_format = if is_fp8_e4m3(pack_dst_format) { format::FLOAT16 } else { pack_output_src_format };
    let exp_section_size = if pack_output_dst_format == format::LF8 || pack_output_dst_format == format::INT8 {
        0
    } else if partial_face {
        1
    } else {
        num_faces
    };

    reconfigure_exp_threshold(is_fp32_dest_acc_en, pack_output_dst_format);
    // Packer config words 0 and 2 (word 1 is the L1 address, set for every pack).
    cfg_wr(THCON_SEC0_REG1_Row_start_section_size.addr, THCON_SEC0_REG1_Exp_section_size.place(exp_section_size));
    cfg_wr(
        THCON_SEC0_REG1_Disable_zero_compress.addr,
        THCON_SEC0_REG1_Disable_zero_compress.place(1)
            | THCON_SEC0_REG1_Out_data_format.place(pack_output_dst_format)
            | THCON_SEC0_REG1_In_data_format.place(pack_hw_src_format),
    );
    disable_packer_l1_acc();

    let is_32b_format = matches!(pack_src_format, format::INT32 | format::UINT32 | format::FLOAT32);
    let is_int8_format = pack_src_format == format::INT8 || pack_src_format == format::UINT8;
    let read_32b_data = is_32b_format || is_fp32_dest_acc_en;
    let read_int8 = !(is_fp32_dest_acc_en || is_32b_format) && is_int8_format;
    let read_unsigned = pack_dst_format == format::UINT8;
    let round_10b_mant = (is_fp32_dest_acc_en && pack_src_format == format::FLOAT16)
        || (!is_a_format(pack_src_format) && is_fp8_e4m3(pack_dst_format));
    cfg_wr(
        PCK_DEST_RD_CTRL_Read_32b_data.addr,
        PCK_DEST_RD_CTRL_Read_32b_data.place(read_32b_data as u32)
            | PCK_DEST_RD_CTRL_Read_unsigned.place(read_unsigned as u32)
            | PCK_DEST_RD_CTRL_Read_int8.place(read_int8 as u32)
            | PCK_DEST_RD_CTRL_Round_10b_mant.place(round_10b_mant as u32),
    );

    // Kept in a GPR for a later change of format.
    gpr_wr(
        gpr_pack::EXP0_SEC_SIZE_BFP,
        (if partial_face { 1 } else { num_faces }) << THCON_SEC0_REG8_Exp_section_size.shamt,
    );
    gpr_sync(gpr_pack::EXP0_SEC_SIZE_BFP);
}

/// Configures the packer for an operation (hal_lib::configure_pack): strides, formats, no relu beyond
/// `relu_config`, no masking of rows or datums.
pub fn configure_pack(
    is_fp32_dest_acc_en: bool,
    pack_mode: PackMode,
    pack_src_format: u32,
    pack_dst_format: u32,
    tile_size: u32,
    tile_c_dim: u32,
    num_faces: u32,
    partial_face: bool,
    relu_config: u32,
) {
    llk_assert!(matches!(num_faces, 1 | 2 | 4));

    // The config words below are stored by the RISC, which no instruction orders: the STALLWAIT keeps new packs out
    // and the sync blocks this RISC until the packer is idle, so no pack in flight samples the new words.
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_PACK });
    sync::tensix_sync();

    let pack_output_src_format = masked_data_format(pack_src_format);
    set_packer_strides(pack_mode, pack_src_format, tile_c_dim);

    // The ALU words are shared with the other threads' read-modify-writes.
    tti!(AtGetM { mutex: MUTEX_REG_RMW });
    let fp8 = is_fp8_e4m3(pack_dst_format);
    cfg::rmw(THCON_SEC0_REG1_Pac_LF8_4b_exp, fp8 as u32);
    cfg::rmw(ALU_FORMAT_SPEC_REG2_Dstacc, if fp8 { format::FLOAT16 } else { pack_output_src_format });
    // No override of the Dst format: the one just written applies. The SrcA and SrcB fields are the math thread's.
    cfg_rmw!(
        ALU_FORMAT_SPEC_REG_Dstacc_val.addr,
        ALU_FORMAT_SPEC_REG_Dstacc_val.mask | ALU_FORMAT_SPEC_REG_Dstacc_override.mask,
        0
    );
    cfg::rmw_word(
        STACC_RELU_ApplyRelu.addr,
        STACC_RELU_ApplyRelu.mask | STACC_RELU_ReluThreshold.mask,
        STACC_RELU_ApplyRelu.place(relu_config & 0xf) | STACC_RELU_ReluThreshold.place((relu_config >> 16) & 0xffff),
    );
    tti!(AtRelM { mutex: MUTEX_REG_RMW });

    set_packer_config(is_fp32_dest_acc_en, pack_src_format, pack_dst_format, num_faces, partial_face);

    // One read per XY plane (no automatic last), every datum of every row packed, row set mapping 0.
    cfg_wr(PACK_COUNTERS_SEC0_pack_per_xy_plane.addr, PACK_COUNTERS_SEC0_pack_reads_per_xy_plane.place(1));
    cfg_wr(PCK_EDGE_OFFSET_SEC0_mask.addr, PCK_EDGE_OFFSET_SEC0_mask.place(0xffff));
    cfg_wr(TILE_ROW_SET_MAPPING_0_row_set_mapping_0.addr, 0);
    cfg_wr(PCK_EDGE_TILE_FACE_SET_SELECT_select.addr, 0);

    gpr_wr(gpr_pack::TILE_HEADER, tile_size);
    gpr_wr(gpr_pack::TILE_HEADER + 1, 0);
    gpr_wr(gpr_pack::TILE_HEADER + 2, 0);
    gpr_wr(gpr_pack::TILE_HEADER + 3, 0);
    gpr_sync(gpr_pack::TILE_HEADER + 3);
}

// Dst between math and pack -----------------------------------------------------------------------------------------

/// The Dst bank the packer reads, from the GPR that holds its first row (hal_lib::select_packer_dest_registers).
fn select_packer_dest_registers(dst_sync: DstSync) {
    if dst_sync == DstSync::Full || DEST_OFFSET_ID.load(Ordering::Relaxed) == 0 {
        tti!(WrCfg {
            gpr: gpr_pack::DEST_OFFSET_LO,
            wr128b: false,
            cfg_reg: DEST_TARGET_REG_CFG_PACK_SEC0_Offset.addr
        });
    } else {
        tti!(WrCfg {
            gpr: gpr_pack::DEST_OFFSET_HI,
            wr128b: false,
            cfg_reg: DEST_TARGET_REG_CFG_PACK_SEC0_Offset.addr
        });
    }
    tti!(DmaNop);
    tti!(DmaNop);
}

/// Starts the packer at the first Dst section (_llk_pack_dest_init_).
pub fn dest_init(dst_sync: DstSync) {
    DEST_OFFSET_ID.store(0, Ordering::Relaxed);
    tti!(StallWait { stall: STALL_TDMA | STALL_THCON, wait: WAIT_PACK });
    tti!(SetDmaReg { value: 0, half_reg: 2 * gpr_pack::DEST_OFFSET_LO });
    tti!(SetDmaReg { value: DEST_REGISTER_HALF_SIZE, half_reg: 2 * gpr_pack::DEST_OFFSET_HI });
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_THCON });
    select_packer_dest_registers(dst_sync);
    // Every packer counter to zero but channel 1's X, the end of a row.
    tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_X | CH0_Y | CH1_Y });
    tti!(SetAdcZw { adcs: ADC_PACK, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH0_W | CH1_Z | CH1_W });
}

/// Holds the packer, and this thread's semaphore and mutex instructions, until math has handed over a section
/// (_llk_packer_wait_for_math_done_).
#[inline(always)]
pub fn wait_for_math_done() {
    tti!(SemWait { stall: STALL_TDMA | STALL_SYNC, sem_sel: sem(SEM_MATH_PACK), cond: SEM_WHILE_ZERO });
}

/// Gives the section back to math once its packs are done (_llk_pack_dest_section_done_): the section reads as
/// zero from here on, and with two sections the packer moves on to the other one.
pub fn dest_section_done(dst_sync: DstSync, is_fp32_dest_acc_en: bool) {
    tti!(StallWait { stall: STALL_MATH, wait: WAIT_PACK });
    let dst_32b = is_fp32_dest_acc_en;
    if dst_sync == DstSync::Full {
        push(ZeroAcc { mode: ZeroMode::All, dst_32b, revert: false, addr_mod: 1, index: 0 });
    } else {
        push(ZeroAcc {
            mode: ZeroMode::Half,
            dst_32b,
            revert: false,
            addr_mod: 1,
            index: DEST_OFFSET_ID.load(Ordering::Relaxed) % 2,
        });
    }
    tti!(SemGet { sem_sel: sem(SEM_MATH_PACK) });
    if dst_sync == DstSync::Half {
        DEST_OFFSET_ID.store(1 - DEST_OFFSET_ID.load(Ordering::Relaxed), Ordering::Relaxed);
        select_packer_dest_registers(dst_sync);
    }
}

/// The 32x32 Dst tile of the section the next pack reads.
#[inline(always)]
pub fn set_dst_write_addr(tile_index: u32) {
    push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::W, value: tile_index & 0xffff });
}

/// The L1 address the next pack writes to, in 16-byte words (hal_lib::program_packer_destination). Each pack
/// latches it when it starts, so the address can change while the pack before is in flight.
pub fn program_packer_destination(addr: u32) {
    let addr_hi = addr >> 16;
    scalar::set_low(gpr_pack::OUTPUT_ADDR, addr & 0xffff);
    // Bit 31 goes with the address into the config word, and out of the GPR again.
    scalar::set_high(gpr_pack::OUTPUT_ADDR, addr_hi | 1 << 15);
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_THCON });
    tti!(WrCfg { gpr: gpr_pack::OUTPUT_ADDR, wr128b: false, cfg_reg: THCON_SEC0_REG1_L1_Dest_addr.addr });
    scalar::set_high(gpr_pack::OUTPUT_ADDR, addr_hi);
    tti!(DmaNop);
}
