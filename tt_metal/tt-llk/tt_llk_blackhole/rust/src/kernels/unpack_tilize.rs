// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Unpack of a row-major buffer into tiles (llk_unpack_tilize.h): the unpacker reads each tile out of the rows of
//! the whole block that it spans.
//!
//! Of the C++ kernel's forms this is the one for formats of 16 or 32 bits and full-width tiles: on Blackhole the
//! whole tile is unpacked as one face-wide read, and pack puts its rows back in face order. The 8-bit form (a face
//! at a time) and the narrow-tile form (a row at a time) are not here.
use super::unpack_common::*;
use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::cfg::{self, Field};
use crate::llk::helpers::defs::*;
use crate::llk::helpers::hw::push;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::mop::{self, Template1};
use crate::llk::helpers::scalar;
use crate::llk::helpers::sync::{self, SEM_UNPACK_SYNC};

/// The whole tile from L1 to SrcA; the bank goes to math.
const UNPACK_SRCA: u32 = unpack_transfer(0, 1, 0, 1).word();
/// The whole tile from L1 to Dst.
const UNPACK_SRCA_TO_DEST: u32 = unpack_transfer(0, 1, 1, 0).word();
/// A zeroed SrcB bank to math, whose adder form of the copy reads it.
const UNPACK_SRCB_SET_DVALID: u32 = UnpacrNop::zero_and_set_dvalid(1).word();

/// The shift amount of unpacker 0's config word 0: one 16-bit field, as cunpack_common.h's `unpack_config_t` has it
/// (cfg_defines.h splits it by context).
const UNPACK_CONFIG_SHIFT_AMOUNT: Field =
    Field { addr: THCON_SEC0_REG2_Out_data_format.addr, shamt: 16, mask: 0xffff_0000 };

/// 32-bit integers always go to Dst, Float32 only when it stays Float32.
const fn unpacks_to_dest(unpack_src_format: u32, unpack_dst_format: u32) -> bool {
    unpack_src_format == format::UINT32 || unpack_src_format == format::INT32 || unpack_dst_format == format::FLOAT32
}

/// Unpacker 0's config word 0 through a GPR: in order with the unpacks around it.
fn write_unpack_config_word0(word: u32) {
    scalar::set(gpr_unpack::TMP0, word);
    tti!(StallWait { stall: STALL_CFG, wait: WAIT_THCON });
    cfg::wrcfg(gpr_unpack::TMP0, THCON_SEC0_REG2_Out_data_format.addr);
}

/// Prepares tilizing (_llk_unpack_tilize_init_) of a block `ct_dim` tiles wide. `uninit` undoes it.
pub fn init(unpack_src_format: u32, unpack_dst_format: u32, ct_dim: u32, face_r_dim: u32, num_faces: u32) {
    llk_assert!(matches!(face_r_dim, 1 | 2 | 4 | 8 | 16));
    llk_assert!(num_faces == 2 || num_faces == 4);
    llk_assert!(!is_8bit_format(unpack_src_format));

    cfg_rmw!(THCON_SEC0_REG2_Haloize_mode, 0);
    cfg::rmw(UNP0_ADDR_CTRL_ZW_REG_1_Zstride, canonical_unp_a_z_stride(unpack_dst_format));
    // X and Y of both channels stay at zero through a tilize, so their strides drop out of the addresses.
    tti!(SetAdcXy { adcs: ADC_UNPACK0, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_X | CH0_Y | CH1_X | CH1_Y });
    cfg::rmw(TILE_DESC_Z_DIM, num_faces);

    let block_c_dim = ct_dim * TILE_C_DIM;
    let unpack_to_dest = unpacks_to_dest(unpack_src_format, unpack_dst_format);

    // One face of the operand
    push(SetAdcXx { adcs: ADC_UNPACK0, x_end: face_r_dim * FACE_C_DIM - 1, x_start: 0 });

    // Tilize mode, with the width of the block's row as the shift amount (in 16-byte words).
    let shift_amount = scale_datum_size(unpack_src_format, block_c_dim) >> 4;
    write_unpack_config_word0(
        THCON_SEC0_REG2_Out_data_format.place(unpack_dst_format)
            | THCON_SEC0_REG2_Throttle_mode.place(2)
            | THCON_SEC0_REG2_Tileize_mode.place(1)
            | UNPACK_CONFIG_SHIFT_AMOUNT.place(shift_amount),
    );

    // The whole tile as one face: X covers every row, and there is one "face".
    let tile_x_dim = face_r_dim * num_faces * FACE_C_DIM;
    cfg::rmw_word(
        THCON_SEC0_REG5_Tile_x_dim_cntx0.addr,
        THCON_SEC0_REG5_Tile_x_dim_cntx0.mask | THCON_SEC0_REG5_Tile_x_dim_cntx1.mask,
        THCON_SEC0_REG5_Tile_x_dim_cntx0.place(tile_x_dim) | THCON_SEC0_REG5_Tile_x_dim_cntx1.place(tile_x_dim),
    );
    cfg::rmw(TILE_DESC_X_DIM, tile_x_dim);
    cfg_rmw!(TILE_DESC_Z_DIM, 1);
    // X is a 10-bit counter: the mask is what lets the compiler drop isa.rs's check of the field.
    push(SetAdcXx { adcs: ADC_UNPACK0, x_end: (tile_x_dim - 1) & 0x3ff, x_start: 0 });

    if unpack_to_dest {
        Template1::new(1, 1, UNPACK_SRCA_TO_DEST).program();
    } else {
        Template1::new(1, 1, UNPACK_SRCB_SET_DVALID).start(UNPACK_SRCA).program();
    }
}

/// Unpacks tile `tile_index` of the block row at L1 `base_address` (_llk_unpack_tilize_).
pub fn unpack(base_address: u32, tile_index: u32, unpack_src_format: u32, unpack_dst_format: u32) {
    llk_assert!(!is_8bit_format(unpack_src_format));
    let unpack_to_dest = unpacks_to_dest(unpack_src_format, unpack_dst_format);
    // The tile's first row starts 32 datums a tile into the block's row (in 16-byte words).
    let address = base_address + (scale_datum_size(unpack_src_format, tile_index) << 1);

    tti!(SetAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH0_W | CH1_Z | CH1_W });

    wait_for_next_context(2);
    set_unpacker0_base(address);
    sync::semaphore_post(SEM_UNPACK_SYNC);

    if unpack_to_dest {
        // Both ends of the bracket take the L1 format, so that the Z stride put back is the one set here.
        set_dst_write_addr(unpack_src_format);
        wait_for_dest_available();
    }

    tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_TRISC_CFG });
    mop::run_template1();

    if unpack_to_dest {
        unpack_to_dest_tile_done(unpack_src_format);
    }

    tti!(SemGet { sem_sel: UNPACK_SYNC });
    switch_config_context();
}

/// Puts back what `init` changed (_llk_unpack_tilize_uninit_), for the op that runs next.
pub fn uninit(unpack_dst_format: u32, tensor_shape: TensorShape) {
    let num_faces = tensor_shape.total_num_faces();
    let face_r_dim = tensor_shape.face_r_dim;

    tti!(StallWait { stall: STALL_THCON, wait: WAIT_UNPACK0 | WAIT_UNPACK1 });
    llk_assert!(matches!(num_faces, 1 | 2 | 4));
    cfg::rmw(TILE_DESC_Z_DIM, num_faces);
    cfg_rmw!(TILE_DESC_X_DIM, 0);
    // Word 0 whole: tilize mode and the shift go with the rest.
    write_unpack_config_word0(
        THCON_SEC0_REG2_Out_data_format.place(unpack_dst_format) | THCON_SEC0_REG2_Throttle_mode.place(2),
    );
    let face_dim = face_r_dim * FACE_C_DIM;
    cfg::rmw_word(
        THCON_SEC0_REG5_Tile_x_dim_cntx0.addr,
        THCON_SEC0_REG5_Tile_x_dim_cntx0.mask | THCON_SEC0_REG5_Tile_x_dim_cntx1.mask,
        THCON_SEC0_REG5_Tile_x_dim_cntx0.place(face_dim) | THCON_SEC0_REG5_Tile_x_dim_cntx1.place(face_dim),
    );
    tti!(SetAdcXy { adcs: ADC_UNPACK0, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
    tti!(Nop);
}
