// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Unpack of one operand, tile by tile (llk_unpack_A.h): to SrcA for math to move into Dst, or straight to Dst when
//! both the L1 format and the register format are 32 bits wide.
//!
//! Of the C++ kernel's forms this is the plain one: no broadcast, no accumulation into Dst, no Dst reuse, no
//! transpose of faces, full 16-row faces.
use super::unpack_common::*;
use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::defs::*;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::mop::{self, Template1};
use crate::llk::helpers::sync::{self, SEM_UNPACK_SYNC};

/// A face from L1 to SrcA; the bank goes to math, and L1's Z steps to the next face.
const UNPACK_SRCA: u32 = unpack_transfer(0, 1, 0, 1).word();
/// A face from L1 to Dst: both Z counters step, and no Src bank changes hands.
const UNPACK_SRCA_TO_DEST: u32 = unpack_transfer(0, 1, 1, 0).word();
/// A zeroed SrcB bank to math: the copy's adder form reads SrcB, and math releases a bank of each per face.
const UNPACK_SRCB_SET_DVALID: u32 = UnpacrNop::zero_and_set_dvalid(1).word();

/// Whether a tile of these formats goes to Dst directly.
pub const fn should_unpack_to_dest(unpack_to_dest: bool, unpack_src_format: u32, unpack_dst_format: u32) -> bool {
    unpack_to_dest && is_32bit_input(unpack_src_format, unpack_dst_format)
}

fn mop_config(unpack_to_dest: bool, tensor_shape: TensorShape, unpack_src_format: u32, unpack_dst_format: u32) {
    let num_faces = tensor_shape.total_num_faces();
    if should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format) {
        Template1::new(num_faces, 1, UNPACK_SRCA_TO_DEST).program();
    } else {
        Template1::new(num_faces, 1, UNPACK_SRCB_SET_DVALID).start(UNPACK_SRCA).program();
    }
}

/// Prepares the unpack of an operand (_llk_unpack_A_init_): call after `hw_configure`, and again whenever another op
/// used the unpack thread in between.
pub fn init(
    unpack_to_dest: bool,
    within_face_16x16_transpose: u32,
    tensor_shape: TensorShape,
    unpack_src_format: u32,
    unpack_dst_format: u32,
) {
    let face_r_dim = tensor_shape.face_r_dim;
    llk_assert!(face_r_dim == FACE_R_DIM);
    llk_assert!(
        within_face_16x16_transpose == 0
            || !should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format)
    );

    // Always written, so that no earlier op's transpose stays behind.
    crate::llk::helpers::cfg::rmw(THCON_SEC0_REG2_Haloize_mode, within_face_16x16_transpose);
    // Only unpacker 0 reads L1 here, to SrcA or to Dst: its X range is one face.
    config_unpacker_x_end(ADC_UNPACK0, face_r_dim);
    mop_config(unpack_to_dest, tensor_shape, unpack_src_format, unpack_dst_format);
}

/// Unpacks the tile at L1 `address` (_llk_unpack_A_). Returns with the tile in flight: up to two are, one per config
/// context.
pub fn unpack(unpack_to_dest: bool, address: u32, unpack_src_format: u32, unpack_dst_format: u32) {
    let to_dest = unpack_to_dest && is_32bit_input(unpack_src_format, unpack_dst_format);

    // Z and W of both unpackers back to the first face.
    tti!(SetAdcZw {
        adcs: ADC_UNPACK0 | ADC_UNPACK1,
        ch1_w: 0,
        ch1_z: 0,
        ch0_w: 0,
        ch0_z: 0,
        set: CH0_Z | CH0_W | CH1_Z | CH1_W
    });

    wait_for_next_context(2);
    set_unpacker0_base(address);
    // The context is taken from the RISC, at once; the unpacker gives it back below, in order.
    sync::semaphore_post(SEM_UNPACK_SYNC);

    if to_dest {
        set_dst_write_addr(unpack_dst_format);
        wait_for_dest_available();
    }

    // The unpacker starts only once the RISC's config stores above have landed.
    tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_TRISC_CFG });
    mop::run_template1();

    if to_dest {
        unpack_to_dest_tile_done(unpack_dst_format);
    }

    tti!(SemGet { sem_sel: UNPACK_SYNC });
    switch_config_context();
}
