// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The copy of a tile from SrcA to Dst (llk_math_eltwise_unary_datacopy.h), and the math half of a tile the unpacker
//! writes to Dst itself.
//!
//! Of the C++ kernel's forms this is the copy from SrcA with no broadcast (`DataCopyType::A2D`,
//! `BroadcastType::NONE`).
use super::math_common::*;
use crate::llk::helpers::cfg::defs::*;
use crate::llk::helpers::defs::*;
use crate::llk::helpers::hw::push;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::mop::{self, Template1};

/// Eight SrcA rows to Dst, both counters eight rows on (address modifier 2).
const SRCA_8_ROWS_TO_DEST: u32 =
    MovA2D { dst_32b_lo: false, src_row: 0, addr_mod: 2, rows: MoveRows::Eight, dst_row: 0 }.word();
/// The same into the low 16 bits of 32-bit Dst rows, unchanged: UInt16 in a 32-bit Dst, for the SFPU.
const SRCA_8_ROWS_TO_DEST_LO16: u32 =
    MovA2D { dst_32b_lo: true, src_row: 0, addr_mod: 2, rows: MoveRows::Eight, dst_row: 0 }.word();
/// Eight rows of SrcA + SrcB to Dst, SrcB being zero: the copy that converts on the way.
const COPY_BY_ADD: u32 = ElwAdd { clear_dvalid: 0, dest_accum_en: 0, broadcast: 0, addr_mod: 2, dst: 0 }.word();
/// SrcA and SrcB back to the unpackers, their row counters to zero.
const SETRWC_CLR_AB_SET_AB: u32 =
    SetRwc { flip: FLIP_SRCA | FLIP_SRCB, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_SRCA | RWC_SRCB }.word();

/// Prepares the copy (_llk_math_eltwise_unary_datacopy_init_): address modifiers and the MOP. With `tilize` the
/// unpacker hands over a whole tile at once, otherwise a face at a time.
pub fn init(is_fp32_dest_acc_en: bool, is_int_fpu_en: bool, tilize: bool, tensor_shape: TensorShape, dst_format: u32) {
    let num_faces = tensor_shape.total_num_faces();
    llk_assert!(matches!(num_faces, 1 | 2 | 4));

    set_addr_mod!(3, crate::llk::helpers::addr_mod::Math::HOLD);
    set_addr_mod!(
        0,
        crate::llk::helpers::addr_mod::Math { srca_incr: 1, dest_incr: 1, ..crate::llk::helpers::addr_mod::Math::HOLD }
    );
    set_addr_mod!(
        2,
        crate::llk::helpers::addr_mod::Math { srca_incr: 8, dest_incr: 8, ..crate::llk::helpers::addr_mod::Math::HOLD }
    );

    // Eight rows an instruction: 16 rows a face, or every row of the tile.
    let total_rows = if tilize { num_faces * 16 } else { 16 };
    let innerloop = total_rows >> 3;
    let outerloop = if tilize { 1 } else { num_faces };
    let op = if ((is_fp32_dest_acc_en || is_int_fpu_en) && dst_format != format::UINT16) || dst_format == format::UINT8
    {
        // The adder takes 16-bit SrcA into a 32-bit Dst, and UInt8 datums.
        COPY_BY_ADD
    } else if is_fp32_dest_acc_en && dst_format == format::UINT16 {
        SRCA_8_ROWS_TO_DEST_LO16
    } else {
        SRCA_8_ROWS_TO_DEST
    };
    Template1::new(outerloop, innerloop, op).end(SETRWC_CLR_AB_SET_AB).program();

    // The Matrix Unit clears the data-valid of the Src banks it releases.
    tti!(SetC16 { reg: CLR_DVALID_SrcA_Disable.addr, value: 0 });
    tti!(SetRwc {
        flip: FLIP_NONE,
        cr: 0,
        dst: 0,
        srcb: 0,
        srca: 0,
        set: RWC_SRCA | RWC_SRCB | RWC_DST | RWC_FIDELITY
    });
}

/// Copies one tile to Dst tile `dst_index` of the section (_llk_math_eltwise_unary_datacopy_). With `unpack_to_dest`
/// and 32-bit formats the unpacker writes the tile; math then only tells it where and marks the rows as written.
pub fn datacopy(unpack_to_dest: bool, dst_index: u32, src_format: u32, dst_format: u32, tensor_shape: TensorShape) {
    let num_faces = tensor_shape.total_num_faces();
    llk_assert!(matches!(num_faces, 1 | 2 | 4));

    if unpack_to_dest && is_32bit_input(src_format, dst_format) {
        unpack_to_dest_math_ready();
        send_dst_write_addr_to_unpack(dst_index);
        unpack_to_dest_tile_ready();

        // The unpacker's write clears the rows' zero flags, but not when the packer's ZEROACC lands in the same
        // cycle: mark the tile's faces as written once more. A bank holds four 32-bit tiles or eight 16-bit ones.
        let dst_format_masked = masked_data_format(dst_format);
        let clear_fp32 = matches!(dst_format_masked, format::FLOAT32 | format::INT32)
            || dst_format_masked == masked_data_format(format::UINT32);
        let tiles_per_bank = if clear_fp32 { 4 } else { 8 };
        let local_tile = dst_index & (tiles_per_bank - 1);
        let mut face = 0;
        while face < num_faces {
            // `revert`: the rows are marked as holding data.
            push(ZeroAcc {
                mode: ZeroMode::Face,
                dst_32b: clear_fp32,
                revert: true,
                addr_mod: 3,
                index: (local_tile << 2) + face,
            });
            face += 1;
        }
    } else {
        set_dst_write_addr(dst_index);
        mop::run_template1();
        clear_dst_reg_addr();
    }
}
