// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What the kernels share that is not hardware access: tile geometry, the data formats and what each implies, the
//! GPRs each thread keeps for itself, and the choices the C++ LLK takes as template arguments.
#![allow(dead_code)]

pub const FACE_R_DIM: u32 = 16;
pub const FACE_C_DIM: u32 = 16;
pub const TILE_R_DIM: u32 = 32;
pub const TILE_C_DIM: u32 = 32;
pub const TILE_NUM_FACES: u32 = 4;

/// Dst rows (16 datums each): the whole register file, and one of its two banks.
pub const DEST_REGISTER_FULL_SIZE: u32 = 64 * 16;
pub const DEST_REGISTER_HALF_SIZE: u32 = DEST_REGISTER_FULL_SIZE / 2;

/// Data formats (tensix_types.h `DataFormat`): the hardware's 4-bit code, with Fp8_e4m3 and UInt8 told apart from
/// Lf8 and Int8 by a fifth bit that goes to other registers.
pub mod format {
    pub const FLOAT32: u32 = 0;
    pub const FLOAT16: u32 = 1;
    pub const BFP8: u32 = 2;
    pub const BFP4: u32 = 3;
    pub const TF32: u32 = 4;
    pub const FLOAT16_B: u32 = 5;
    pub const BFP8_B: u32 = 6;
    pub const BFP4_B: u32 = 7;
    pub const INT32: u32 = 8;
    pub const UINT16: u32 = 9;
    pub const LF8: u32 = 10;
    pub const BFP2: u32 = 11;
    pub const INT8: u32 = 14;
    pub const BFP2_B: u32 = 15;
    pub const UINT32: u32 = 24;
    pub const FP8_E4M3: u32 = 26;
    pub const UINT8: u32 = 30;
}
use format::*;

/// The format as the hardware's format fields take it.
pub const fn masked_data_format(data_format: u32) -> u32 {
    data_format & 0xf
}

pub const fn datum_size_in_bytes(format: u32) -> u32 {
    match format & 0x3 {
        FLOAT32 => 4,
        FLOAT16 => 2,
        _ => 1,
    }
}

/// `datum_count` datums of `format` in bytes, with every format narrower than 16 bits counted as one byte a datum.
pub const fn scale_datum_size(format: u32, datum_count: u32) -> u32 {
    match masked_data_format(format) {
        INT32 | FLOAT32 => datum_count << 2,
        FLOAT16 | FLOAT16_B | UINT16 => datum_count << 1,
        _ => datum_count,
    }
}

pub const fn is_8bit_format(format: u32) -> bool {
    matches!(format, INT8 | UINT8 | FP8_E4M3 | LF8)
}

pub const fn is_bfp_format(format: u32) -> bool {
    matches!(masked_data_format(format), BFP8 | BFP8_B | BFP4 | BFP4_B | BFP2 | BFP2_B)
}

/// The formats with a 5-bit exponent.
pub const fn is_a_format(format: u32) -> bool {
    matches!(masked_data_format(format), LF8 | FLOAT16 | BFP8 | BFP4 | BFP2)
}

pub const fn is_int8_or_int32_format(format: u32) -> bool {
    masked_data_format(format) == INT8 || format == INT32
}

pub const fn is_fp8_e4m3(format: u32) -> bool {
    format & 0x1f == FP8_E4M3
}

/// Both ends of an unpack are 32 bits wide: such a tile goes to Dst directly, SrcA being 16 bits wide.
pub const fn is_32bit_input(src_format: u32, dst_format: u32) -> bool {
    let input = masked_data_format(src_format);
    let output = masked_data_format(dst_format);
    (input == INT32 || input == FLOAT32) && (output == INT32 || output == FLOAT32)
}

/// Whether the two Dst banks are handed between math and pack one at a time (`Half`), or Dst as a whole (`Full`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DstSync {
    Half,
    Full,
}

/// How pack lays a tile out in L1.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PackMode {
    Default,
    Tilize,
}

/// A tile as faces: `face_r_dim` rows a face, in a `num_faces_r_dim` by `num_faces_c_dim` grid.
#[derive(Clone, Copy)]
pub struct TensorShape {
    pub face_r_dim: u32,
    pub num_faces_r_dim: u32,
    pub num_faces_c_dim: u32,
}

impl TensorShape {
    /// The shape `num_faces` faces of `face_r_dim` rows make (tensor_shape.h make_tensor_shape_from_legacy): two
    /// faces sit side by side.
    pub const fn from_num_faces(face_r_dim: u32, num_faces: u32) -> TensorShape {
        TensorShape {
            face_r_dim,
            num_faces_r_dim: if num_faces == 4 { 2 } else { 1 },
            num_faces_c_dim: if num_faces == 1 { 1 } else { 2 },
        }
    }

    pub const fn total_num_faces(self) -> u32 {
        self.num_faces_r_dim * self.num_faces_c_dim
    }
}

/// GPRs of the unpack thread (p_gpr_unpack).
pub mod gpr_unpack {
    pub const TMP0: u32 = 12;
    pub const TMP_LO: u32 = 18;
    pub const TILE_SIZE_A: u32 = 36;
    pub const TILE_SIZE_B: u32 = 37;
    pub const FACE_DIM_8X16: u32 = 41;
    pub const FACE_DIM_4X16: u32 = 42;
    pub const FACE_DIM_2X16: u32 = 43;
    pub const FACE_DIM_1X16: u32 = 44;
}

/// GPRs of the pack thread (p_gpr_pack).
pub mod gpr_pack {
    pub const DEST_OFFSET_LO: u32 = 4;
    pub const DEST_OFFSET_HI: u32 = 8;
    pub const OUTPUT_ADDR: u32 = 12;
    pub const TILE_HEADER: u32 = 16;
    pub const TMP0: u32 = 28;
    pub const TMP1: u32 = 29;
    pub const EXP0_SEC_SIZE_BFP: u32 = 52;
}

/// GPR 0 always holds zero.
pub const GPR_ZERO: u32 = 0;
