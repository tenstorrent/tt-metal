// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The unary SFPU test: tiles go from L1 through the unpacker and the copy to Dst, an SFPU operation runs on each
//! tile in Dst, and the packer takes the result back to L1. python_tests/test_eltwise_unary_sfpu.py drives it and
//! checks the result.
//!
//! This crate is the test's three kernels, one per TRISC; tt_llk_blackhole/rust/build.sh compiles it once for each
//! (`cfg(trisc)`). The harness builds sources/eltwise_unary_sfpu_test.cpp, which holds the C++ test as well: the
//! variants this crate has no port for (`op` below lists the operations it has) still run there. For the others the
//! C++ side hands the variant's configuration over as a `Config` and calls `init` and `tile_loop` below, inside the
//! harness's zones.
#![no_std]
#![deny(unsafe_code)] // allowed only in the LLK's hw.rs, the test helpers' calls into C++, and here for the names C++ calls

#[path = "../../../tt_llk_blackhole/rust/src/lib.rs"]
#[macro_use]
mod llk;
// tt-lab's isa.rs, which the kernels take their instruction structs from, names the unsafe layer as `crate::hw`.
use llk::helpers::hw;
#[path = "helpers/mod.rs"]
mod helpers;

use helpers::dest_max_tiles;
use llk::helpers::defs::*;

/// The SFPU operations with a port, by the number the C++ side passes in `Config::operation` (`llk_rs_sfpu_op` in
/// eltwise_unary_sfpu_test.cpp: the two must agree). All of them work on float data.
#[allow(dead_code)] // the math thread's
mod op {
    pub const ABS: u32 = 1;
    pub const NEGATIVE: u32 = 2;
    /// `operand0`: the value, as FP32 bits.
    pub const FILL: u32 = 3;
    pub const SQUARE: u32 = 4;
    /// `operand0`: the threshold, `operand1`: the value that replaces what is at or below it; FP32 bits.
    pub const THRESHOLD: u32 = 5;
    /// `operand0`: the upper bound, as FP32 bits.
    pub const RELU_MAX: u32 = 6;
    /// `operand0`: the lower bound, as FP32 bits.
    pub const RELU_MIN: u32 = 7;
    pub const HARDSIGMOID: u32 = 8;
}

/// A test variant, as the C++ side fills it in from build.h and the run-time arguments (`LlkRsSfpuConfig` in
/// eltwise_unary_sfpu_test.cpp: the two must agree field by field).
#[repr(C)]
#[allow(dead_code)] // each thread reads its part
pub struct Config {
    // Data formats: L1 and register side of the unpack, the math format, Dst and L1 side of the pack.
    unpack_a_src: u32,
    unpack_b_src: u32,
    unpack_a_dst: u32,
    unpack_b_dst: u32,
    math: u32,
    pack_src: u32,
    pack_dst: u32,
    // The tiles: faces a tile, and how many tiles.
    num_faces: u32,
    tile_cnt: u32,
    // The operands in L1: address of tile 0 and bytes a tile.
    buffer_a: u32,
    buffer_a_tile_size: u32,
    buffer_res: u32,
    buffer_res_tile_size: u32,
    /// How often the tile loop repeats.
    loop_factor: u32,
    // The variant's switches (0 or 1).
    is_fp32_dest_acc_en: u32,
    unpack_to_dest: u32,
    dest_sync_full: u32,
    unpack_transpose_within_face: u32,
    // The SFPU operation (`op`), the vectors a call of it covers, and its operands.
    operation: u32,
    iterations: u32,
    operand0: u32,
    operand1: u32,
    /// The build's ENABLE_LLK_ASSERT.
    llk_asserts: u32,
}

#[allow(dead_code)] // each thread reads its part
impl Config {
    fn dest_sync(&self) -> DstSync {
        if self.dest_sync_full != 0 { DstSync::Full } else { DstSync::Half }
    }

    fn tensor_shape(&self) -> TensorShape {
        TensorShape::from_num_faces(FACE_R_DIM, self.num_faces)
    }

    /// How many 32x32 tiles a Dst section holds: the tiles math and pack exchange at a time.
    fn dest_max_tiles(&self) -> u32 {
        dest_max_tiles(self.dest_sync_full != 0, self.is_fp32_dest_acc_en != 0)
    }
}

/// The tiles of each Dst section the run fills, in order: `body(first tile of the section, tiles in it)`.
#[cfg(any(trisc = "math", trisc = "pack"))]
fn for_each_block(c: &Config, mut body: impl FnMut(u32, u32)) {
    let max_tiles = c.dest_max_tiles();
    for _ in 0..c.loop_factor {
        let mut block_start = 0;
        while block_start < c.tile_cnt {
            let left = c.tile_cnt - block_start;
            body(block_start, if left < max_tiles { left } else { max_tiles });
            block_start += max_tiles;
        }
    }
}

// Unpack ---------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "unpack")]
mod kernel {
    use super::*;
    use llk::kernels::{unpack_a, unpack_common};

    pub fn init(c: &Config) {
        unpack_common::hw_configure(
            c.unpack_a_src,
            c.unpack_b_src,
            c.unpack_a_dst,
            c.unpack_b_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            c.num_faces,
            c.num_faces,
        );
        unpack_a::init(
            c.unpack_to_dest != 0,
            c.unpack_transpose_within_face,
            c.tensor_shape(),
            c.unpack_a_src,
            c.unpack_a_dst,
        );
    }

    pub fn tile_loop(c: &Config) {
        for _ in 0..c.loop_factor {
            for i in 0..c.tile_cnt {
                unpack_a::unpack(
                    c.unpack_to_dest != 0,
                    helpers::l1_address(c.buffer_a + i * c.buffer_a_tile_size),
                    c.unpack_a_src,
                    c.unpack_a_dst,
                );
            }
        }
    }
}

// Math -----------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "math")]
mod kernel {
    use super::*;
    use llk::kernels::{math_common, math_eltwise_unary_datacopy as datacopy, math_eltwise_unary_sfpu as sfpu_frame};
    use llk::sfpu;

    /// The operation's init, as the harness issues it: the once-a-kernel SFPU init, then what the compute API issues
    /// for the operation (llk_math_eltwise_unary_sfpu_init).
    fn sfpu_init(c: &Config) {
        sfpu_frame::init_once();
        match c.operation {
            op::SQUARE => {
                sfpu_frame::init_once();
                sfpu::square::init();
            }
            op::HARDSIGMOID => {
                sfpu_frame::init();
                sfpu::activations::hardsigmoid_init();
            }
            _ => sfpu_frame::init(),
        }
    }

    /// The operation on Dst tile `dst_index` of the section.
    fn sfpu_calculate(c: &Config, dst_index: u32) {
        let is_fp32_dest_acc_en = c.is_fp32_dest_acc_en != 0;
        sfpu_frame::apply(dst_index, || match c.operation {
            op::ABS => sfpu::abs::calculate(c.iterations, is_fp32_dest_acc_en),
            op::NEGATIVE => sfpu::negative::calculate(c.iterations),
            op::FILL => sfpu::fill::calculate(c.iterations, c.operand0),
            op::SQUARE => sfpu::square::calculate(c.iterations, is_fp32_dest_acc_en),
            op::THRESHOLD => sfpu::threshold::calculate(c.iterations, c.operand0, c.operand1),
            op::RELU_MAX => sfpu::relu::relu_max(c.iterations, c.operand0),
            op::RELU_MIN => sfpu::relu::relu_min(c.iterations, c.operand0),
            op::HARDSIGMOID => sfpu::activations::hardsigmoid(c.iterations),
            // The C++ side sends only the operations above.
            _ => llk::helpers::hw::assert_failed(),
        });
    }

    pub fn init(c: &Config) {
        datacopy::init(c.is_fp32_dest_acc_en != 0, false, false, c.tensor_shape(), c.math);
        math_common::pack_sync_init(c.dest_sync());
        math_common::hw_configure(c.is_fp32_dest_acc_en != 0, c.math, c.math);
        sfpu_init(c);
    }

    pub fn tile_loop(c: &Config) {
        for_each_block(c, |_, block_tiles| {
            math_common::wait_for_dest_available();
            for block_tile in 0..block_tiles {
                // The copy is told a full tile whatever the variant's face count, as the C++ test does.
                datacopy::datacopy(
                    c.unpack_to_dest != 0,
                    block_tile,
                    c.math,
                    c.math,
                    TensorShape::from_num_faces(FACE_R_DIM, TILE_NUM_FACES),
                );
                sfpu_calculate(c, block_tile);
            }
            math_common::dest_section_done(c.dest_sync());
        });
    }
}

// Pack -----------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "pack")]
mod kernel {
    use super::*;
    use llk::kernels::{pack, pack_common};

    pub fn init(c: &Config) {
        // The tile's size follows the variant's face count; the face count itself is left at a full tile's, as the
        // C++ test leaves it.
        pack::hw_configure(
            c.is_fp32_dest_acc_en != 0,
            PackMode::Default,
            c.pack_src,
            c.pack_dst,
            FACE_R_DIM * FACE_C_DIM * c.num_faces,
            TILE_C_DIM,
            TILE_NUM_FACES,
            false,
            0,
        );
        pack::init(PackMode::Default, FACE_R_DIM, TILE_C_DIM, c.num_faces, 1);
        pack_common::dest_init(c.dest_sync());
    }

    pub fn tile_loop(c: &Config) {
        for_each_block(c, |block_start, block_tiles| {
            pack_common::wait_for_math_done();
            for block_tile in 0..block_tiles {
                let tile = block_start + block_tile;
                pack::pack(block_tile, helpers::l1_address(c.buffer_res + tile * c.buffer_res_tile_size));
            }
            pack_common::dest_section_done(c.dest_sync(), c.is_fp32_dest_acc_en != 0);
        });
    }
}

// What the C++ side calls ------------------------------------------------------------------------------------------------

/// The one-off configuration and the op's init: the harness's INIT zone.
#[allow(unsafe_code)] // the name the C++ side calls
#[unsafe(no_mangle)]
pub extern "C" fn llk_rs_sfpu_init(config: &Config) {
    llk::set_asserts(config.llk_asserts != 0);
    kernel::init(config);
}

/// The tiles: the harness's TILE_LOOP zone.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn llk_rs_sfpu_tile_loop(config: &Config) {
    kernel::tile_loop(config);
}

// The kernels have no panic path (build.sh checks); this only satisfies the language.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    llk::helpers::hw::assert_failed()
}
