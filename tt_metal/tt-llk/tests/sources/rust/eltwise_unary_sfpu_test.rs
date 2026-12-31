// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The unary SFPU test: tiles go from L1 through the unpacker and the copy to Dst, an SFPU operation runs on each
//! tile in Dst, and the packer takes the result back to L1. python_tests/test_eltwise_unary_sfpu.py drives it and
//! checks the result.
//!
//! This crate is the test's three kernels, one per TRISC; the harness compiles it once for the unpack thread, once
//! for the pack thread, and once per ported operation for the math thread (`cfg(trisc)`, and the operation's file
//! in sfpu_ops/, which the build names in LLK_RS_SFPU_OP: python_tests/helpers/rust_kernels.py). It links a
//! variant's three builds with the driver beside this file, eltwise_unary_sfpu_test.cpp, which hands the variant's
//! configuration over as a `Config` and calls `init` and `tile_loop` below, inside the harness's zones. An
//! operation with no file in sfpu_ops/ runs the C++ test, the file of that name one directory up.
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
    // The operation's build parameters: the vectors a call of it covers, the part of the tile it is run over
    // (ckernel::VectorMode's value), and the switches of its kernel's template.
    iterations: u32,
    vector_mode: u32,
    approx_mode: u32,
    fast_mode: u32,
    stable_sort: u32,
    clamp_negative: u32,
    fused_sort: u32,
    // The operations' test parameters (sfpu_operations.h), each at the variant's value or at that header's default.
    /// SFPU_SHIFT_AMOUNT.
    shift_amount: u32,
    /// SFPU_POLYGAMMA_N_BITS and SFPU_POLYGAMMA_SCALE_BITS.
    polygamma_n_bits: u32,
    polygamma_scale_bits: u32,
    /// SFPU_RELU_MIN_INT_THRESHOLD, and SFPU_RELU_MAX_THRESHOLD as FP32 bits.
    relu_min_int_threshold: u32,
    relu_max_threshold: u32,
    /// SOFTPLUS_TEST_BETA, SOFTPLUS_TEST_BETA_RECIP and SOFTPLUS_TEST_THRESHOLD.
    softplus_beta: u32,
    softplus_beta_recip: u32,
    softplus_threshold: u32,
    /// RAND_FROM_BITS, RAND_SCALE_BITS and RAND_SEED.
    rand_from_bits: u32,
    rand_scale_bits: u32,
    rand_seed: u32,
    /// SFPU_SCAN_CHAIN and SFPU_CUMSUM_COMPENSATED.
    scan_chain: u32,
    cumsum_compensated: u32,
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

    /// Whether Dst holds 32-bit data (the kernels' `is_fp32_dest_acc_en`).
    fn fp32_dest(&self) -> bool {
        self.is_fp32_dest_acc_en != 0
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

    /// The variant's operation: its file in sfpu_ops/, which the build names. `init(c)` is the operation's part of
    /// the C++ test's call_unary_sfpu_operation_init, `calculate(c, dst_index)` its part of
    /// call_unary_sfpu_operation, the frame around the kernel included.
    mod operation {
        #[allow(unused_imports)]
        use super::super::Config;
        #[allow(unused_imports)]
        use super::sfpu_frame::{self, VectorMode};
        #[allow(unused_imports)]
        use crate::llk::sfpu;

        /// The part of the tile the variant runs the operation over.
        #[allow(dead_code)]
        fn vector_mode(c: &Config) -> VectorMode {
            VectorMode::from_u32(c.vector_mode)
        }

        include!(concat!("sfpu_ops/", env!("LLK_RS_SFPU_OP"), ".rs"));
    }

    /// The operation's init, as the harness issues it: the once-a-kernel SFPU init, then the operation's own.
    fn sfpu_init(c: &Config) {
        sfpu_frame::init_once();
        operation::init(c);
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
                operation::calculate(c, block_tile);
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

// The kernels have no panic path (the build checks); this only satisfies the language.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    llk::helpers::hw::assert_failed()
}
