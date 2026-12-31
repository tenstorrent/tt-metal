// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The unary datacopy test: tiles go from L1 through the unpacker, the copy to Dst and the packer back to L1, with
//! or without a tilize on the way. python_tests/test_eltwise_unary_datacopy.py drives it and checks the result.
//!
//! This crate is the test's three kernels, one per TRISC; the harness compiles it once for each (`cfg(trisc)`,
//! python_tests/helpers/rust_kernels.py) and links each build with the driver beside this file,
//! eltwise_unary_datacopy_test.cpp, which takes the variant's configuration from the harness's generated headers,
//! hands it over as a `Config`, and calls `init`, `tile_loop` and `uninit` below from the harness's `run_kernel`,
//! inside its perf zones. The C++ test this one stands in for on Blackhole is the file of that name one
//! directory up.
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
use helpers::run_type::*;
use llk::helpers::defs::*;

/// A test variant, as the C++ side fills it in from build.h and the run-time arguments (`LlkRsDatacopyConfig` in
/// eltwise_unary_datacopy_test.cpp: the two must agree field by field).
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
    // The tiles: faces a tile, Dst sections (blocks) and tiles a section, the first Dst tile used.
    num_faces: u32,
    num_blocks: u32,
    num_tiles_in_block: u32,
    dst_index: u32,
    // The operands in L1: address of tile 0 and bytes a tile.
    buffer_a: u32,
    buffer_a_tile_size: u32,
    buffer_res: u32,
    buffer_res_tile_size: u32,
    // How often the tile loop repeats (perf runs), and the block's size in tiles (tilize).
    loop_factor: u32,
    block_ct_dim: u32,
    block_rt_dim: u32,
    // The variant's switches (0 or 1).
    is_fp32_dest_acc_en: u32,
    unpack_to_dest: u32,
    tilize_en: u32,
    dest_sync_full: u32,
    reinit_per_tile: u32,
    preserve_zero_flag_first: u32,
    is_int_fpu_en: u32,
    /// `PerfRunType`: which of the three threads does its real work.
    perf_run_type: u32,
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

    fn num_tiles(&self) -> u32 {
        self.num_blocks * self.num_tiles_in_block
    }

    /// How many 32x32 tiles a Dst section holds.
    fn dest_max_tiles(&self) -> u32 {
        dest_max_tiles(self.dest_sync_full != 0, self.is_fp32_dest_acc_en != 0)
    }
}

/// Data-valids a tile costs the unpack and math threads, which must agree on it: one a tile after a tilize on
/// Blackhole, one a face otherwise.
#[cfg(any(trisc = "unpack", trisc = "math"))]
fn perf_src_handshake_iters(c: &Config) -> u32 {
    c.loop_factor * if c.tilize_en != 0 { c.num_tiles() } else { c.num_tiles() * c.num_faces }
}

// Unpack ---------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "unpack")]
mod kernel {
    use super::*;
    use llk::kernels::{unpack_a, unpack_common, unpack_tilize};

    fn unpack_a_init(c: &Config) {
        unpack_a::init(c.unpack_to_dest != 0, 0, c.tensor_shape(), c.unpack_a_src, c.unpack_a_dst);
    }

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
        // The op's own init, which production issues again whenever another op used the thread in between.
        if c.tilize_en == 0 {
            unpack_a_init(c);
        } else {
            unpack_tilize::init(c.unpack_a_src, c.unpack_a_dst, c.block_ct_dim, FACE_R_DIM, c.num_faces);
        }
    }

    pub fn tile_loop(c: &Config) {
        match c.perf_run_type {
            PACK_ISOLATE => {}
            MATH_ISOLATE => {
                // Math waits for the data-valids unpack would post; a tile unpacked to Dst posts none.
                if c.unpack_to_dest == 0 {
                    helpers::perf::unpack_set_valid(perf_src_handshake_iters(c));
                }
            }
            _ => {
                for _ in 0..c.loop_factor {
                    if c.tilize_en == 0 {
                        for i in 0..c.num_tiles() {
                            if c.reinit_per_tile != 0 {
                                unpack_a_init(c);
                            }
                            unpack_a::unpack(
                                c.unpack_to_dest != 0,
                                helpers::l1_address(c.buffer_a + i * c.buffer_a_tile_size),
                                c.unpack_a_src,
                                c.unpack_a_dst,
                            );
                        }
                    } else {
                        // The block's rows of tiles: each tile is read out of the row-major rows it spans.
                        for i in 0..c.block_rt_dim {
                            let read_offset = i * c.block_ct_dim;
                            for j in 0..c.block_ct_dim {
                                unpack_tilize::unpack(
                                    helpers::l1_address(c.buffer_a + read_offset * c.buffer_a_tile_size),
                                    j,
                                    c.unpack_a_src,
                                    c.unpack_a_dst,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn uninit(c: &Config) {
        if c.tilize_en != 0 {
            unpack_tilize::uninit(c.unpack_a_dst, TensorShape::from_num_faces(FACE_R_DIM, c.num_faces));
        }
    }
}

// Math -----------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "math")]
mod kernel {
    use super::*;
    use llk::kernels::{math_common, math_eltwise_unary_datacopy as datacopy};

    fn datacopy_init(c: &Config) {
        datacopy::init(c.is_fp32_dest_acc_en != 0, c.is_int_fpu_en != 0, c.tilize_en != 0, c.tensor_shape(), c.math);
        if c.tilize_en == 0 {
            // A copy's init also sets the Src zero flag from the format the tile was unpacked to; a tilize's does not.
            math_common::configure_copy_zero_flag_state(c.unpack_a_dst);
        }
    }

    fn copy_tile(c: &Config, tile_num: u32) {
        llk_assert!(c.dst_index + tile_num < c.dest_max_tiles());
        if c.reinit_per_tile != 0 {
            datacopy_init(c);
        }
        datacopy::datacopy(c.unpack_to_dest != 0, c.dst_index + tile_num, c.math, c.math, c.tensor_shape());
    }

    pub fn init(c: &Config) {
        math_common::pack_sync_init(c.dest_sync());
        math_common::hw_configure(c.is_fp32_dest_acc_en != 0, c.math, c.math);
        if c.preserve_zero_flag_first != 0 {
            // The flag as a transpose or a reduce's move phase leaves it, so that the copy's init must clear it for
            // an fp8 source: otherwise an fp8 zero reads back as 2^-15 from an FP32 Dst.
            math_common::configure_preserve_zero_flag_state();
        }
        datacopy_init(c);
    }

    pub fn tile_loop(c: &Config) {
        match c.perf_run_type {
            PACK_ISOLATE => {}
            UNPACK_ISOLATE => {
                if c.unpack_to_dest != 0 {
                    for _ in 0..c.loop_factor {
                        for _ in 0..c.num_blocks {
                            for tile_num in 0..c.num_tiles_in_block {
                                if c.reinit_per_tile != 0 {
                                    datacopy_init(c);
                                }
                                datacopy::datacopy(true, c.dst_index + tile_num, c.math, c.math, c.tensor_shape());
                            }
                        }
                    }
                } else {
                    helpers::perf::math_clear_valid(perf_src_handshake_iters(c));
                }
            }
            MATH_ISOLATE => {
                // A tile unpacked to Dst leaves math no source to consume, so it must not wait for one; with the
                // per-tile init the run then times the init alone.
                if c.unpack_to_dest == 0 || c.reinit_per_tile != 0 {
                    for _ in 0..c.loop_factor {
                        for _ in 0..c.num_blocks {
                            for tile_num in 0..c.num_tiles_in_block {
                                llk_assert!(c.dst_index + tile_num < c.dest_max_tiles());
                                if c.reinit_per_tile != 0 {
                                    datacopy_init(c);
                                }
                                if c.unpack_to_dest == 0 {
                                    datacopy::datacopy(false, c.dst_index + tile_num, c.math, c.math, c.tensor_shape());
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                for _ in 0..c.loop_factor {
                    for _ in 0..c.num_blocks {
                        math_common::wait_for_dest_available();
                        for tile_num in 0..c.num_tiles_in_block {
                            copy_tile(c, tile_num);
                        }
                        math_common::dest_section_done(c.dest_sync());
                    }
                }
            }
        }
    }

    pub fn uninit(_: &Config) {}
}

// Pack -----------------------------------------------------------------------------------------------------------------

#[cfg(trisc = "pack")]
mod kernel {
    use super::*;
    use llk::kernels::{pack, pack_common};

    fn pack_tile(c: &Config, block_num: u32, tile_num: u32) {
        llk_assert!(c.dst_index + tile_num < c.dest_max_tiles());
        let tile = block_num * c.num_tiles_in_block + tile_num;
        pack::pack(c.dst_index + tile_num, helpers::l1_address(c.buffer_res + tile * c.buffer_res_tile_size));
    }

    pub fn init(c: &Config) {
        let pack_mode = if c.tilize_en != 0 { PackMode::Tilize } else { PackMode::Default };
        pack::hw_configure(
            c.is_fp32_dest_acc_en != 0,
            pack_mode,
            c.pack_src,
            c.pack_dst,
            16 * 16 * 4,
            TILE_C_DIM,
            c.num_faces,
            false,
            0,
        );
        pack::init(pack_mode, FACE_R_DIM, TILE_C_DIM, c.num_faces, 1);
        pack_common::dest_init(c.dest_sync());
    }

    pub fn tile_loop(c: &Config) {
        match c.perf_run_type {
            UNPACK_ISOLATE | MATH_ISOLATE => {}
            PACK_ISOLATE => {
                for _ in 0..c.loop_factor {
                    for block_num in 0..c.num_blocks {
                        for tile_num in 0..c.num_tiles_in_block {
                            pack_tile(c, block_num, tile_num);
                        }
                    }
                }
            }
            _ => {
                for _ in 0..c.loop_factor {
                    for block_num in 0..c.num_blocks {
                        pack_common::wait_for_math_done();
                        for tile_num in 0..c.num_tiles_in_block {
                            pack_tile(c, block_num, tile_num);
                        }
                        pack_common::dest_section_done(c.dest_sync(), c.is_fp32_dest_acc_en != 0);
                    }
                }
            }
        }
    }

    pub fn uninit(_: &Config) {}
}

// What the C++ side calls ------------------------------------------------------------------------------------------------

/// The one-off configuration and the op's init: the harness's INIT zone.
#[allow(unsafe_code)] // the name the C++ side calls
#[unsafe(no_mangle)]
pub extern "C" fn llk_rs_datacopy_init(config: &Config) {
    llk::set_asserts(config.llk_asserts != 0);
    kernel::init(config);
}

/// The tiles: the harness's TILE_LOOP zone.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn llk_rs_datacopy_tile_loop(config: &Config) {
    kernel::tile_loop(config);
}

/// What the op must put back before the next one.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn llk_rs_datacopy_uninit(config: &Config) {
    kernel::uninit(config);
}

// The kernels have no panic path (the build checks); this only satisfies the language.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    llk::helpers::hw::assert_failed()
}
