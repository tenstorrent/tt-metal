// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What the Rust LLK tests share: the harness's conventions that are not a kernel's business. A test crate mounts
//! this file as its module `helpers`, beside the LLK as `llk`.
#![allow(dead_code)] // each test and each thread uses its part

use crate::llk::helpers::defs::{DEST_REGISTER_FULL_SIZE, DEST_REGISTER_HALF_SIZE};

/// The harness's `PerfRunType`: which of the three threads does its real work. Any other value is the whole path,
/// L1 to L1.
pub mod run_type {
    pub const L1_TO_L1: u32 = 0;
    pub const UNPACK_ISOLATE: u32 = 1;
    pub const MATH_ISOLATE: u32 = 2;
    pub const PACK_ISOLATE: u32 = 3;
}

/// An L1 byte address as the unpacker and the packer take it: in 16-byte words, less one.
pub const fn l1_address(buffer_address: u32) -> u32 {
    (buffer_address >> 4) - 1
}

/// How many 32x32 tiles a Dst section holds (ckernel.h get_dest_max_tiles).
pub const fn dest_max_tiles(dest_sync_full: bool, is_fp32_dest_acc_en: bool) -> u32 {
    let rows = if dest_sync_full { DEST_REGISTER_FULL_SIZE } else { DEST_REGISTER_HALF_SIZE };
    (if is_fp32_dest_acc_en { rows >> 1 } else { rows }) >> 6
}

/// The harness's stand-ins for a thread a perf run leaves out (perf.h). They are C++ templates over the test's
/// compile-time configuration, so each test's .cpp wraps the ones it needs under these names.
#[cfg(any(trisc = "unpack", trisc = "math"))]
pub mod perf {
    #![allow(unsafe_code)]
    unsafe extern "C" {
        #[cfg(trisc = "unpack")]
        fn llk_test_perf_unpack_set_valid(iterations: u32);
        #[cfg(trisc = "math")]
        fn llk_test_perf_math_clear_valid(iterations: u32);
    }

    /// Hands math `iterations` Src banks with nothing unpacked into them.
    #[cfg(trisc = "unpack")]
    pub fn unpack_set_valid(iterations: u32) {
        // SAFETY: a C++ function of the same test, taking a count.
        unsafe { llk_test_perf_unpack_set_valid(iterations) }
    }

    /// Takes `iterations` Src banks from the unpacker without using them.
    #[cfg(trisc = "math")]
    pub fn math_clear_valid(iterations: u32) {
        // SAFETY: as above.
        unsafe { llk_test_perf_math_clear_valid(iterations) }
    }
}
