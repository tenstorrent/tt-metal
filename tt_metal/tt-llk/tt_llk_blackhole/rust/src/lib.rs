// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The Blackhole low-level kernels in Rust, written against the same hardware interface as the C++ ones (Tensix
//! instructions, config registers, semaphores):
//!
//! - `helpers`: hardware access, instruction encodings, and the layers every kernel is written with. The instruction
//!   encodings are tt-lab's (https://github.com/tenstorrent/tt-lab, src/fw/isa.rs), used as that repository has
//!   them, with the LLK's additions beside them;
//! - `kernels`: the unpack, math and pack kernels;
//! - `sfpu`: the operations the math thread runs on the SFPU.
//!
//! One TRISC runs one of the three halves of an operation; the half a build is for is picked by `cfg(trisc)`.
//!
//! A test crate mounts this file as its module `llk` (`#[path = ".../rust/src/lib.rs"] #[macro_use] mod llk;`: the
//! kernels and the macros name each other as `crate::llk::..`), names the unsafe layer at its root as tt-lab's
//! isa.rs does (`use llk::helpers::hw;`: that file's `crate::hw`), and is built by the test harness
//! (tests/python_tests/helpers/rust_kernels.py), which links it into the test's ELFs. helpers/hw.rs is the only
//! file with `unsafe`.
//!
//! What the C++ kernels take as template arguments (Dst sync mode, FP32 Dst, unpack to Dst, pack mode) are run-time
//! arguments here: one build of a test serves all its variants.

// A library: each test and each thread uses its part.
#![allow(dead_code, unused_macros)]

#[macro_use]
pub mod helpers;
pub mod kernels;
#[cfg(trisc = "math")]
pub mod sfpu;

pub use helpers::assert::set_asserts;
