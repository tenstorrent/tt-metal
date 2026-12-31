// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A probe of the route from the Rust kernels to Lean through Aeneas: two SFPU kernels of ../../src/sfpu (abs and
//! fmod) in the form Aeneas can read, on the instruction structs the kernels use, which are mounted here as the
//! files are (tt-lab's isa.rs and helpers/isa_llk.rs).
//!
//! What differs from ../../src is hw.rs and how a kernel reaches it. There the hardware is global: `tti!` places a
//! word in the code stream, `push` stores to the instruction buffer, and the thread's own state is in static
//! variables. Aeneas reads none of that (inline assembly, raw pointers, interior mutability). Here a kernel is handed
//! the thread as a value, `&mut Thread`, and everything it does to the hardware goes through it. Aeneas turns that into
//! a function from the thread before to the thread after, and Lean statements are about what was issued in between.
#![no_std]
#![deny(unsafe_code)]

#[macro_use]
pub mod hw;
#[path = "../../../_out/tt_lab/isa.rs"]
pub mod isa;
#[path = "../../../src/helpers/isa_llk.rs"]
pub mod isa_llk;
pub mod sfpu;
