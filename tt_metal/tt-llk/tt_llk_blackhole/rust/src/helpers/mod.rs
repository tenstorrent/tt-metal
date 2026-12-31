// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What every kernel is written with (the C++ LLK's common/inc): access to the hardware, the instruction
//! encodings, and the small layers over them.
//!
//! - `hw`: the unsafe layer. Instruction emission (`tti!`, `push`), memory-mapped registers, blocking accesses.
//! - `assert`: `llk_assert!`.
//! - `isa`: one struct per Tensix instruction: tt-lab's src/fw/isa.rs (https://github.com/tenstorrent/tt-lab), the
//!   file as that repository has it. The build places it in `_out/tt_lab/` (the harness's rust_kernels.py).
//! - `isa_llk`: the instructions and named field values the LLK needs that isa.rs does not have.
//! - `cfg`: config register fields and the ways to write them.
//! - `sync`: waits, semaphores, the mutex, mailboxes.
//! - `mop`: macro-op templates.
//! - `scalar`: the Tensix GPRs.
//! - `addr_mod`: address modifiers.
//! - `defs`: tile geometry, data formats, GPR assignments, the kernels' modes.

#[macro_use]
pub mod hw;
#[macro_use]
pub mod assert;
#[path = "../../_out/tt_lab/isa.rs"]
pub mod isa;
pub mod isa_llk;
#[macro_use]
pub mod cfg;
#[macro_use]
pub mod addr_mod;
pub mod defs;
pub mod mop;
pub mod scalar;
pub mod sync;
