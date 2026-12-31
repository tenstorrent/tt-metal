// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The hardware as a kernel of the probe sees it: one Tensix thread, as a value.
//!
//! `raw` is the trusted part. Charon is told to leave it opaque, so Aeneas writes its type and its functions as
//! declarations, and the Lean side gives them a meaning by hand (a list of the words issued): that meaning, and
//! this module, are what a proof about a kernel takes on trust. Everything else is translated.

/// A Tensix instruction: one of isa.rs's or isa_llk.rs's structs, or a word built by hand.
pub trait Instruction {
    fn word(self) -> u32;
}

impl Instruction for u32 {
    fn word(self) -> u32 {
        self
    }
}

pub mod raw {
    /// The thread's side of the hardware. Nothing of it can be named outside this module, so a kernel can only pass
    /// it on.
    pub struct Tensix {
        _hidden: (),
    }

    impl Tensix {
        /// One instruction word to the thread. In a build for the card this is the store to the instruction buffer
        /// (../../src/helpers/hw.rs `push`), or for a constant word its place in the code stream (`tti!`): to the
        /// thread the two are the same word in the same order.
        pub fn insn(&mut self, _word: u32) {
            // Only its declaration is read.
        }
    }
}

/// A Tensix thread with what its TRISC keeps about it: the hardware, and the SrcB format the thread was configured
/// for, which ../../src keeps in a static (kernels/math_common.rs `SRC_ZERO_FLAG_SRCB_FMT`).
pub struct Thread {
    pub tensix: raw::Tensix,
    pub srcb_format: u32,
}

/// A Tensix instruction with run-time fields.
pub fn push(thread: &mut Thread, instruction: impl Instruction) {
    thread.tensix.insn(instruction.word());
}

/// A Tensix instruction whose fields are constants. For the card it is the word in the code stream, encoded when
/// the kernel is compiled, where a field that overflows stops the build; here the encoding is part of what Lean sees,
/// and a field that fits is something to prove.
macro_rules! tti {
    ($thread:expr, $i:expr) => {
        $crate::hw::push($thread, $i)
    };
}
