// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The unsafe layer of the Blackhole LLK: Tensix instruction emission, the memory-mapped registers a TRISC reaches,
//! and the blocking loads and stores. `unsafe` appears only here; everything above calls these.
//!
//! The instruction emission (`Instruction`, `push`, `swizzle`, `tti!`) is that of tt-lab's src/fw/hw.rs
//! (https://github.com/tenstorrent/tt-lab), whose isa.rs the kernels take their instruction structs from. That file
//! is a BRISC's unsafe layer (float instructions, L1 records, the NoC), so a TRISC has this one of its own.
#![allow(unsafe_code)] // lib.rs denies it everywhere else
use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

/// Tensix GPRs as the TRISC sees them (64 words).
pub const REGFILE_BASE: u32 = 0xFFE0_0000;
/// A store here pushes one instruction to this TRISC's Tensix thread.
pub const INSTRN_BUF_BASE: u32 = 0xFFE4_0000;
/// Word 1 blocks until the thread's instructions drained, word 2 until its MOP expander is idle; the semaphores
/// follow at word `PC_BUF_SEMAPHORE_BASE`.
pub const PC_BUF_BASE: u32 = 0xFFE8_0000;
pub const PC_BUF_SEMAPHORE_BASE: u32 = 8;
/// Mailboxes by receiving thread: BRISC, unpack, math, pack.
pub const TENSIX_MAILBOX_BASE: [u32; 4] = [0xFFEC_0000, 0xFFEC_1000, 0xFFEC_2000, 0xFFEC_3000];
/// Config registers, state 0 (no kernel here flips the state id).
pub const TENSIX_CFG_BASE: u32 = 0xFFEF_0000;
pub const TENSIX_MOP_CFG_BASE: u32 = 0xFFB8_0000;

#[inline(always)]
pub fn rd32(addr: u32) -> u32 {
    // SAFETY: firmware addresses are memory-mapped registers or L1 words, always mapped and 4-aligned.
    unsafe { read_volatile(addr as usize as *const u32) }
}

#[inline(always)]
pub fn wr32(addr: u32, value: u32) {
    // SAFETY: as rd32.
    unsafe { write_volatile(addr as usize as *mut u32, value) }
}

/// A store the core has seen complete before it goes on: the load of the same word is ordered behind the store, and
/// the `and` needs the loaded value (ckernel.h store_blocking).
#[inline(always)]
pub fn store_blocking(addr: u32, value: u32) {
    // SAFETY: as rd32; the sequence touches only the word at `addr`.
    unsafe {
        asm!(
            "sw {v}, 0({p})",
            "lw {v}, 0({p})",
            "and x0, x0, {v}",
            v = inout(reg) value => _, // codespell:ignore inout
            p = in(reg) addr,
            options(nostack)
        )
    }
}

/// A load whose value has arrived before the core goes on (ckernel.h load_blocking).
#[inline(always)]
pub fn load_blocking(addr: u32) -> u32 {
    let value: u32;
    // SAFETY: as rd32.
    unsafe { asm!("lw {v}, 0({p})", "and x0, x0, {v}", v = out(reg) value, p = in(reg) addr, options(nostack)) }
    value
}

/// A Tensix instruction: one of isa.rs's or isa_llk.rs's structs, or a word built by hand (a MOP template slot).
pub trait Instruction {
    fn word(self) -> u32;
}

impl Instruction for u32 {
    #[inline(always)]
    fn word(self) -> u32 {
        self
    }
}

/// A Tensix instruction with run-time fields, through the instruction buffer (`TT_` in the C++ LLK).
#[inline(always)]
pub fn push(instruction: impl Instruction) {
    wr32(INSTRN_BUF_BASE, instruction.word());
}

pub const fn swizzle(word: u32) -> u32 {
    word.rotate_left(2)
}

/// A Tensix instruction whose fields are compile-time constants, placed in the code stream (`TTI_` in the C++ LLK,
/// sfpi's `.ttinsn`: the word rotated left by two). Evaluated at compile time.
macro_rules! tti {
    ($i:expr) => {{
        // SAFETY: a Tensix instruction word; the core passes it to its Tensix thread and touches no register or memory.
        #[allow(unsafe_code)]
        unsafe {
            core::arch::asm!(".4byte {w}", w = const $crate::llk::helpers::hw::swizzle(($i).word()), options(nostack))
        };
    }};
}

/// Stops the kernel where it stands, as LLK_ASSERT does in the test infrastructure: the host reads the core as halted
/// on an `ebreak`.
#[inline(never)]
#[cold]
pub fn assert_failed() -> ! {
    // SAFETY: ebreak halts the core; nothing follows.
    unsafe { asm!("ebreak", options(nostack)) };
    loop {}
}

// The registers by name -------------------------------------------------------------------------------------------

/// Config register `addr32` (a word index), state 0.
#[inline(always)]
pub fn cfg_wr(addr32: u32, value: u32) {
    wr32(TENSIX_CFG_BASE + addr32 * 4, value);
}

#[inline(always)]
pub fn gpr_wr(index: u32, value: u32) {
    wr32(REGFILE_BASE + index * 4, value);
}

/// Reads the GPR back: the read returns once the store before it has landed (ckernel.h sync_regfile_write).
#[inline(always)]
pub fn gpr_sync(index: u32) {
    let _ = rd32(REGFILE_BASE + index * 4);
}

#[inline(always)]
pub fn mop_cfg_wr(word: u32, value: u32) {
    wr32(TENSIX_MOP_CFG_BASE + word * 4, value);
}

#[inline(always)]
pub fn semaphore_addr(index: u32) -> u32 {
    PC_BUF_BASE + (PC_BUF_SEMAPHORE_BASE + index) * 4
}
