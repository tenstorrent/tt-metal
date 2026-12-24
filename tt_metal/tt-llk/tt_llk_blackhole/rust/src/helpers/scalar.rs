// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The Tensix GPRs: 64 registers the scalar unit writes in order with the thread's instructions, and which WRCFG
//! copies into config registers.
use super::hw::push;
use super::isa::SetDmaReg;

/// The low half of `gpr` takes `value` (16 bits).
#[inline(always)]
pub fn set_low(gpr: u32, value: u32) {
    push(SetDmaReg { value, half_reg: 2 * gpr });
}

/// The high half of `gpr` takes `value` (16 bits).
#[inline(always)]
pub fn set_high(gpr: u32, value: u32) {
    push(SetDmaReg { value, half_reg: 2 * gpr + 1 });
}

/// `gpr` takes `value`: low half, then high half.
#[inline(always)]
pub fn set(gpr: u32, value: u32) {
    set_low(gpr, value & 0xffff);
    set_high(gpr, value >> 16);
}
