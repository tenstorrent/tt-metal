// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Writes to the Tensix config registers. A register field is a `Field`: its word's index, its shift and its mask,
//! as cfg_defines.h gives them (`defs`, generated from that header by the build). The three ways to write one:
//!
//! - through the thread's config unit, in order with its other instructions: `rmw` (state registers, one RMWCIB per
//!   byte the field touches) and `setc16` (thread registers, the whole 16-bit word);
//! - from a GPR, also in order: `wrcfg`;
//! - by a store from the RISC (`hw::cfg_wr`), which no Tensix instruction orders: the caller waits first.
use super::hw::push;
use super::isa::{SetC16, WrCfg};
use super::isa_llk::RmwCib;

/// Every field of cfg_defines.h, under the header's names.
#[allow(non_upper_case_globals, dead_code)]
pub mod defs {
    include!("../../_out/gen/cfg_defines.rs");
}

/// One field of a config register.
#[derive(Clone, Copy)]
pub struct Field {
    pub addr: u32,
    pub shamt: u32,
    pub mask: u32,
}

impl Field {
    /// `value` at the field's place in its word.
    pub const fn place(self, value: u32) -> u32 {
        (value << self.shamt) & self.mask
    }

    /// The same field of the register's section `sec`: THCON sections are 48 words apart.
    pub const fn thcon_sec(self, sec: u32) -> Field {
        Field { addr: self.addr + 48 * sec, shamt: self.shamt, mask: self.mask }
    }
}

/// The bits `mask` of state config word `addr` take `data`'s: one RMWCIB per byte the mask touches, low to high.
#[inline(always)]
pub fn rmw_word(addr: u32, mask: u32, data: u32) {
    let mut byte = 0;
    while byte < 4 {
        let m = (mask >> (8 * byte)) & 0xff;
        if m != 0 {
            push(RmwCib { byte, mask: m, data: (data >> (8 * byte)) & 0xff, reg: addr });
        }
        byte += 1;
    }
}

/// State field `field` takes `value` (which fits the field).
#[inline(always)]
pub fn rmw(field: Field, value: u32) {
    rmw_word(field.addr, field.mask, value << field.shamt);
}

/// The same with a field and a value known at compile time: the instructions sit in the code stream.
macro_rules! cfg_rmw {
    ($addr:expr, $mask:expr, $data:expr) => {{
        use $crate::llk::helpers::isa_llk::RmwCib;
        const ADDR: u32 = $addr;
        const MASK: u32 = $mask;
        const DATA: u32 = $data;
        if MASK & 0xff != 0 {
            tti!(RmwCib { byte: 0, mask: MASK & 0xff, data: DATA & 0xff, reg: ADDR });
        }
        if MASK & 0xff00 != 0 {
            tti!(RmwCib { byte: 1, mask: (MASK >> 8) & 0xff, data: (DATA >> 8) & 0xff, reg: ADDR });
        }
        if MASK & 0xff_0000 != 0 {
            tti!(RmwCib { byte: 2, mask: (MASK >> 16) & 0xff, data: (DATA >> 16) & 0xff, reg: ADDR });
        }
        if MASK & 0xff00_0000 != 0 {
            tti!(RmwCib { byte: 3, mask: MASK >> 24, data: DATA >> 24, reg: ADDR });
        }
    }};
    ($field:expr, $value:expr) => {
        cfg_rmw!($field.addr, $field.mask, ($value) << $field.shamt)
    };
}

/// Thread config word `addr` takes the low 16 bits of `value` (the word's other fields with it).
#[inline(always)]
pub fn setc16(addr: u32, value: u32) {
    push(SetC16 { reg: addr, value: value & 0xffff });
}

/// State config word `addr` takes GPR `gpr`.
#[inline(always)]
pub fn wrcfg(gpr: u32, addr: u32) {
    push(WrCfg { gpr, wr128b: false, cfg_reg: addr });
}
