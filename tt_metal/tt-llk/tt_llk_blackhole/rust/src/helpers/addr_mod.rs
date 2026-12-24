// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Address modifiers: eight per thread, each a set of steps an instruction applies to the counters after it runs.
//! The math modifiers step the SrcA, SrcB and Dst row counters and the fidelity phase; the pack modifiers step the
//! packer's source Y and Z. Modifiers 6 and 7 hold fixed values every kernel may rely on.
use super::cfg::defs::{
    ADDR_MOD_AB_SEC0_SrcAIncr, ADDR_MOD_BIAS_SEC0_BiasIncr, ADDR_MOD_DST_SEC0_DestIncr, ADDR_MOD_PACK_SEC0_YsrcIncr,
};

pub const AB_BASE: u32 = ADDR_MOD_AB_SEC0_SrcAIncr.addr;
pub const DST_BASE: u32 = ADDR_MOD_DST_SEC0_DestIncr.addr;
pub const BIAS_BASE: u32 = ADDR_MOD_BIAS_SEC0_BiasIncr.addr;
pub const PACK_BASE: u32 = ADDR_MOD_PACK_SEC0_YsrcIncr.addr;

/// A math address modifier: the row steps of SrcA, SrcB and Dst (`*_clr` returns the counter to zero instead).
#[derive(Clone, Copy)]
pub struct Math {
    pub srca_incr: u32,
    pub srca_clr: u32,
    pub srcb_incr: u32,
    pub srcb_clr: u32,
    pub dest_incr: u32,
    pub dest_clr: u32,
}

impl Math {
    pub const HOLD: Math = Math { srca_incr: 0, srca_clr: 0, srcb_incr: 0, srcb_clr: 0, dest_incr: 0, dest_clr: 0 };

    /// The modifier's ADDR_MOD_AB word.
    pub const fn ab(self) -> u32 {
        self.srca_incr | self.srca_clr << 7 | self.srcb_incr << 8 | self.srcb_clr << 15
    }

    /// Its ADDR_MOD_DST word (no fidelity step).
    pub const fn dst(self) -> u32 {
        self.dest_incr | self.dest_clr << 11
    }
}

/// A pack address modifier: the steps of the packer's source (Dst) Y and Z counters.
#[derive(Clone, Copy)]
pub struct Pack {
    pub y_src_incr: u32,
    pub y_src_clr: u32,
    pub z_src_incr: u32,
    pub z_src_clr: u32,
}

impl Pack {
    pub const fn word(self) -> u32 {
        self.y_src_incr | self.y_src_clr << 5 | self.z_src_incr << 12 | self.z_src_clr << 13
    }
}

/// Math address modifier `$index` takes `$m`: its AB, DST and BIAS words.
macro_rules! set_addr_mod {
    ($index:expr, $m:expr) => {{
        use $crate::llk::helpers::isa::SetC16;
        const M: $crate::llk::helpers::addr_mod::Math = $m;
        tti!(SetC16 { reg: $crate::llk::helpers::addr_mod::AB_BASE + $index, value: M.ab() });
        tti!(SetC16 { reg: $crate::llk::helpers::addr_mod::DST_BASE + $index, value: M.dst() });
        tti!(SetC16 { reg: $crate::llk::helpers::addr_mod::BIAS_BASE + $index, value: 0 });
    }};
}

/// Pack address modifier `$index` takes `$m`.
macro_rules! set_pack_addr_mod {
    ($index:expr, $m:expr) => {{
        use $crate::llk::helpers::isa::SetC16;
        const M: $crate::llk::helpers::addr_mod::Pack = $m;
        tti!(SetC16 { reg: $crate::llk::helpers::addr_mod::PACK_BASE + $index, value: M.word() });
    }};
}

/// The modifiers with a fixed value between kernels: one steps nothing, the other steps Dst by two rows (from one
/// SFPU vector to the next).
pub const ADDR_MOD_HOLD: u32 = 7;
pub const ADDR_MOD_NEXT_VECTOR: u32 = 6;

/// Gives the two their values.
#[inline(always)]
pub fn set_invariants() {
    set_addr_mod!(ADDR_MOD_HOLD, Math::HOLD);
    set_addr_mod!(ADDR_MOD_NEXT_VECTOR, Math { dest_incr: 2, ..Math::HOLD });
}
