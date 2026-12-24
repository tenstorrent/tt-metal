// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Macro-ops: a thread's MOP expander issues a programmed pattern of instructions for one MOP instruction. The
//! kernels here use template 1, two nested loops:
//!
//! ```text
//! repeat outer_count:
//!     start_op
//!     repeat inner_count: op, alternate_op
//!     end_op, second_end_op
//! ```
//!
//! A NOP in a slot issues nothing. The last op of the inner loop's last pass is replaced: by `last_outer_op` in the
//! last outer pass, by `last_inner_op` in the others.
use super::hw::mop_cfg_wr;
use super::isa_llk::{Mop, Nop};
use super::sync::mop_sync;

const NOP: u32 = Nop.word();

/// A template 1 program. `end_ops` is false for a loop written without end ops: its second end op slot is then left
/// as it was.
#[derive(Clone, Copy)]
pub struct Template1 {
    pub outer_count: u32,
    pub inner_count: u32,
    pub start_op: u32,
    pub end_op: u32,
    pub second_end_op: u32,
    pub op: u32,
    pub alternate_op: u32,
    pub last_outer_op: u32,
    pub last_inner_op: u32,
    pub end_ops: bool,
}

impl Template1 {
    /// `outer_count` passes of: `inner_count` times `op`.
    pub const fn new(outer_count: u32, inner_count: u32, op: u32) -> Template1 {
        Template1 {
            outer_count,
            inner_count,
            start_op: NOP,
            end_op: NOP,
            second_end_op: NOP,
            op,
            alternate_op: NOP,
            last_outer_op: op,
            last_inner_op: op,
            end_ops: false,
        }
    }

    /// With `start_op` at the head of every outer pass.
    pub const fn start(mut self, start_op: u32) -> Template1 {
        self.start_op = start_op;
        self
    }

    /// With `alternate_op` after `op` in the inner loop; it is then the op the last passes replace.
    pub const fn alternate(mut self, alternate_op: u32) -> Template1 {
        self.alternate_op = alternate_op;
        self.last_outer_op = alternate_op;
        self.last_inner_op = alternate_op;
        self
    }

    /// With `end_op` at the tail of every outer pass.
    pub const fn end(mut self, end_op: u32) -> Template1 {
        self.end_op = end_op;
        self.end_ops = true;
        self
    }

    /// The last inner op of the last outer pass.
    pub const fn last_outer(mut self, op: u32) -> Template1 {
        self.last_outer_op = op;
        self
    }

    /// The last inner op of every outer pass but the last.
    pub const fn last_inner(mut self, op: u32) -> Template1 {
        self.last_inner_op = op;
        self
    }

    /// Writes the program to the thread's template registers, once the expander is idle.
    #[inline(always)]
    pub fn program(self) {
        mop_sync();
        mop_cfg_wr(0, self.outer_count);
        mop_cfg_wr(1, self.inner_count);
        mop_cfg_wr(2, self.start_op);
        mop_cfg_wr(3, self.end_op);
        if self.end_ops {
            mop_cfg_wr(4, self.second_end_op);
        }
        mop_cfg_wr(5, self.op);
        mop_cfg_wr(6, self.alternate_op);
        mop_cfg_wr(7, self.last_outer_op);
        mop_cfg_wr(8, self.last_inner_op);
    }
}

/// Runs the programmed template 1.
#[inline(always)]
pub fn run_template1() {
    tti!(Mop { template: 1, loop_count: 0, zmask_lo16: 0 });
}
