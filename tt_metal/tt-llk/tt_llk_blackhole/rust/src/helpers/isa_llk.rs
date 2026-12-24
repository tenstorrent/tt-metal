// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The Tensix instructions the Blackhole LLK issues that tt-lab's isa.rs (`super::isa`, that repository's file) has
//! no struct for, in that file's form: one struct each, the opcode in the top byte and the fields below it, as in
//! ckernel_ops.h's `TT_OP_*`. With them, the named values of the fields the kernels set, and the two instructions
//! isa.rs has with every field (UNPACR, PACR) filled the way the kernels here issue them.
//!
//! `tti!(Nop)` places a constant one in the code stream, `push(..)` writes a run-time one to the instruction buffer
//! (hw.rs), and `.word()` gives the word for a MOP template slot. An instruction a kernel starts using gets a struct
//! here, unless isa.rs has it.
#![allow(dead_code)] // every mode an instruction has is named, used or not
use super::hw::Instruction;
use super::isa::{PacrFields, UnpacrFields};

const fn op(opcode: u32, params: u32) -> u32 {
    (opcode << 24) + params
}

macro_rules! instruction {
    ($name:ident) => {
        impl Instruction for $name {
            #[inline(always)]
            fn word(self) -> u32 {
                $name::word(self)
            }
        }
    };
}

/// STALLWAIT / SEMWAIT: the instruction classes held back (p_stall STALL_*).
pub const STALL_TDMA: u32 = 0x1;
pub const STALL_SYNC: u32 = 0x2;
pub const STALL_PACK: u32 = 0x4;
pub const STALL_UNPACK: u32 = 0x8;
pub const STALL_XMOV: u32 = 0x10;
pub const STALL_THCON: u32 = 0x20;
pub const STALL_MATH: u32 = 0x40;
pub const STALL_CFG: u32 = 0x80;
pub const STALL_SFPU: u32 = 0x100;

/// STALLWAIT: what the held classes wait for (p_stall).
pub const WAIT_THCON: u32 = 0x1;
pub const WAIT_UNPACK0: u32 = 0x2;
pub const WAIT_UNPACK1: u32 = 0x4;
pub const WAIT_PACK: u32 = 0x8;
pub const WAIT_MATH: u32 = 0x10;
pub const WAIT_SRCA_CLR: u32 = 0x20;
pub const WAIT_SRCB_CLR: u32 = 0x40;
pub const WAIT_SRCA_VLD: u32 = 0x80;
pub const WAIT_SRCB_VLD: u32 = 0x100;
pub const WAIT_XMOV: u32 = 0x200;
pub const WAIT_TRISC_CFG: u32 = 0x400;
pub const WAIT_SFPU: u32 = 0x800;

/// SEMWAIT: hold while the semaphore is zero, or while it is at its maximum.
pub const SEM_WHILE_ZERO: u32 = 0x1;
pub const SEM_WHILE_MAX: u32 = 0x2;

/// PACR: the Dst read interfaces a pack reads through (p_pacr).
pub const PACR_ALL_INTF: u32 = 0b0000;
pub const PACR_ROW0: u32 = 0b0001;
pub const PACR_ROW0_TO_1: u32 = 0b0011;
pub const PACR_ROW0_AND_2: u32 = 0b0101;
pub const PACR_ROW1_AND_3: u32 = 0b1010;

/// UNPACR_NOP: what the unpacker does instead of unpacking (p_unpacr_nop).
pub const UNP_NOP_POP: u32 = 0b00;
pub const UNP_NOP_ZEROSRC: u32 = 0b01;
pub const UNP_NOP_NOP: u32 = 0b10;

/// NOP: a no-op on this Tensix thread.
#[derive(Clone, Copy)]
pub struct Nop;

impl Nop {
    pub const fn word(self) -> u32 {
        op(0x02, 0)
    }
}
instruction!(Nop);

/// DMANOP: a no-op that passes through the scalar unit, behind the SETDMAREG and WRCFG before it.
#[derive(Clone, Copy)]
pub struct DmaNop;

impl DmaNop {
    pub const fn word(self) -> u32 {
        op(0x60, 0)
    }
}
instruction!(DmaNop);

/// MOP: run a programmed macro-op template (`template` 0 or 1). Template 1 takes no operands.
#[derive(Clone, Copy)]
pub struct Mop {
    pub template: u32,
    pub loop_count: u32,
    pub zmask_lo16: u32,
}

impl Mop {
    pub const fn word(self) -> u32 {
        op(0x01, (self.template << 23) + (self.loop_count << 16) + self.zmask_lo16)
    }
}
instruction!(Mop);

/// ATGETM / ATRELM: take and release a Tensix mutex.
#[derive(Clone, Copy)]
pub struct AtGetM {
    pub mutex: u32,
}

impl AtGetM {
    pub const fn word(self) -> u32 {
        op(0xa0, self.mutex)
    }
}
instruction!(AtGetM);

#[derive(Clone, Copy)]
pub struct AtRelM {
    pub mutex: u32,
}

impl AtRelM {
    pub const fn word(self) -> u32 {
        op(0xa1, self.mutex)
    }
}
instruction!(AtRelM);

/// SEMINIT: set the semaphores in `sem_sel` (a bit mask) to `init_value`, with `max_value` as their ceiling.
#[derive(Clone, Copy)]
pub struct SemInit {
    pub max_value: u32,
    pub init_value: u32,
    pub sem_sel: u32,
}

impl SemInit {
    pub const fn word(self) -> u32 {
        op(0xa3, (self.max_value << 20) + (self.init_value << 16) + (self.sem_sel << 2))
    }
}
instruction!(SemInit);

/// SEMPOST: add one to the semaphores in `sem_sel`.
#[derive(Clone, Copy)]
pub struct SemPost {
    pub sem_sel: u32,
}

impl SemPost {
    pub const fn word(self) -> u32 {
        op(0xa4, self.sem_sel << 2)
    }
}
instruction!(SemPost);

/// SEMGET: take one from the semaphores in `sem_sel`.
#[derive(Clone, Copy)]
pub struct SemGet {
    pub sem_sel: u32,
}

impl SemGet {
    pub const fn word(self) -> u32 {
        op(0xa5, self.sem_sel << 2)
    }
}
instruction!(SemGet);

/// SEMWAIT: hold the `stall` classes while a semaphore in `sem_sel` is zero, or at its maximum (`cond`).
#[derive(Clone, Copy)]
pub struct SemWait {
    pub stall: u32,
    pub sem_sel: u32,
    pub cond: u32,
}

impl SemWait {
    pub const fn word(self) -> u32 {
        op(0xa6, (self.stall << 15) + (self.sem_sel << 2) + self.cond)
    }
}
instruction!(SemWait);

/// RMWCIB0..3: read-modify-write byte `byte` of config register `reg`: the bits in `mask` take `data`'s.
#[derive(Clone, Copy)]
pub struct RmwCib {
    pub byte: u32,
    pub mask: u32,
    pub data: u32,
    pub reg: u32,
}

impl RmwCib {
    pub const fn word(self) -> u32 {
        op(0xb3 + self.byte, (self.mask << 16) + (self.data << 8) + self.reg)
    }
}
instruction!(RmwCib);

/// ELWADD: Dst = SrcA + SrcB, eight rows.
#[derive(Clone, Copy)]
pub struct ElwAdd {
    pub clear_dvalid: u32,
    pub dest_accum_en: u32,
    pub broadcast: u32,
    pub addr_mod: u32,
    pub dst: u32,
}

impl ElwAdd {
    pub const fn word(self) -> u32 {
        op(
            0x28,
            (self.clear_dvalid << 22)
                + (self.dest_accum_en << 21)
                + (self.broadcast << 19)
                + (self.addr_mod << 14)
                + self.dst,
        )
    }
}
instruction!(ElwAdd);

/// INCRWC: step the register write counters; `d` Dst rows here.
#[derive(Clone, Copy)]
pub struct IncRwc {
    pub cr: u32,
    pub d: u32,
    pub b: u32,
    pub a: u32,
}

impl IncRwc {
    pub const fn word(self) -> u32 {
        op(0x38, (self.cr << 18) + (self.d << 14) + (self.b << 10) + (self.a << 6))
    }
}
instruction!(IncRwc);

/// UNPACR_NOP: an unpacker operation that reads nothing from L1; with `mode` `UNP_NOP_ZEROSRC` it zeroes the
/// unpacker's Src bank. `stall_clr_cntrl` makes it wait on the unpacker's own bank, as an UNPACR does.
#[derive(Clone, Copy)]
pub struct UnpacrNop {
    pub unpacker: u32,
    pub stream_id: u32,
    pub msg_clr_cnt: u32,
    pub set_dvalid: u32,
    pub clr_to1_fmt_ctrl: u32,
    pub stall_clr_cntrl: u32,
    pub bank_clr_ctrl: u32,
    pub src_clr_val_ctrl: u32,
    pub mode: u32,
}

impl UnpacrNop {
    pub const fn word(self) -> u32 {
        op(
            0x43,
            (self.unpacker << 23)
                + (self.stream_id << 16)
                + (self.msg_clr_cnt << 12)
                + (self.set_dvalid << 8)
                + (self.clr_to1_fmt_ctrl << 6)
                + (self.stall_clr_cntrl << 5)
                + (self.bank_clr_ctrl << 4)
                + (self.src_clr_val_ctrl << 2)
                + self.mode,
        )
    }

    /// Zero the unpacker's Src bank and hand it to the Matrix Unit: a data-valid with no L1 read behind it.
    pub const fn zero_and_set_dvalid(unpacker: u32) -> UnpacrNop {
        UnpacrNop {
            unpacker,
            stream_id: 0,
            msg_clr_cnt: 0,
            set_dvalid: 1,
            clr_to1_fmt_ctrl: 0,
            stall_clr_cntrl: 1,
            bank_clr_ctrl: 0,
            src_clr_val_ctrl: 0,
            mode: UNP_NOP_ZEROSRC,
        }
    }
}
instruction!(UnpacrNop);

/// An UNPACR on `unpacker` with the thread's context override, as every kernel here issues it: after it, channel 0
/// (L1) Z steps by `ch0_z` and channel 1 (the register side) Z by `ch1_z`; `set_dvalid` hands the Src bank to the
/// Matrix Unit.
pub const fn unpack_transfer(unpacker: u32, ch0_z: u32, ch1_z: u32, set_dvalid: u32) -> UnpacrFields {
    UnpacrFields {
        unpack_block_selection: unpacker,
        addr_mode: (ch1_z << 4) + ch0_z,
        cfg_context_cnt_inc: 0,
        cfg_context_id: 0,
        addr_cnt_context_id: 0,
        ovrd_thread_id: 1,
        set_dat_valid: set_dvalid,
        srcb_bcast: 0,
        zero_write2: 0,
        auto_inc_context_id: 0,
        row_search: 0,
        search_cache_flush: 0,
        last: 1,
    }
}

/// A PACR of the rows the `read_intf_sel` interfaces read, stepping the counters by pack address modifier
/// `addr_mod`. `concat` keeps the row open for the next PACR; `last` closes the tile.
pub const fn pack_rows(addr_mod: u32, read_intf_sel: u32, zero_write: u32, concat: u32, last: u32) -> PacrFields {
    PacrFields {
        cfg_context: 0,
        row_pad_zero: 0,
        dst_access_mode: 0,
        addr_mode: addr_mod,
        addr_cnt_context: 0,
        zero_write,
        read_intf_sel,
        ovrd_thread_id: 0,
        concat,
        ctxt_ctrl: 0,
        flush: 0,
        last,
    }
}

// The SFPU ------------------------------------------------------------------------------------------------------------
//
// The vector unit: 32 lanes, eight general registers (LReg 0 to 7) and constants. A load takes four Dst rows at
// every second column; a store puts them back.

/// LRegs that hold constants: 0.8373, 0 and 1 are fixed; 11 holds -1 by convention; 12 to 14 are an op's to program
/// through SFPCONFIG for the length of a call (sfpi's vConstFloatPrgm0 to 2). `const_lreg` finds the one that holds
/// a given FP32 value.
pub const LREG_0P8373: u32 = 8;
pub const LREG_ZERO: u32 = 9;
pub const LREG_ONE: u32 = 10;
pub const LREG_NEG_ONE: u32 = 11;
pub const LREG_PRGM0: u32 = 12;
pub const LREG_PRGM1: u32 = 13;
pub const LREG_PRGM2: u32 = 14;

/// The constant LReg whose value is the FP32 bit pattern `bits`, if there is one.
pub const fn const_lreg(bits: u32) -> Option<u32> {
    match bits {
        0x3f56_594b => Some(LREG_0P8373),
        0x0000_0000 => Some(LREG_ZERO),
        0x3f80_0000 => Some(LREG_ONE),
        0xbf80_0000 => Some(LREG_NEG_ONE),
        _ => None,
    }
}

/// SFPCONFIG's destination for the SFPU control register (LReg 11 to 14 are destinations too).
pub const SFPCONFIG_DEST_SFPU_CTRL: u32 = 15;

/// SFPABS: of sign-magnitude integers, or of floats.
pub const SFPABS_INT: u32 = 0;
pub const SFPABS_FLOAT: u32 = 1;

/// SFPSHFT: the shift amount is the immediate (negative: to the right) rather than `src`; with `USE_VC` the value
/// shifted is then `src` rather than `dest`.
pub const SFPSHFT_ARG_IMM: u32 = 1;
pub const SFPSHFT_ARITHMETIC: u32 = 2;
pub const SFPSHFT_ARG_IMM_USE_VC: u32 = 4;

/// SFPAND: `dest = LReg[imm] & src` rather than `dest & src`.
pub const SFPAND_USE_VB: u32 = 1;

/// SFPLE / SFPGT: what takes the compare's result. The compare is of sign-magnitude integers, which orders FP32
/// values as -NaN < -Inf < .. < -0 < +0 < .. < +Inf < +NaN.
pub const SFPCMP_SET_CC: u32 = 1;
pub const SFPCMP_MUTATE_STACK: u32 = 2;
pub const SFPCMP_MUTATE_OR: u32 = 4;
pub const SFPCMP_SET_VD: u32 = 8;

/// An SFPU instruction of the common shape: a 12-bit immediate, a source LReg, a destination LReg, a mode.
macro_rules! sfp_imm12 {
    ($(#[$doc:meta])* $name:ident, $opcode:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub struct $name {
            pub imm: u32,
            pub src: u32,
            pub dest: u32,
            pub mode: u32,
        }

        impl $name {
            pub const fn word(self) -> u32 {
                op($opcode, (self.imm << 12) + (self.src << 8) + (self.dest << 4) + self.mode)
            }
        }
        instruction!($name);
    };
}

sfp_imm12!(
    /// SFPSHFT: shift by the immediate or by an LReg.
    SfpShft,
    0x7a
);
sfp_imm12!(
    /// SFPABS: `dest = |src|`.
    SfpAbs,
    0x7d
);
sfp_imm12!(
    /// SFPAND: bitwise and.
    SfpAnd,
    0x7e
);
sfp_imm12!(
    /// SFPLE: lanes where `dest <= src` (as the mode's type).
    SfpLe,
    0x96
);
sfp_imm12!(
    /// SFPGT: lanes where `dest > src` (as the mode's type).
    SfpGt,
    0x97
);
sfp_imm12!(
    /// SFPDIVP2: add the immediate (or `src`) to `dest`'s exponent: a multiply by a power of two.
    SfpDivP2,
    0x76
);
sfp_imm12!(
    /// SFPEXEXP: `dest` takes `src`'s exponent, as an integer (biased or not, by the mode).
    SfpExExp,
    0x77
);
sfp_imm12!(
    /// SFPEXMAN: `dest` takes `src`'s mantissa, as an integer (with the hidden bit or padded, by the mode).
    SfpExMan,
    0x78
);
sfp_imm12!(
    /// SFPOR: bitwise or.
    SfpOr,
    0x7f
);
sfp_imm12!(
    /// SFPNOT: bitwise not.
    SfpNot,
    0x80
);
sfp_imm12!(
    /// SFPLZ: count `src`'s leading zeros (and set the lane flags, by the mode).
    SfpLz,
    0x81
);
sfp_imm12!(
    /// SFPSETMAN: `dest` takes `src` with its mantissa replaced (the immediate's, or `dest`'s).
    SfpSetMan,
    0x83
);
sfp_imm12!(
    /// SFPPUSHC: push the lane flags and enables onto the flag stack.
    SfpPushC,
    0x87
);
sfp_imm12!(
    /// SFPPOPC: pop the flag stack (or read its top, by the mode).
    SfpPopC,
    0x88
);
sfp_imm12!(
    /// SFPCOMPC: complement the lane flags within what the flag stack's top enables (an `else`).
    SfpCompC,
    0x8b
);
sfp_imm12!(
    /// SFPXOR: bitwise exclusive or.
    SfpXor,
    0x8d
);

/// SFPCAST: `dest` takes `src` converted between FP32 and a sign-magnitude integer (which way, and how rounded, by
/// the mode).
#[derive(Clone, Copy)]
pub struct SfpCast {
    pub src: u32,
    pub dest: u32,
    pub mode: u32,
}

impl SfpCast {
    pub const fn word(self) -> u32 {
        op(0x90, (self.src << 8) + (self.dest << 4) + self.mode)
    }
}
instruction!(SfpCast);

/// SFPMULI: `dest` times a BF16 immediate.
#[derive(Clone, Copy)]
pub struct SfpMulI {
    pub imm: u32,
    pub dest: u32,
    pub mode: u32,
}

impl SfpMulI {
    pub const fn word(self) -> u32 {
        op(0x74, (self.imm << 8) + (self.dest << 4) + self.mode)
    }
}
instruction!(SfpMulI);

/// SFPMUL24: `dest` takes the low or the high 23 bits (by the mode) of the product of `a`'s and `b`'s low 23 bits.
#[derive(Clone, Copy)]
pub struct SfpMul24 {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub dest: u32,
    pub mode: u32,
}

impl SfpMul24 {
    pub const fn word(self) -> u32 {
        op(0x98, (self.a << 16) + (self.b << 12) + (self.c << 8) + (self.dest << 4) + self.mode)
    }
}
instruction!(SfpMul24);

/// SFPLUT: the piecewise-linear lookup on LReg 3, with its coefficients in LReg 0 to 2; the result goes to `lreg`.
#[derive(Clone, Copy)]
pub struct SfpLut {
    pub lreg: u32,
    pub mode: u32,
    pub dst_addr: u32,
}

impl SfpLut {
    pub const fn word(self) -> u32 {
        op(0x73, (self.lreg << 20) + (self.mode << 16) + self.dst_addr)
    }
}
instruction!(SfpLut);

/// SFPLUTFP32: the FP32 lookup on LReg 3, with its coefficients in LReg 0 to 2 and 4 to 6 (the table's shape by the
/// mode); the result goes to `dest`.
#[derive(Clone, Copy)]
pub struct SfpLutFp32 {
    pub dest: u32,
    pub mode: u32,
}

impl SfpLutFp32 {
    pub const fn word(self) -> u32 {
        op(0x95, (self.dest << 4) + self.mode)
    }
}
instruction!(SfpLutFp32);

/// SFPLOADMACRO: an SFPLOAD that also starts one of the programmed instruction sequences (`lreg` holds the sequence
/// in its upper bits and the LReg in its lower two).
#[derive(Clone, Copy)]
pub struct SfpLoadMacro {
    pub lreg: u32,
    pub format: u32,
    pub addr_mod: u32,
    pub dst_addr: u32,
}

impl SfpLoadMacro {
    pub const fn word(self) -> u32 {
        op(0x93, (self.lreg << 20) + (self.format << 16) + (self.addr_mod << 13) + self.dst_addr)
    }
}
instruction!(SfpLoadMacro);

/// SFPSETSGN: the sign is `dest`'s own (isa.rs names the other source, `SETSGN_IMM`).
pub const SETSGN_FROM_DEST: u32 = 0;

/// SFPCAST: a sign-magnitude integer to FP32, rounded to nearest even or stochastically; the absolute value of a
/// two's complement integer; a two's complement integer to sign-magnitude, or back.
pub const SFPCAST_SM32_TO_FP32_RNE: u32 = 0;
pub const SFPCAST_SM32_TO_FP32_RNS: u32 = 1;
pub const SFPCAST_INT32_ABS: u32 = 2;
pub const SFPCAST_INT32_SM32: u32 = 3;

// SFPLOADMACRO's configuration ----------------------------------------------------------------------------------------
//
// Besides its load, an SFPLOADMACRO schedules up to four instructions, one on each sub-unit of the SFPU (simple, MAD,
// round, store), as the one of four programmed sequences it names says. A sequence takes its instructions from four
// instruction templates, and one control word says how the sequences store and how their delays are counted.

/// As the destination LReg of an SFPU instruction (plus the template's index, 0 to 3): the instruction is not
/// executed, and its word becomes that instruction template.
pub const MACRO_TEMPLATE0: u32 = 12;

/// SFPCONFIG's destinations for a sequence (plus the sequence's index, 0 to 3) and for the control word.
pub const SFPCONFIG_DEST_MACRO_SEQ0: u32 = 4;
pub const SFPCONFIG_DEST_MACRO_CTRL: u32 = 8;

/// What a sequence runs on a sub-unit: nothing, an SFPNOP, an SFPSTORE (the store sub-unit's), or an instruction
/// template (plus the template's index).
pub const MACRO_RUN_NOTHING: u32 = 0;
pub const MACRO_RUN_NOP: u32 = 2;
pub const MACRO_RUN_STORE: u32 = 3;
pub const MACRO_RUN_TEMPLATE0: u32 = 4;

/// How the SFPLOADMACRO's LReg enters a scheduled instruction. With neither flag it is the instruction's `src` (the
/// hardware's VC) and its destination. `MACRO_LREG16` sends the result to LReg 16 instead, a register only a load
/// macro reaches; on the store sub-unit it makes LReg 16 the one stored. `MACRO_LREG_AS_VB` makes the LReg the
/// instruction's other operand (the hardware's VB); on the store sub-unit it leaves the stored LReg as the template
/// has it (LReg 0 for `MACRO_RUN_STORE`).
pub const MACRO_LREG16: u32 = 0x40;
pub const MACRO_LREG_AS_VB: u32 = 0x80;

/// A sequence's byte for one sub-unit: what it runs (`MACRO_RUN_*`), the flags above, and `delay` (0 to 7), which
/// is how long it waits past the cycle after the SFPLOADMACRO, in cycles or in SFPU instructions issued (the
/// control word says which).
pub const fn macro_step(run: u32, delay: u32, flags: u32) -> u32 {
    flags | delay << 3 | run
}

/// A sequence, from its four sub-units' bytes.
pub const fn macro_sequence(simple: u32, mad: u32, round: u32, store: u32) -> u32 {
    simple | mad << 8 | round << 16 | store << 24
}

/// The control word: the format of the sequences' stores (an `SfpFormat`), the sequences that store in their
/// SFPLOADMACRO's format instead (a bit each, sequence 0's the lowest), and the sub-units whose delays count SFPU
/// instructions issued rather than cycles (a bit each, the simple sub-unit's the lowest).
pub const fn macro_ctrl(store_format: u32, store_as_loaded: u32, count_instructions: u32) -> u32 {
    store_format | store_as_loaded << 4 | count_instructions << 8
}

/// SFPLZ: the lane flags stay as they are, or are set where `src` is not zero (`CC_NE0`); `CC_COMP` then inverts
/// them. `NOSGN` leaves `src`'s sign bit out of the count.
pub const SFPLZ_CC_NONE: u32 = 0;
pub const SFPLZ_CC_NE0: u32 = 2;
pub const SFPLZ_NOSGN: u32 = 4;
pub const SFPLZ_CC_COMP: u32 = 8;

/// SFPEXEXP: the exponent less its bias of 127, or as the float holds it; and the lane flags it sets (none by
/// default): the lanes whose result is negative, or with `CC_COMP` beside it the others.
pub const SFPEXEXP_DEBIAS: u32 = 0;
pub const SFPEXEXP_NODEBIAS: u32 = 1;
pub const SFPEXEXP_CC_SGN: u32 = 2;
pub const SFPEXEXP_CC_COMP: u32 = 8;

/// SFPEXMAN: the mantissa with the hidden one above its 23 bits, or the 23 bits alone.
pub const SFPEXMAN_PAD8: u32 = 0;
pub const SFPEXMAN_PAD9: u32 = 1;

/// SFPSHFT with none of its mode bits: `dest` shifted by the amount in `src` (negative: to the right), zeros
/// shifted in.
pub const SFPSHFT_NONE: u32 = 0;

/// SFP_STOCH_RND: FP32's magnitude to an integer of 0 to 255 (isa.rs names the two conversions to floats).
pub const STOCH_FP32_TO_UINT8: u32 = 2;

/// SFPDIVP2: the immediate is added to `src`'s exponent, which wraps (an infinity or a NaN stays as it is), rather
/// than replacing it.
pub const SFPDIVP2_ADD: u32 = 1;

/// SFPSETMAN: the mantissa is the immediate's, its 12 bits the top of the 23, rather than `dest`'s.
pub const SFPSETMAN_IMM: u32 = 1;

/// SFPSHFT: `dest` shifted by the amount in `src`, zeros filling in: the mode with none of `SFPSHFT_ARG_IMM`,
/// `SFPSHFT_ARITHMETIC` and `SFPSHFT_ARG_IMM_USE_VC`.
pub const SFPSHFT_BY_LREG: u32 = 0;

/// SFP_STOCH_RND: FP32 to a sign-magnitude integer whose magnitude is held to 7 or to 15 bits (isa.rs names the
/// conversions to FP16 and BF16 precision).
pub const STOCH_FP32_TO_SMAG8: u32 = 3;
pub const STOCH_FP32_TO_SMAG16: u32 = 7;

/// SFPPUSHC and SFPPOPC: a plain push of the lane flags and enables, and a plain pop.
pub const SFPPUSHC_PUSH: u32 = 0;
pub const SFPPOPC_POP: u32 = 0;

/// SFP_STOCH_RND: the conversions of FP32 to an integer of 16 bits, unsigned (the magnitude, at most 65535) or
/// sign-magnitude (at most 32767 either way); isa.rs names the two to a narrower float. `STOCH_IMM8` is sfpi's
/// SFPSTOCHRND_MOD1_IMM8: a conversion that shifts bits out of an integer takes their count from the immediate, not
/// from LReg `b`. The conversions from FP32 shift none out.
pub const STOCH_FP32_TO_UINT16: u32 = 6;
pub const STOCH_IMM8: u32 = 8;

/// SFPCONFIG's destination for a load macro's instruction template (plus the template's index, 0 to 3), which takes
/// LReg 0 as the instruction's word: the way to program a template with an instruction whose own destination LReg
/// must stay as it is, where `MACRO_TEMPLATE0` as the destination would replace it.
pub const SFPCONFIG_DEST_MACRO_INST0: u32 = 0;

/// SFPLUT: the result keeps the sign of the looked-up value (LReg 3), rather than the sign the segment's line gives.
pub const SFPLUT_SGN_RETAIN: u32 = 4;

/// SFPOR: `dest = LReg[imm] | src` rather than `dest | src`.
pub const SFPOR_USE_VB: u32 = 1;

/// LReg 15, read-only: lane `i` holds the integer `2 * i` (sfpi's vConstTileId).
pub const LREG_LANE_ID: u32 = 15;

/// SFPMOV with `MOV_FROM_SPECIAL`: as `src`, the hardware PRNG. Every lane takes its own generator's 32 bits, and
/// the generator steps.
pub const MOV_SPECIAL_PRNG: u32 = 9;

/// SFPMUL24: the low 23 bits of the product, or the high 23.
pub const SFPMUL24_LOWER: u32 = 0;
pub const SFPMUL24_UPPER: u32 = 1;

/// SFPSETMAN: the mantissa is `dest`'s own low 23 bits (the other source is the immediate).
pub const SFPSETMAN_FROM_DEST: u32 = 0;

/// SFPLUTFP32: the table's shape (three FP32 segments; six FP16 segments with the `|x|` breakpoints 0.5, 1, 1.5, 2,
/// 3, or 0.5, 1, 1.5, 2, 4; three FP16 segments), and with `SGN_RETAIN` the result takes the input's sign instead of
/// the segment's own.
pub const SFPLUTFP32_FP32_3ENTRY: u32 = 0;
pub const SFPLUTFP32_FP16_6ENTRY_TABLE1: u32 = 2;
pub const SFPLUTFP32_FP16_6ENTRY_TABLE2: u32 = 3;
pub const SFPLUTFP32_FP16_3ENTRY: u32 = 10;
pub const SFPLUTFP32_SGN_RETAIN: u32 = 4;

/// SFPENCC with none of its mode bits: lane enabling by the flags stays as it is, and every lane's flag is set.
pub const ENCC_NONE: u32 = 0;
