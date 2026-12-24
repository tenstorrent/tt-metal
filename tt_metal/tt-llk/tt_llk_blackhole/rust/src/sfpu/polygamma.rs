// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The polygamma function of a float tile (ckernel_sfpu_polygamma.h): the derivative of order `n`, 1 or more, of
//! the digamma function,
//!
//! ```text
//! polygamma(n, x) = scale * (1 / x^(n+1) + 1 / (x+1)^(n+1) + 1 / (x+2)^(n+1) + ..),   scale = (-1)^(n+1) n!
//! ```
//!
//! The first six terms are computed as they stand: a reciprocal, raised to the power `n + 1`. The rest of the sum is
//! its Euler-Maclaurin tail at `z = x + 6`, a polynomial in `1 / z^2` plus a term in `1 / z`, times `1 / z^n`. The
//! scale is a factor of every term rather than of the finished sum, which without it can leave FP32's range while
//! the result is still inside.
//!
//! The order and the scale are arguments of the C++ kernel. Where the compiler knows them, as it does in the test,
//! it folds them into the instructions: how many multiplies a power takes, the tail's coefficients, the form each
//! constant is loaded in. Here they are known at run time only, and every one of those choices is made the way the
//! compiler makes it, by the rule it follows.
//!
//! No rule gives the LRegs the compiler keeps the values in: they change from order to order, with the Dst width,
//! and with the number of vectors a call covers. `calculate` has them as a table, a row an order, for the instances
//! of the C++ kernel that were compiled and recorded: the orders 1 to 11 with a 32-bit Dst, and order 1 with a
//! 16-bit Dst, each for the 32 vectors of a whole tile. Any other order needs a row of its own, read from its own
//! compiled kernel.
//!
//! The reciprocal and its init are copies of ckernel_sfpu_recip.h's (sfpu_reciprocal_iter, sfpu_reciprocal_init),
//! and the tail's polynomial is ckernel_sfpu_polyval.h's Horner evaluation written out.
//!
//! None of the compiled kernels has an SFPNOP: where an instruction reads the result of the SFPMAD before it,
//! Blackhole holds it back a cycle by itself.
//!
//! The functions here are kept out of one another (`inline(never)`), and each ends in the call of the next where
//! it can. A TRISC's stack is 512 bytes, about half of them in use when `calculate` is called, and what is the same
//! from vector to vector the compiler keeps in registers that it first saves there: with the whole calculation
//! inlined into the loop over the vectors, that was 370 bytes.
use super::*;
use crate::llk::kernels::math_common;

/// The terms of the sum computed as they stand, `k` from 0 (the C++ kernel's NUM_TERMS); the tail is taken at
/// `x + NUM_TERMS`.
const NUM_TERMS: u32 = 6;

const ONE: u32 = 0x3f80_0000; // 1.0
const NEG_ONE: u32 = 0xbf80_0000; // -1.0
const TWO: u32 = 0x4000_0000; // 2.0

/// -0.0 as a BF16 immediate: what the reciprocal's `- 0.0f` adds.
const NEG_ZERO: u32 = 0x8000;

// The reciprocals of the divisors of the tail's coefficients. The test builds the C++ kernel with -ffast-math, under
// which a division by a constant is a multiply by the constant's reciprocal, itself rounded to FP32.
const FRAC_1_12: f32 = 1.0 / 12.0;
const FRAC_1_720: f32 = 1.0 / 720.0;
const FRAC_1_30240: f32 = 1.0 / 30240.0;

/// The highest order `calculate` has the LRegs of.
const MAX_ORDER: u32 = 11;

/// The row counters to zero, and the reciprocal's constant (polygamma_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    reciprocal_init(approximation_mode);
}

/// Programmable constant 0 takes 2.0, which the reciprocal's Newton-Raphson steps subtract (sfpu_reciprocal_init of
/// ckernel_sfpu_recip.h). The approximate reciprocal has no such step and needs no constant.
fn reciprocal_init(approximate: bool) {
    if !approximate {
        set_prgm_float(LREG_PRGM0, TWO);
    }
}

/// The integer part of the FP32 value of bit pattern `bits` (the C++ kernel's `int(float)`), for a value from 1 up
/// to 2^24; any other value gives 0, which is no order. (Rust's own conversion saturates, which on a core with no
/// float instructions is four library calls.)
const fn to_int(bits: u32) -> u32 {
    // The sign and the exponent, which is biased by 127: a value in [1, 2^24) has 127 to 150 here.
    let exponent = bits >> 23;
    if exponent < 127 || exponent > 150 {
        return 0;
    }
    // The mantissa with its hidden one is the value times 2^(150 - exponent).
    ((bits & 0x7f_ffff) | 0x80_0000) >> (150 - exponent)
}

/// `(-1)^(n+1) n!` as FP32 bits: the scale of order `n`.
#[inline(never)]
fn scale_of(n: u32) -> u32 {
    let mut scale = 1.0f32;
    for i in 2..=n {
        scale *= -(i as f32);
    }
    scale.to_bits()
}

/// The FP16 pattern (a sign bit, 5 exponent bits biased by 15, 10 mantissa bits) of the FP32 value of bit pattern
/// `bits`, where sfpi loads the value that way: its exponent is -14 to 15, and its mantissa fits 10 bits.
const fn as_fp16(bits: u32) -> Option<u32> {
    let exponent = (bits >> 23) & 0xff;
    if bits & 0x1fff != 0 || exponent < 127 - 14 || exponent > 127 + 15 {
        return None;
    }
    Some((bits >> 31) << 15 | (exponent - (127 - 15)) << 10 | (bits >> 13) & 0x3ff)
}

/// LReg `lreg` takes the FP32 constant of bit pattern `bits`, the way sfpi loads one that no constant LReg holds:
/// in one SFPLOADI where the value is exact as BF16 or as FP16, else the low half and then the high half
/// (`sfpu::load_float` with the FP16 form).
#[inline(always)]
fn load_constant(lreg: u32, bits: u32) {
    if bits & 0xffff == 0 {
        push(SfpLoadI { lreg, format: ImmFormat::Bf16, imm: bits >> 16 });
    } else if let Some(fp16) = as_fp16(bits) {
        push(SfpLoadI { lreg, format: ImmFormat::Fp16, imm: fp16 });
    } else {
        push(SfpLoadI { lreg, format: ImmFormat::UInt16, imm: bits & 0xffff });
        push(SfpLoadI { lreg, format: ImmFormat::High16, imm: bits >> 16 });
    }
}

/// The LReg an instruction reads the FP32 constant of bit pattern `bits` from: the constant LReg that holds the
/// value, read in place, or else `lreg`, which is loaded here.
#[inline(never)]
fn constant(lreg: u32, bits: u32) -> u32 {
    match const_lreg(bits) {
        Some(constant) => constant,
        None => {
            load_constant(lreg, bits);
            lreg
        }
    }
}

/// LReg `dest` takes `a * b + c`, `c` being the FP32 constant of bit pattern `bits`, which goes through LReg `lreg`
/// if it has to be loaded (`constant`).
#[inline(never)]
fn mad_constant(a: u32, b: u32, lreg: u32, bits: u32, dest: u32) {
    let c = constant(lreg, bits);
    push(SfpMad { a, b, c, dest, mode: MAD_NONE });
}

/// Hex digit `index` of a row's word, the lowest being digit 0: an LReg.
const fn digit(lregs: u32, index: u32) -> u32 {
    (lregs >> (4 * index)) & 0xf
}

/// `1 / x` (sfpu_reciprocal_iter of ckernel_sfpu_recip.h, not normalized): SFPARECIP's estimate, improved by
/// `max_iter` Newton-Raphson steps, 2 or 1. A step is `y = y * (2 - x * y)`; the kernel computes `t = x * y - 2`
/// and `y * -t - 0.0`, since on Blackhole the NaN that `x` = 0 or infinity gives `t` is positive, and `t < 0` then
/// says where the step is to be taken. The other lanes keep the estimate: infinity for 0, 0 for infinity.
///
/// The arguments after `max_iter` are LRegs: of the argument `x`; of the estimate `y`; of the first step's `t` and
/// `y1`; of the second step's `t` (`t2`) and the -0.0 it adds; of the result. A reciprocal of one step has neither
/// of the second step's, and its `y1` is the LReg of its -0.0.
#[inline(never)]
fn reciprocal_iter(max_iter: u32, x: u32, y: u32, t: u32, y1: u32, t2: u32, neg_zero: u32, result: u32) {
    push(SfpARecip { src: x, dest: y, mode: RecipMode::Recip });
    // t = x * y - 2
    push(SfpMad { a: x, b: y, c: LREG_PRGM0, dest: t, mode: MAD_NEGATE_C });
    if max_iter > 1 {
        // y1 = y * -t - 0.0, the -0.0 loaded into y1's own LReg.
        push(SfpLoadI { lreg: y1, format: ImmFormat::Bf16, imm: NEG_ZERO });
        push(SfpMad { a: t, b: y, c: y1, dest: y1, mode: MAD_NEGATE_A });
        // v_if (t < 0), in the cycle y1 takes to arrive.
        push(SfpGt { imm: 0, src: t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // t = x * y1 - 2 and y = y1 * -t - 0.0, which the compiler issues as -t = 2 - x * y1 and y1 * -t + -0.0.
        push(SfpMad { a: x, b: y1, c: LREG_PRGM0, dest: t2, mode: MAD_NEGATE_A });
        push(SfpLoadI { lreg: neg_zero, format: ImmFormat::Bf16, imm: NEG_ZERO });
        if result != y {
            // The result is wanted in another LReg than the estimate's: the estimate goes there first, in every
            // lane, for the lanes the step leaves alone.
            push(SfpMov { src: y, dest: result, mode: MOV_ALL_LANES });
        }
        push(SfpMad { a: y1, b: t2, c: neg_zero, dest: result, mode: MAD_NONE });
    } else {
        // v_if (t < 0) { y = y * -t - 0.0 }
        push(SfpGt { imm: 0, src: t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        push(SfpLoadI { lreg: y1, format: ImmFormat::Bf16, imm: NEG_ZERO });
        push(SfpMad { a: t, b: y, c: y1, dest: result, mode: MAD_NEGATE_A });
    }
    // v_endif
    tti!(ALL_LANES);
}

/// `val` of the C++ kernel's `power` lambda: in an LReg, or still the scale it starts as in a term, which is a
/// constant. The scale comes with the term's word of the row, for the LReg `val` takes at its first multiply and
/// the LReg of the scale.
#[derive(Clone, Copy)]
enum Val {
    LReg(u32),
    Scale(u32),
}

/// What one call derives from the arguments of the C++ kernel before its loop over the vectors. The floats are FP32
/// bit patterns.
struct Polygamma {
    iterations: u32,
    is_fp32_dest_acc_en: bool,
    n: u32,
    scale: u32,
    /// The tail polynomial's coefficients, lowest first: scale / n, scale (n+1) / 12, -scale (n+1)(n+2)(n+3) / 720
    /// and scale (n+1)(n+2)(n+3)(n+4)(n+5) / 30240.
    c_b0: u32,
    c_b2: u32,
    c_b4: u32,
    c_b6: u32,
    /// scale / 2.
    half_scale: u32,
}

impl Polygamma {
    /// The head of calculate_polygamma: `n` is the order and `scale_packed` its scale, as FP32 bits.
    #[inline(never)]
    fn new(iterations: u32, is_fp32_dest_acc_en: bool, n: u32, scale_packed: u32) -> Polygamma {
        // The coefficients of the Euler-Maclaurin tail, from the Bernoulli numbers B2 = 1/6, B4 = -1/30 and
        // B6 = 1/42, computed as the compiler folds the C++ kernel's floats: every step rounded to FP32.
        let scale = f32::from_bits(scale_packed);
        let (nf, n1, n2, n3) = (n as f32, (n + 1) as f32, (n + 2) as f32, (n + 3) as f32);
        let (n4, n5) = ((n + 4) as f32, (n + 5) as f32);
        let n1_n2_n3 = n1 * n2 * n3;
        Polygamma {
            iterations,
            is_fp32_dest_acc_en,
            n,
            scale: scale_packed,
            c_b0: (scale / nf).to_bits(),
            c_b2: (scale * n1 * FRAC_1_12).to_bits(),
            c_b4: (-scale * n1_n2_n3 * FRAC_1_720).to_bits(),
            c_b6: (scale * (n1_n2_n3 * n4 * n5) * FRAC_1_30240).to_bits(),
            half_scale: (0.5 * scale).to_bits(),
        }
    }

    /// The Newton-Raphson steps of a reciprocal (the C++ kernel's RECIP, for no approximation mode).
    fn max_iter(&self) -> u32 {
        if self.is_fp32_dest_acc_en { 2 } else { 1 }
    }

    /// Whether the scale is in an LReg for the length of a call: when it is neither 1.0, which `times` multiplies
    /// by without an instruction, nor exact as BF16, which is an immediate there.
    fn scale_in_lreg(&self) -> bool {
        self.scale != ONE && self.scale & 0xffff != 0
    }

    /// `val *= x`, a step of `power`. Returns the LReg of the product.
    #[inline(always)]
    fn times(&self, val: Val, x: u32) -> u32 {
        match val {
            Val::LReg(val) => {
                push(SfpMul { a: val, b: x, c: LREG_ZERO, dest: val, mode: MAD_NONE });
                val
            }
            // 1.0 * x is x itself, where it is.
            Val::Scale(_) if self.scale == ONE => x,
            Val::Scale(term) if self.scale_in_lreg() => {
                push(SfpMul { a: digit(term, 7), b: x, c: LREG_ZERO, dest: digit(term, 1), mode: MAD_NONE });
                digit(term, 1)
            }
            // A scale exact as BF16 is the immediate of an SFPMULI, on a copy of x.
            Val::Scale(term) => {
                push(SfpMov { src: x, dest: digit(term, 1), mode: MOV_ALL_LANES });
                push(SfpMulI { imm: self.scale >> 16, dest: digit(term, 1), mode: MAD_NONE });
                digit(term, 1)
            }
        }
    }

    /// LReg `out` takes `val * x^pwr + sum`: the C++ kernel's `power` lambda, and the `sum +=` that follows each
    /// call of it, which the compiler joins to the lambda's last multiply as one SFPMAD. `pwr` is 1 or more, and 2
    /// or more where `val` is the scale. Returns `out`.
    ///
    /// The lambda multiplies `val` by `x` for every bit of `pwr` that is set, squaring `x` from one bit to the
    /// next. The highest bit is two multiplies by the power of `x` below its own instead: that power of `x` alone
    /// can underflow where the product does not. `x` is squared in LReg `squares`.
    #[inline(never)]
    fn power(&self, mut val: Val, mut x: u32, squares: u32, mut pwr: u32, sum: u32, out: u32) -> u32 {
        while pwr > 1 {
            if pwr & 1 != 0 {
                val = Val::LReg(self.times(val, x));
            }
            pwr >>= 1;
            if pwr == 1 {
                // The first of the highest bit's two multiplies; the second is the last, below.
                val = Val::LReg(self.times(val, x));
            } else {
                // x *= x
                push(SfpMul { a: x, b: x, c: LREG_ZERO, dest: squares, mode: MAD_NONE });
                x = squares;
            }
        }
        // The last `val *= x`, and the sum.
        if let Val::LReg(val) = val {
            push(SfpMad { a: val, b: x, c: sum, dest: out, mode: MAD_NONE });
        }
        out
    }

    /// Term `k` of the sum, `scale / (x + k)^(n+1)`, added to the terms before it in LReg `sum`. Returns the LReg
    /// of the new sum.
    ///
    /// `k` is a whole number, and `x` the LReg of `x`. `lregs` has the term's other LRegs, from the highest of its
    /// seven digits: `x + k`; its reciprocal `y`, and the reciprocal's `t` and `y1`; the squares of `y`; the scale
    /// times the first power of `y` it is multiplied by; the new sum. An eighth digit is the LReg of the scale,
    /// where the scale is in one.
    #[inline(never)]
    fn term(&self, k: f32, lregs: u32, x: u32, sum: u32) -> u32 {
        let (xi, y, t, y1) = (digit(lregs, 6), digit(lregs, 5), digit(lregs, 4), digit(lregs, 3));
        // xi = x + float(k). 0.0 and 1.0 are constant LRegs; another k is a BF16 immediate, added to a copy of x.
        match const_lreg(k.to_bits()) {
            Some(k) => push(SfpAdd { a: LREG_ONE, b: x, c: k, dest: xi, mode: MAD_NONE }),
            None => {
                push(SfpMov { src: x, dest: xi, mode: MOV_ALL_LANES });
                push(SfpAddI { imm: k.to_bits() >> 16, dest: xi, mode: MAD_NONE });
            }
        }
        // inv_xi = 1 / xi, in y's LReg. The second step's t replaces xi, and its -0.0 the first step's t.
        reciprocal_iter(self.max_iter(), xi, y, t, y1, xi, t, y);
        // sum += power(inv_xi, n + 1, scale)
        self.power(Val::Scale(lregs), y, digit(lregs, 2), self.n + 1, sum, digit(lregs, 0))
    }

    /// The tail of the sum, the terms from `k = NUM_TERMS` on, added to the terms before it in LReg `sum`. Returns
    /// the LReg of the finished sum. With `z = x + NUM_TERMS`, the tail is
    ///
    /// ```text
    /// (c_b0 + c_b2 / z^2 + c_b4 / z^4 + c_b6 / z^6 + half_scale / z) / z^n
    /// ```
    ///
    /// `lregs` has the tail's LRegs, from the highest of its seven digits: `x`, a vector's values as they are
    /// loaded, which becomes `z`; `inv_z2`; the polynomial; the coefficient added to it; the finished polynomial;
    /// half the scale; the tail, which becomes the finished sum. `reciprocal` has those of the reciprocal of `z`,
    /// the six after `x` of `reciprocal_iter`, the result being `inv_z`.
    #[inline(never)]
    fn tail(&self, lregs: u32, reciprocal: u32, sum: u32) -> u32 {
        // z = x + float(NUM_TERMS), in x's own LReg: this is the last use of x. Then inv_z = 1 / z.
        let (z, r) = (digit(lregs, 6), |index| digit(reciprocal, index));
        push(SfpAddI { imm: (NUM_TERMS as f32).to_bits() >> 16, dest: z, mode: MAD_NONE });
        reciprocal_iter(self.max_iter(), z, r(5), r(4), r(3), r(2), r(1), r(0));
        let (inv_z, inv_z2) = (r(0), digit(lregs, 5));
        push(SfpMul { a: inv_z, b: inv_z, c: LREG_ZERO, dest: inv_z2, mode: MAD_NONE });
        // E = c_b0 + inv_z2 * (c_b2 + inv_z2 * (c_b4 + inv_z2 * c_b6)) (PolynomialEvaluator::eval: Horner's method).
        // A coefficient is loaded right before the SFPMAD that reads it, unless a constant LReg holds it.
        let (poly, coefficient, e) = (digit(lregs, 4), digit(lregs, 3), digit(lregs, 2));
        let c_b6 = constant(poly, self.c_b6);
        mad_constant(inv_z2, c_b6, coefficient, self.c_b4, poly);
        mad_constant(inv_z2, poly, coefficient, self.c_b2, poly);
        mad_constant(inv_z2, poly, coefficient, self.c_b0, e);
        // tail = E + half_scale * inv_z
        let tail = digit(lregs, 0);
        if self.half_scale == NEG_ONE {
            // -1.0 * inv_z + E is E - inv_z: an add, with the product of 1.0 and inv_z negated.
            push(SfpAdd { a: LREG_ONE, b: inv_z, c: e, dest: tail, mode: MAD_NEGATE_A });
        } else {
            let half_scale = constant(digit(lregs, 1), self.half_scale);
            push(SfpMad { a: inv_z, b: half_scale, c: e, dest: tail, mode: MAD_NONE });
        }
        // tail *= inv_z^n, then sum += tail, joined to the last multiply. For n = 1 that is the one multiply; for
        // a higher order, a multiply by inv_z if n is odd, and the power n / 2 of inv_z2.
        let (base, pwr) = if self.n == 1 {
            (inv_z, 1)
        } else {
            if self.n & 1 != 0 {
                push(SfpMul { a: tail, b: inv_z, c: LREG_ZERO, dest: tail, mode: MAD_NONE });
            }
            (inv_z2, self.n >> 1)
        };
        self.power(Val::LReg(tail), base, base, pwr, sum, tail)
    }

    /// The call's vectors (the loop of calculate_polygamma), with the LRegs of the order: a row of `calculate`'s
    /// table. `t0` to `t5` are the terms' (`term`), `tail` and `tail_reciprocal` the tail's (`tail`).
    #[inline(never)]
    fn vectors(&self, t0: u32, t1: u32, t2: u32, t3: u32, t4: u32, t5: u32, tail: u32, tail_reciprocal: u32) {
        // The compiler loads the scale once, for all the vectors: into the LReg the terms read it from.
        if self.scale_in_lreg() {
            load_constant(digit(t0, 7), self.scale);
        }
        let x = digit(tail, 6);
        for _ in 0..self.iterations {
            push(dst_load(x, 0));
            // The terms k = 0 to NUM_TERMS - 1. The sum is 0.0 before them: the first adds the constant LReg.
            let sum = self.term(0.0, t0, x, LREG_ZERO);
            let sum = self.term(1.0, t1, x, sum);
            let sum = self.term(2.0, t2, x, sum);
            let sum = self.term(3.0, t3, x, sum);
            let sum = self.term(4.0, t4, x, sum);
            let sum = self.term(5.0, t5, x, sum);
            let sum = self.tail(tail, tail_reciprocal, sum);
            if !self.is_fp32_dest_acc_en {
                // sfpi's convert<vFloat16b> with RoundMode::Nearest. A float conversion does not read `b`; the
                // compiler names the constant zero there.
                push(SfpStochRnd {
                    rounding: Rounding::Nearest,
                    imm: 0,
                    b: LREG_ZERO,
                    src: sum,
                    dest: sum,
                    mode: STOCH_FP32_TO_BF16,
                });
            }
            push(dst_store(sum, 0));
            tti!(NEXT_VECTOR);
        }
    }
}

/// `iterations` vectors to their polygamma function of order `n_packed`, a whole number as FP32 bits, with
/// `scale_packed`, `(-1)^(n+1) n!` as FP32 bits, as its scale (calculate_polygamma). A 16-bit Dst takes reciprocals
/// of one Newton-Raphson step in place of two, and the result rounded to BF16.
///
/// The order must be one whose LRegs are known (the module's comment): 1 to 11 with a 32-bit Dst, 1 with a 16-bit
/// one, each with the scale named above, and not in approximation mode, where the C++ kernel's reciprocal is the
/// SFPARECIP alone. The LRegs are those of the C++ kernel compiled for 32 vectors; with another `iterations` the
/// calculation is the same, in LRegs that the compiler may have chosen otherwise for that count.
#[inline(never)]
pub fn calculate(
    iterations: u32,
    approximation_mode: bool,
    is_fp32_dest_acc_en: bool,
    n_packed: u32,
    scale_packed: u32,
) {
    llk_assert!(!approximation_mode);
    let p = Polygamma::new(iterations, is_fp32_dest_acc_en, to_int(n_packed), scale_packed);
    llk_assert!(p.n <= MAX_ORDER && p.scale == scale_of(p.n));

    // The LRegs, a hex digit each: a row an order, as `vectors` takes it. A row is a call, so that its words are
    // immediates in the code and not a table in the data. `f` stands where the order has no such value.
    match p.n {
        // A 16-bit Dst.
        1 if !p.is_fp32_dest_acc_en => {
            p.vectors(0x2123112, 0x3134112, 0x3134112, 0x3134112, 0x3134111, 0x3234222, 0x0304300, 0x103ff1)
        }
        _ if !p.is_fp32_dest_acc_en => llk_assert!(false),
        // A 32-bit Dst.
        1 => p.vectors(0x2143111, 0x3254222, 0x3154112, 0x3154112, 0x3154111, 0x3254222, 0x0304300, 0x143041),
        2 => p.vectors(0x2143133, 0x2154122, 0x3154133, 0x2154122, 0x3154133, 0x2154122, 0x03040f1, 0x143041),
        3 => p.vectors(0x2143144, 0x2153155, 0x2143144, 0x2153155, 0x2143144, 0x2153211, 0x0304040, 0x243042),
        4 => p.vectors(0x2143133, 0x2154122, 0x3154133, 0x2154122, 0x3154133, 0x2154122, 0x0314140, 0x413150),
        5 => p.vectors(0x2143122, 0x3154133, 0x2154122, 0x3154133, 0x2154122, 0x3154131, 0x0430300, 0x243042),
        6 => p.vectors(0x2043033, 0x2054022, 0x3054033, 0x2054022, 0x3054033, 0x2054022, 0x1314140, 0x043140),
        7 => p.vectors(0x23154144, 0x23165155, 0x23164144, 0x23165155, 0x23164144, 0x23165131, 0x0350500, 0x453054),
        8 => p.vectors(0x23154144, 0x23165133, 0x24165144, 0x23165133, 0x24165144, 0x23165133, 0x0415150, 0x514160),
        9 => p.vectors(0x23154133, 0x24165144, 0x23165133, 0x24165144, 0x23165133, 0x24165141, 0x0350500, 0x453054),
        10 => p.vectors(0x13054044, 0x13065033, 0x14065044, 0x13065033, 0x14065044, 0x13065033, 0x2245450, 0x054250),
        11 => p.vectors(0x13254244, 0x13265233, 0x14265244, 0x13265233, 0x14265244, 0x12365322, 0x0350500, 0x453054),
        _ => llk_assert!(false),
    }
}
