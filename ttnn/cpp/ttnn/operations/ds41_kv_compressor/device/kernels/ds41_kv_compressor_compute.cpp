// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// ds41_kv_compressor compute: one unit (8 tokens x all columns) lives in DEST (full sync, 8 fp32 tiles).
//
// Helper deviation (why the passes below are raw SFPI, not ttnn/cpp/ttnn/kernel_lib helpers):
//   * kernel_lib/reduce_helpers_compute.hpp reduces on the FPU, which reads fp32 operands at TF32
//     precision; the prompt's Rules require the RMS sum of squares in fp32 on the SFPU.
//   * kernel_lib/eltwise (unary / binary chains) and sfpu_activation_helpers.hpp apply one lanewise op per
//     tile; none can pair rows across SFPU lane groups (SFPTRANSP), round fp32 -> bf16 to nearest-even in
//     software (the packer rounds ties away: forbidden by the prompt), or build bfloat4_b codes with the
//     host's 2^-126 small-group threshold and the nibble / exponent words the records need.
//   copy_tile / pack_tile (compute API) do every DEST move; everything between is SFPI on DEST.
//
// DEST lane model (SFPLOAD.md): one load = 4 rows x 8 even-or-odd columns of a face; sfpi index
// 32 * tile + 8 * face + 2 * rowgroup + parity. Layouts: op_design.md "DEST lane layouts".
//
// Ratio 2 slots: inputs [K0, K1, G0, G1, K2, K3, G2, G3] -> X0 = slot 0, X1 = slot 4 (latent),
//   W0 / W1 = slots 1 / 5, factors = slot 3, cos / sin = slots 6 / 7, record words = slot 5 (after NORM).
// Ratio 1 slots: X0..X3 = slots 0..3, W_i = slot 4 (one at a time), cos / sin = 5 / 6, factors = 7,
//   record words: X0, X1 -> slot 4, X2, X3 -> slot 7.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ds41_kv_compressor_args.hpp"
// encode_norm_trim2 switches (all on in the candidate)
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_conversions.h"

namespace ds41 {
using namespace sfpi;

constexpr int TILE = 32;  // sfpi dst_reg index stride of one 32x32 fp32 tile
constexpr int FACE = 8;
constexpr int RG = 2;

inline void pass_begin(uint32_t tile) { _llk_math_eltwise_sfpu_start_(tile); }
// Dst RWC steps (SFPI's dst_reg += n only encodes +-7 rows): 8 rows = one row-group pair, 16 = one face.
inline void step_rows8() { math::inc_dst_addr<8>(); }
inline void step_face() {
    math::inc_dst_addr<8>();
    math::inc_dst_addr<8>();
}
inline void pass_end() {
    _llk_math_eltwise_sfpu_done_();
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

sfpi_inline vFloat rne(vFloat v) { return float32_to_bf16_rne(v); }

// ---------------------------------------------------------------- ratio 2: pair_rows
// Base = K slot 4h. 8 face iterations cover K(4h) and K(4h + 1); G slot = K + 2 tiles.
// SFPTRANSP of (K RG0..3, G RG0..3): row 4k + g -> 4g + k, so token pairs (2j, 2j + 1) share a lane.
template <int P>
sfpi_inline void pair_face() {
    vFloat k0 = dst_reg[0 * RG + P], k1 = dst_reg[1 * RG + P], k2 = dst_reg[2 * RG + P], k3 = dst_reg[3 * RG + P];
    vFloat g0 = dst_reg[2 * TILE + 0 * RG + P], g1 = dst_reg[2 * TILE + 1 * RG + P];
    vFloat g2 = dst_reg[2 * TILE + 2 * RG + P], g3 = dst_reg[2 * TILE + 3 * RG + P];
    subvec_transp(k0, k1, k2, k3, g0, g1, g2, g3);
    dst_reg[0 * RG + P] = k0;
    dst_reg[1 * RG + P] = k1;
    dst_reg[2 * RG + P] = k2;
    dst_reg[3 * RG + P] = k3;
    dst_reg[2 * TILE + 0 * RG + P] = g0;
    dst_reg[2 * TILE + 1 * RG + P] = g1;
    dst_reg[2 * TILE + 2 * RG + P] = g2;
    dst_reg[2 * TILE + 3 * RG + P] = g3;
}

inline void pair_rows(uint32_t k_slot, int n_faces = 8) {
    pass_begin(k_slot);
#pragma GCC unroll 0
    for (int f = 0; f < n_faces; ++f) {
        pair_face<0>();
        pair_face<1>();
        step_face();
    }
    pass_end();
}

// ---------------------------------------------------------------- ratio 2: pool_round
// After pair_rows, per face: RG 2q = even tokens, RG 2q + 1 = odd tokens (same lanes).
// Bit-for-bit torch's CPU softmax over the pair (validated on the host against fma_model_bh, the bit-exact
// SFPMAD model in tt-isa-documentation/Miscellaneous/FMA/fma.c: 2M samples, 100% equal pooled fp32):
//   e = expf(g_small - g_big) with Sleef's expf_u10 (the polynomial torch's Vectorized<float>::exp() uses),
//   s = 1 + e, w_small = e / s and w_big = 1 / s correctly rounded (reciprocal + exact Dekker residual),
//   pooled = round(kv_big * w_big) + round(kv_small * w_small) (two products rounded, then the sum).
// x = bf16_rne(pooled) is stored in place at RG q (rows 0-7 of the face).
// pool_sfpu_trim candidate: same arithmetic as the current op (every SFPMAD operand and order unchanged,
// host-validated with fma_model_bh against torch, 4M samples, 0 mismatches), fewer instructions:
//   * the 12-bit split mask and two Sleef constants live in vConstPrgm0..2 (no SFPLOADI pairs per vector);
//   * -|d| is one SFPSETSGN; the Sleef `d >= -104` guard is dropped (SFPSTOCHRND saturates |q| to 32767, so
//     e = exexp(u) + q <= 0 already flushes y to 0 for every d < -104, including -inf / NaN);
//   * the reciprocal is the normalized form (s = 1 + e is in [1, 2]: t < 0 always, the NaN v_if never fires)
//     with the `- 0.0f` addends dropped (products are never zero, so the result bits are identical).
// Raw SFPI, not a kernel_lib helper: no helper computes a correctly rounded division (see file head).
sfpi_inline vFloat mask12(vFloat a) { return as<vFloat>(as<vInt>(a) & vConstIntPrgm0); }

// Sleef xexpf (u10) for d <= 0; results below 2^-126 flush to 0 like every SFPU fp32 value.
sfpi_inline vFloat sleef_expf(vFloat d) {
    vFloat j = d * vConstFloatPrgm1;  // log2(e)
    vSMag16 sm = convert<vSMag16>(j, RoundMode::Nearest);
    vFloat q = convert<vFloat>(sm, RoundMode::Nearest);
    vFloat s = q * vConstFloatPrgm2 + d;  // -0.693145751953125f
    s = q * -1.428606765330187045e-06f + s;
    vFloat u = 0.000198527617612853646278381f;
    u = u * s + 0.00139304355252534151077271f;
    u = u * s + 0.00833336077630519866943359f;
    u = u * s + 0.0416664853692054748535156f;
    u = u * s + 0.166666671633720397949219f;
    u = u * s + 0.5f;
    vFloat ss = s * s;
    u = (ss * u + s) + 1.0f;
    vInt i = sfpi::abs(as<vInt>(sm));
    i = as<vInt>(sfpi::copysgn(as<vFloat>(i), q));
    vInt e = exexp(u, ExponentMode::Biased) + i;
    vFloat y = 0.0f;
    v_if(e > 0) { y = setexp(u, e); }
    v_endif;
    return y;
}

// 1 / s for s in [1, 2]: approx + two Newton steps, the op's sfpu_reciprocal_iter<2> arithmetic.
sfpi_inline vFloat recip12(vFloat x) {
    vFloat y = approx_recip(x);
    vFloat t = x * y - 2.0f;
    y = y * -t;
    t = x * y - 2.0f;
    return y * -t;
}

// Correctly rounded a / s from r ~ 1/s: q0 = a r, exact residual a - q0 s from 12-bit halves
// (every partial product is exact), one correction step.
sfpi_inline vFloat cr_div(vFloat a, vFloat r, vFloat sh, vFloat sl) {
    vFloat q0 = a * r;
    vFloat qh = mask12(q0);
    vFloat ql = q0 - qh;
    vFloat rho = a - qh * sh;
    rho = rho - qh * sl;
    rho = rho - ql * sh;
    rho = rho - ql * sl;
    return rho * r + q0;
}

// pool_latency candidate: the two parities P = 0, 1 of one Q run as one interleaved instruction stream
// through the Sleef exp (the long dependent SFPMAD chain): each Horner constant is loaded once for both
// lane-vectors and every dependent SFPMAD has the other vector's instruction between it and its producer
// (SFPMAD's 2-cycle latency no longer stalls). Register budget: s, u, i per vector + one constant = 7 LRegs.
// Then the reciprocal / Dekker / products of each vector run as before. Every SFPMAD keeps its operands
// and order (pure scheduling; i = copysgn(|sm|, q) is computed before the Horner chain instead of after).
template <int Q>
sfpi_inline void pool_pair_exp() {
    constexpr int K0 = (2 * Q) * RG;
    constexpr int K1 = (2 * Q + 1) * RG;
    constexpr int G0 = 2 * TILE + K0;
    constexpr int G1 = 2 * TILE + K1;
    vFloat da = vFloat(dst_reg[G0]) - vFloat(dst_reg[G1]);
    vFloat db = vFloat(dst_reg[G0 + 1]) - vFloat(dst_reg[G1 + 1]);
    dst_reg[G0] = da;
    dst_reg[G0 + 1] = db;
    da = setsgn(da, 1);
    db = setsgn(db, 1);
    vFloat ja = da * vConstFloatPrgm1;
    vFloat jb = db * vConstFloatPrgm1;
    vSMag16 sma = convert<vSMag16>(ja, RoundMode::Nearest);
    vSMag16 smb = convert<vSMag16>(jb, RoundMode::Nearest);
    vFloat qa = convert<vFloat>(sma, RoundMode::Nearest);
    vFloat qb = convert<vFloat>(smb, RoundMode::Nearest);
    vFloat sa = qa * vConstFloatPrgm2 + da;
    vFloat sb = qb * vConstFloatPrgm2 + db;
    vInt ia = sfpi::abs(as<vInt>(sma));
    vInt ib = sfpi::abs(as<vInt>(smb));
    ia = as<vInt>(sfpi::copysgn(as<vFloat>(ia), qa));
    ib = as<vInt>(sfpi::copysgn(as<vFloat>(ib), qb));
    {
        vFloat c = -1.428606765330187045e-06f;
        sa = qa * c + sa;
        sb = qb * c + sb;
    }
    vFloat ua, ub;
    {
        vFloat k = 0.000198527617612853646278381f;
        vFloat c = 0.00139304355252534151077271f;
        ua = k * sa + c;
        ub = k * sb + c;
    }
    {
        vFloat c = 0.00833336077630519866943359f;
        ua = ua * sa + c;
        ub = ub * sb + c;
    }
    {
        vFloat c = 0.0416664853692054748535156f;
        ua = ua * sa + c;
        ub = ub * sb + c;
    }
    {
        vFloat c = 0.166666671633720397949219f;
        ua = ua * sa + c;
        ub = ub * sb + c;
    }
    {
        vFloat c = 0.5f;
        ua = ua * sa + c;
        ub = ub * sb + c;
    }
    {
        vFloat ssa = sa * sa;
        vFloat ssb = sb * sb;
        ua = ssa * ua + sa;
        ub = ssb * ub + sb;
    }
    ua = ua + 1.0f;
    ub = ub + 1.0f;
    vInt ea = exexp(ua, ExponentMode::Biased) + ia;
    vInt eb = exexp(ub, ExponentMode::Biased) + ib;
    vFloat ya = 0.0f;
    vFloat yb = 0.0f;
    v_if(ea > 0) { ya = setexp(ua, ea); }
    v_endif;
    v_if(eb > 0) { yb = setexp(ub, eb); }
    v_endif;
    dst_reg[G1] = ya;
    dst_reg[G1 + 1] = yb;
}

// Variant 2 tail: same operations as pool_vec_tail (every SFPMAD keeps its operands; e, ws stay in LRegs
// instead of a DEST round trip), scheduled so no SFPMAD result is consumed by the next instruction:
//   * the two correctly rounded divisions w_small = e / s and w_big = 1 / s share r, sh, sl and run as two
//     interleaved residual chains (ql = q0 - qh is computed after the qh steps, reusing qh's LReg); peak
//     8 LRegs: r, sh, sl, q0, qh|ql, rho, qhb|qlb, rhob;
//   * the reciprocal's Newton steps are interleaved with the 12-bit split of s.
template <int Q, int P>
sfpi_inline void pool_vec_tail2() {
    constexpr int K0 = (2 * Q) * RG + P;
    constexpr int K1 = (2 * Q + 1) * RG + P;
    constexpr int G0 = 2 * TILE + K0;
    constexpr int G1 = 2 * TILE + K1;
    vFloat e = dst_reg[G1];
    vFloat s = e + 1.0f;
    vFloat r, sh, sl;
    {
        vFloat y = approx_recip(s);
        sh = mask12(s);
        vFloat t = s * y - 2.0f;
        sl = s - sh;
        y = y * -t;
        t = s * y - 2.0f;
        r = y * -t;
    }
    vFloat ws, wb;
    {
        vFloat q0 = e * r;
        vFloat xb = mask12(r);  // qh of 1 / s (its q0 is r itself: 1 * r)
        vFloat x = mask12(q0);  // qh of e / s
        vFloat rhob = 1.0f - xb * sh;
        vFloat rho = e - x * sh;
        rhob = rhob - xb * sl;
        rho = rho - x * sl;
        xb = r - xb;  // ql of 1 / s
        x = q0 - x;   // ql of e / s
        rhob = rhob - xb * sh;
        rho = rho - x * sh;
        rhob = rhob - xb * sl;
        rho = rho - x * sl;
        wb = rhob * r + r;
        ws = rho * r + q0;
    }
    {
        vFloat kb = dst_reg[K0];
        vFloat ks = dst_reg[K1];
        vFloat d = dst_reg[G0];
        v_if(d < 0.0f) {
            vFloat t = kb;
            kb = ks;
            ks = t;
        }
        v_endif;
        vFloat pb = kb * wb;
        vFloat ps = ks * ws;
        dst_reg[G0] = pb;  // stored, so the sum below cannot fuse either product
        dst_reg[G1] = ps;
    }
    vFloat pooled = vFloat(dst_reg[G0]) + vFloat(dst_reg[G1]);
    dst_reg[Q * RG + P] = rne(pooled);
}

inline void pool_round(uint32_t k_slot) {
    vConstIntPrgm0 = static_cast<int>(0xFFFFF000u);  // mask12
    vConstFloatPrgm1 = 1.442695040888963407359924681001892137426645954152985934135449406931f;
    vConstFloatPrgm2 = -0.693145751953125f;
    pass_begin(k_slot);
#pragma GCC unroll 0
    for (int f = 0; f < 8; ++f) {
        pool_pair_exp<0>();
        pool_vec_tail2<0, 0>();
        pool_vec_tail2<0, 1>();
        pool_pair_exp<1>();
        pool_vec_tail2<1, 0>();
        pool_vec_tail2<1, 1>();
        step_face();
    }
    pass_end();
}

// ---------------------------------------------------------------- ratio 2: compact
// x of K slot (4h + kt) face F RG q -> X_h (slot 4h) face 2 kt + F / 2, RG 2 (F % 2) + q.
// Target faces in order; each target face's sources are loaded before its stores (no overwrite hazard).
template <int FT, int P>
sfpi_inline void compact_face() {
    constexpr int kt = FT / 2;
    constexpr int f0 = 2 * (FT % 2);
    vFloat a = dst_reg[kt * TILE + f0 * FACE + 0 * RG + P];
    vFloat b = dst_reg[kt * TILE + f0 * FACE + 1 * RG + P];
    vFloat c = dst_reg[kt * TILE + (f0 + 1) * FACE + 0 * RG + P];
    vFloat d = dst_reg[kt * TILE + (f0 + 1) * FACE + 1 * RG + P];
    dst_reg[FT * FACE + 0 * RG + P] = a;
    dst_reg[FT * FACE + 1 * RG + P] = b;
    dst_reg[FT * FACE + 2 * RG + P] = c;
    dst_reg[FT * FACE + 3 * RG + P] = d;
}

inline void compact(uint32_t x_slot) {
    pass_begin(x_slot);
    compact_face<0, 0>();
    compact_face<0, 1>();
    compact_face<1, 0>();
    compact_face<1, 1>();
    compact_face<2, 0>();
    compact_face<2, 1>();
    compact_face<3, 0>();
    compact_face<3, 1>();
    pass_end();
}

// ---------------------------------------------------------------- ratio 1: round
inline void round_x(uint32_t n_tiles, uint32_t first_tile = 0) {
    pass_begin(first_tile);
#pragma GCC unroll 0
    for (uint32_t i = 0; i < n_tiles * 32; ++i) {
        dst_reg[0] = rne(dst_reg[0]);
        dst_reg++;
    }
    pass_end();
}

// ---------------------------------------------------------------- row factors
// Butterfly over the 8 lanes of each lane group (SFPSHFT2 rotate within groups of 8): every lane ends
// with the group's sum; the order is fixed, so the result is deterministic.
sfpi_inline vFloat group_sum(vFloat s) {
    s = s + vFloat(subvec_shflror1(s));
    vFloat t = vFloat(subvec_shflror1(s));
    t = vFloat(subvec_shflror1(t));
    s = s + t;
    t = vFloat(subvec_shflror1(s));
    t = vFloat(subvec_shflror1(t));
    t = vFloat(subvec_shflror1(t));
    t = vFloat(subvec_shflror1(t));
    return s + t;
}

sfpi_inline vFloat factor(vFloat sum, vFloat eps) {
    vFloat v = sum * (1.0f / 512.0f) + eps;
    return ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
}

inline void set_rsqrt_consts() {
    vConstIntPrgm0 = 0x5f1110a0;
    vConstFloatPrgm1 = 2.2825186f;
    vConstFloatPrgm2 = 2.2533049f;
}

// Ratio 2: X0 = slot 0, X1 = slot 4. Even RGs hold rows [j0, j2, j0, j2], odd RGs [j1, j3, j1, j3].
// FA = [f0, f2, f0, f2], FB = [f1, f3, f1, f3] -> scratch slot 3 (RG0 / RG1, parity 0).
inline void row_factors_r2(uint32_t eps_bits) {
    set_rsqrt_consts();
    pass_begin(0);
    vFloat a0 = 0.0f, a1 = 0.0f;
#pragma GCC unroll 0
    for (int f = 0; f < 4; ++f) {
        vFloat x;
        x = dst_reg[0 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[0 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[2 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[2 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[4 * TILE + 0 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[4 * TILE + 0 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[4 * TILE + 2 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[4 * TILE + 2 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[1 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[1 * RG + 1];
        a1 = x * x + a1;
        x = dst_reg[3 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[3 * RG + 1];
        a1 = x * x + a1;
        x = dst_reg[4 * TILE + 1 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[4 * TILE + 1 * RG + 1];
        a1 = x * x + a1;
        x = dst_reg[4 * TILE + 3 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[4 * TILE + 3 * RG + 1];
        a1 = x * x + a1;
        step_face();
    }
    pass_end();

    pass_begin(0);
    // a0 groups [j0, j2, j0, j2], a1 [j1, j3, j1, j3] -> S01 = [j0, j1, 0, 0], S23 = [j2, j3, 0, 0]
    vFloat z2 = 0.0f, z3 = 0.0f, z4 = 0.0f, z5 = 0.0f, z6 = 0.0f, z7 = 0.0f;
    subvec_transp(a0, a1, z2, z3, z4, z5, z6, z7);
    vFloat s01 = a0 + z2;
    vFloat s23 = a1 + z3;
    vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
    vFloat f01 = factor(group_sum(s01), eps);
    vFloat f23 = factor(group_sum(s23), eps);
    vFloat c01 = f01, c23 = f23;
    vFloat y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    subvec_transp(f01, f23, c01, c23, y4, y5, y6, y7);
    dst_reg[3 * TILE + 0 * RG + 0] = f01;  // FA = [f0, f2, f0, f2]
    dst_reg[3 * TILE + 1 * RG + 0] = f23;  // FB = [f1, f3, f1, f3]
    pass_end();
}

// Ratio 1: X0..X3 = slots 0..3. RG0 / RG2 hold tokens t0..t3, RG1 / RG3 t4..t7. The sum of squares runs per
// part (tiles [first, first + n)) in the same face order and fp32 accumulation; partial sums wait in slot 7
// RG2 / RG3 (parity 0, exact fp32 store / load); the last part writes the factors to slot 7 RG0 / RG1.
template <bool FIRST, bool LAST>
inline void sumsq_r1_part(uint32_t first_tile, uint32_t n_tiles, uint32_t eps_bits) {
    set_rsqrt_consts();
    pass_begin(0);
    vFloat a0 = 0.0f, a1 = 0.0f;
    if constexpr (!FIRST) {
        a0 = dst_reg[7 * TILE + 2 * RG + 0];
        a1 = dst_reg[7 * TILE + 3 * RG + 0];
    }
#pragma GCC unroll 0
    for (uint32_t i = 0; i < first_tile * 4; ++i) {
        step_face();
    }
#pragma GCC unroll 0
    for (uint32_t f = 0; f < n_tiles * 4; ++f) {
        vFloat x;
        x = dst_reg[0 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[0 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[2 * RG + 0];
        a0 = x * x + a0;
        x = dst_reg[2 * RG + 1];
        a0 = x * x + a0;
        x = dst_reg[1 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[1 * RG + 1];
        a1 = x * x + a1;
        x = dst_reg[3 * RG + 0];
        a1 = x * x + a1;
        x = dst_reg[3 * RG + 1];
        a1 = x * x + a1;
        step_face();
    }
    pass_end();
    pass_begin(0);
    if constexpr (LAST) {
        vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
        dst_reg[7 * TILE + 0 * RG + 0] = factor(group_sum(a0), eps);
        dst_reg[7 * TILE + 1 * RG + 0] = factor(group_sum(a1), eps);
    } else {
        dst_reg[7 * TILE + 2 * RG + 0] = a0;
        dst_reg[7 * TILE + 3 * RG + 0] = a1;
    }
    pass_end();
}

// encode_norm_trim2: round_x fused into the sum-of-squares pass (one load per value) with the RNE constants in
// vConstIntPrgm0..2. Same values: x = bf16_rne(p) stored in place, then a = x * x + a in the baseline's chain
// order (a0: RG0 p0, RG0 p1, RG2 p0, RG2 p1 per face; a1: RG1 / RG3). The rsqrt constants are set after the
// loop, before the factors.
template <bool FIRST, bool LAST>
inline void round_sumsq_r1_part(uint32_t first_tile, uint32_t n_tiles, uint32_t eps_bits);

// ---------------------------------------------------------------- normalize
// latent = bf16_rne(w * (x * f)), in place. Base starts at tile 0 to read the factors (FSLOT), then moves
// to the X slot. W is at X + WOFF tiles.
template <uint32_t FSLOT, uint32_t XSLOT, int WOFF>
inline void normalize() {
    pass_begin(0);
    vFloat fa = dst_reg[FSLOT * TILE + 0 * RG + 0];
    vFloat fb = dst_reg[FSLOT * TILE + 1 * RG + 0];
#pragma GCC unroll 0
    for (uint32_t i = 0; i < XSLOT * 4; ++i) {
        step_face();
    }
#pragma GCC unroll 0
    for (int h = 0; h < 8; ++h) {  // 8 half faces: RG pair (even, odd) per iteration
        vFloat x;
        x = dst_reg[0 * RG + 0];
        dst_reg[0 * RG + 0] = rne(vFloat(dst_reg[WOFF * TILE + 0 * RG + 0]) * (x * fa));
        x = dst_reg[0 * RG + 1];
        dst_reg[0 * RG + 1] = rne(vFloat(dst_reg[WOFF * TILE + 0 * RG + 1]) * (x * fa));
        x = dst_reg[1 * RG + 0];
        dst_reg[1 * RG + 0] = rne(vFloat(dst_reg[WOFF * TILE + 1 * RG + 0]) * (x * fb));
        x = dst_reg[1 * RG + 1];
        dst_reg[1 * RG + 1] = rne(vFloat(dst_reg[WOFF * TILE + 1 * RG + 1]) * (x * fb));
        step_rows8();
    }
    pass_end();
}

// norm_encode_fusion candidate: compact W. W is constant down a column, so each W tile of the baseline holds
// every w vector twice (RG0 == RG1, RG2 == RG3 per face). The compact layout keeps one copy: RG 2b + s of face
// f holds the vector X tile s of a pair needs for block b of face f (writer builds it). Ratio 1: two compact
// tiles (X0 / X1, X2 / X3) instead of four, ratio 2: one (X0 / X1) instead of two. Each w vector is loaded
// once and used for both token row groups (fa, fb); every SFPMAD operand and order is the baseline's.
// float32_to_bf16_rne with its three constants (1, 0x7fff, 0xffff0000) in vConstIntPrgm0..2 instead of one
// SFPLOADI each per vector: the same integer ops (bits + 0x7fff + lsb, then the mask), bit-identical.
inline void set_rne_consts() {
    vConstIntPrgm0 = 1;
    vConstIntPrgm1 = 0x7fff;
    vConstIntPrgm2 = static_cast<int>(0xFFFF0000u);
}
sfpi_inline vFloat rne_n(vFloat v) {
    vInt b = as<vInt>(v);
    vInt lsb = as<vInt>(as<vUInt>(b) >> 16) & vConstIntPrgm0;
    b = b + vConstIntPrgm1;
    b = b + lsb;
    return as<vFloat>(b & vConstIntPrgm2);
}

template <bool FIRST, bool LAST>
inline void round_sumsq_r1_part(uint32_t first_tile, uint32_t n_tiles, uint32_t eps_bits) {
    set_rne_consts();
    pass_begin(0);
    vFloat a0 = 0.0f, a1 = 0.0f;
    if constexpr (!FIRST) {
        a0 = dst_reg[7 * TILE + 2 * RG + 0];
        a1 = dst_reg[7 * TILE + 3 * RG + 0];
    }
#pragma GCC unroll 0
    for (uint32_t i = 0; i < first_tile * 4; ++i) {
        step_face();
    }
#pragma GCC unroll 0
    for (uint32_t f = 0; f < n_tiles * 4; ++f) {
        vFloat x;
        x = rne_n(dst_reg[0 * RG + 0]);
        dst_reg[0 * RG + 0] = x;
        a0 = x * x + a0;
        x = rne_n(dst_reg[1 * RG + 0]);
        dst_reg[1 * RG + 0] = x;
        a1 = x * x + a1;
        x = rne_n(dst_reg[0 * RG + 1]);
        dst_reg[0 * RG + 1] = x;
        a0 = x * x + a0;
        x = rne_n(dst_reg[1 * RG + 1]);
        dst_reg[1 * RG + 1] = x;
        a1 = x * x + a1;
        x = rne_n(dst_reg[2 * RG + 0]);
        dst_reg[2 * RG + 0] = x;
        a0 = x * x + a0;
        x = rne_n(dst_reg[3 * RG + 0]);
        dst_reg[3 * RG + 0] = x;
        a1 = x * x + a1;
        x = rne_n(dst_reg[2 * RG + 1]);
        dst_reg[2 * RG + 1] = x;
        a0 = x * x + a0;
        x = rne_n(dst_reg[3 * RG + 1]);
        dst_reg[3 * RG + 1] = x;
        a1 = x * x + a1;
        step_face();
    }
    pass_end();
    set_rsqrt_consts();
    pass_begin(0);
    if constexpr (LAST) {
        vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
        dst_reg[7 * TILE + 0 * RG + 0] = factor(group_sum(a0), eps);
        dst_reg[7 * TILE + 1 * RG + 0] = factor(group_sum(a1), eps);
    } else {
        dst_reg[7 * TILE + 2 * RG + 0] = a0;
        dst_reg[7 * TILE + 3 * RG + 0] = a1;
    }
    pass_end();
}

template <int WOFF, int S>
sfpi_inline void normalize_tile_c(vFloat fa, vFloat fb) {
#pragma GCC unroll 0
    for (int h = 0; h < 8; ++h) {
        vFloat w0 = dst_reg[WOFF * TILE + S * RG + 0];
        vFloat w1 = dst_reg[WOFF * TILE + S * RG + 1];
        // encode_norm_trim2: two vectors in flight, so neither SFPMUL result is read on the next cycle
        // (the baseline stalls twice per vector). Same operands, same order: w * (x * f), then the RNE.
        vFloat x0 = dst_reg[0 * RG + 0];
        vFloat x1 = dst_reg[0 * RG + 1];
        vFloat p0 = x0 * fa;
        vFloat p1 = x1 * fa;
        vFloat y0 = w0 * p0;
        vFloat y1 = w1 * p1;
        dst_reg[0 * RG + 0] = rne_n(y0);
        dst_reg[0 * RG + 1] = rne_n(y1);
        x0 = dst_reg[1 * RG + 0];
        x1 = dst_reg[1 * RG + 1];
        p0 = x0 * fb;
        p1 = x1 * fb;
        y0 = w0 * p0;
        y1 = w1 * p1;
        dst_reg[1 * RG + 0] = rne_n(y0);
        dst_reg[1 * RG + 1] = rne_n(y1);
        step_rows8();
    }
}

// Ratio 1: X0..X3 = slots 0..3, compact W = slots 4 (X0 / X1), 5 (X2 / X3), factors slot 7. One pass.
inline void normalize_r1_c() {
    set_rne_consts();
    pass_begin(0);
    vFloat fa = dst_reg[7 * TILE + 0 * RG + 0];
    vFloat fb = dst_reg[7 * TILE + 1 * RG + 0];
    normalize_tile_c<4, 0>(fa, fb);  // X0 (base slot 0), W slot 4
    normalize_tile_c<3, 1>(fa, fb);  // X1, W slot 4
    normalize_tile_c<3, 0>(fa, fb);  // X2, W slot 5
    normalize_tile_c<2, 1>(fa, fb);  // X3, W slot 5
    pass_end();
}

// Ratio 2: X0 = slot 0, X1 = slot 4, compact W = slot 5 (records overwrite it in encode), factors slot 3.
inline void normalize_r2_c() {
    set_rne_consts();
    pass_begin(0);
    vFloat fa = dst_reg[3 * TILE + 0 * RG + 0];
    vFloat fb = dst_reg[3 * TILE + 1 * RG + 0];
    normalize_tile_c<5, 0>(fa, fb);  // X0, W slot 5
#pragma GCC unroll 0
    for (int i = 0; i < 12; ++i) {  // slot 1 -> slot 4
        step_face();
    }
    normalize_tile_c<1, 1>(fa, fb);  // X1, W slot 5
    pass_end();
}

// ---------------------------------------------------------------- ratio 2: unpair_rows
// SFPTRANSP of each face (parity 0 in L0-3, parity 1 in L4-7) of X0 (slot 0) and X1 (slot 4):
// (row j, j + 1) of a segment become adjacent face rows (64-B latent writes).
inline void unpair_rows() {
    pass_begin(0);
#pragma GCC unroll 0
    for (int f = 0; f < 4; ++f) {
        {
            vFloat a0 = dst_reg[0 * RG + 0], a1 = dst_reg[1 * RG + 0], a2 = dst_reg[2 * RG + 0],
                   a3 = dst_reg[3 * RG + 0];
            vFloat b0 = dst_reg[0 * RG + 1], b1 = dst_reg[1 * RG + 1], b2 = dst_reg[2 * RG + 1],
                   b3 = dst_reg[3 * RG + 1];
            subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
            dst_reg[0 * RG + 0] = a0;
            dst_reg[1 * RG + 0] = a1;
            dst_reg[2 * RG + 0] = a2;
            dst_reg[3 * RG + 0] = a3;
            dst_reg[0 * RG + 1] = b0;
            dst_reg[1 * RG + 1] = b1;
            dst_reg[2 * RG + 1] = b2;
            dst_reg[3 * RG + 1] = b3;
        }
        {
            vFloat a0 = dst_reg[4 * TILE + 0 * RG + 0], a1 = dst_reg[4 * TILE + 1 * RG + 0];
            vFloat a2 = dst_reg[4 * TILE + 2 * RG + 0], a3 = dst_reg[4 * TILE + 3 * RG + 0];
            vFloat b0 = dst_reg[4 * TILE + 0 * RG + 1], b1 = dst_reg[4 * TILE + 1 * RG + 1];
            vFloat b2 = dst_reg[4 * TILE + 2 * RG + 1], b3 = dst_reg[4 * TILE + 3 * RG + 1];
            subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
            dst_reg[4 * TILE + 0 * RG + 0] = a0;
            dst_reg[4 * TILE + 1 * RG + 0] = a1;
            dst_reg[4 * TILE + 2 * RG + 0] = a2;
            dst_reg[4 * TILE + 3 * RG + 0] = a3;
            dst_reg[4 * TILE + 0 * RG + 1] = b0;
            dst_reg[4 * TILE + 1 * RG + 1] = b1;
            dst_reg[4 * TILE + 2 * RG + 1] = b2;
            dst_reg[4 * TILE + 3 * RG + 1] = b3;
        }
        step_face();
    }
    pass_end();
}

// ---------------------------------------------------------------- encode_records
// Per lane group (= one face row = one 16-value bfloat4_b group): optional RoPE (exact products, one fp32
// rounding, then RNE to bf16), shared exponent E = biased exponent of the group's max |v|, codes
// q = RNE(|v| / 2^(E-129)) clamped to 7 (the host rule, incl. its 2^-126 threshold), nibble bytes (even col
// low nibble), little-endian words in lanes 3 / 7, E in lane 0; stored as raw uint32.
sfpi_inline vFloat ror1(vFloat v) { return vFloat(subvec_shflror1(v)); }
sfpi_inline vUInt ror1u(vUInt v) { return vUInt(subvec_shflror1(v)); }

template <int ROFF, int PR, bool ROPE, int COFF, int SOFF>
inline void encode_iters(uint32_t iters) {
#pragma GCC unroll 0
    for (uint32_t it = 0; it < iters; ++it) {
        vFloat ev = dst_reg[0];
        vFloat od = dst_reg[1];
        if constexpr (ROPE) {
            vFloat c = dst_reg[COFF * TILE];
            vFloat s = dst_reg[SOFF * TILE];
            vFloat ne = rne(ev * c - od * s);
            vFloat no = rne(ev * s + od * c);
            ev = ne;
            od = no;
        }
        vFloat m = sfpi::max(sfpi::abs(ev), sfpi::abs(od));
        m = sfpi::max(m, ror1(m));
        m = sfpi::max(m, ror1(ror1(m)));
        m = sfpi::max(m, ror1(ror1(ror1(ror1(m)))));
        vInt E = exexp(m, ExponentMode::Biased);
        // q = RNE(|v| / 2^(E-129)) in one SFPMAD (Perf 1, perf_experiments/encode_sfpu_trim): v is bf16-valued
        // (<= 8 significant bits), so the host's truncate-then-RNE equals the exact RNE; |v| + C with
        // C = 2^(E-106) lands on C's binade whose ulp is 2^(E-129), so the single RNE rounding leaves q (0..8)
        // in the low 4 mantissa bits. Groups with E >= 128 prescale v by 2^-32 (B) and use 2^(E-138), so every
        // finite E works. Denormal v (host e == 0 -> q = 0) is flushed by the MAD: q = 0. A group whose max is
        // below 2^-126 has E = 0 -> all q = 0, exponent byte 0 (the host's threshold).
        vUInt t28 = as<vUInt>(E >> 7) << 28;
        vFloat C = as<vFloat>((as<vUInt>(E + 21) << 23) - t28);
        vFloat B = as<vFloat>(vUInt(0x3F800000u) - t28);
        vUInt re = as<vUInt>(ev * B + sfpi::copysgn(C, ev));
        vUInt ro = as<vUInt>(od * B + sfpi::copysgn(C, od));
        vUInt qb = (ro << 28) | (re << 24);   // top byte: q_odd << 4 | q_even, q in 0..8
        qb = qb - ((qb & 0x88000000u) >> 3);  // clamp 8 -> 7 per nibble
        // sign bits at nibble bit 3 (odd's sign from bit 31 of ro onto re >> 4), kept only where q != 0
        vUInt sg = as<vUInt>(sfpi::copysgn(as<vFloat>(re >> 4), as<vFloat>(ro))) & 0x88000000u;
        vUInt b = qb | ((qb + 0x77000000u) & sg);
        vUInt t = b | (ror1u(b) >> 8);          // little-endian bytes of the group's nibbles
        vUInt w = t | (ror1u(ror1u(t)) >> 16);  // lanes 3 / 7: nibble words 0 / 1
        v_if((vConstTileId & 14) == 0) { w = as<vUInt>(E); }
        v_endif;
        dst_reg[ROFF * TILE + PR] = w;
        dst_reg += RG;
    }
}

// encode_norm_trim2 encode: the masks 0x88000000 / 0x77000000 and the lane-in-group index (vConstTileId & 14,
// lanes 0-7 broadcast by SFPCONFIG, the same in every group) live in vConstIntPrgm0..2 (no SFPLOADI per
// iteration); the q MAD takes |v| (already computed for the max) instead of copysgn(C, v) (2 SFPMOV + 2
// SFPSETSGN fewer). Bit-identical words: see the comments in the loop.
inline void set_enc_consts() {
    vConstIntPrgm0 = static_cast<int>(0x88000000u);
    vConstIntPrgm1 = 0x77000000;
    vConstIntPrgm2 = vInt(vConstTileId & 14);
}

template <int ROFF, int PR, bool ROPE, int COFF, int SOFF>
inline void encode_iters_c(uint32_t iters) {
#pragma GCC unroll 0
    for (uint32_t it = 0; it < iters; ++it) {
        vFloat ev = dst_reg[0];
        vFloat od = dst_reg[1];
        if constexpr (ROPE) {
            vFloat c = dst_reg[COFF * TILE];
            vFloat s = dst_reg[SOFF * TILE];
            vFloat ne = rne(ev * c - od * s);
            vFloat no = rne(ev * s + od * c);
            ev = ne;
            od = no;
        }
        // nibble sign bits first (even's bit 31 -> bit 27, odd's at bit 31), so ev / od die here
        vUInt sg = as<vUInt>(sfpi::copysgn(as<vFloat>(as<vUInt>(ev) >> 4), od)) & as<vUInt>(vInt(vConstIntPrgm0));
        vFloat ae = sfpi::abs(ev);
        vFloat ao = sfpi::abs(od);
        vFloat m = sfpi::max(ae, ao);
        m = sfpi::max(m, ror1(m));
        m = sfpi::max(m, ror1(ror1(m)));
        m = sfpi::max(m, ror1(ror1(ror1(ror1(m)))));
        vInt E = exexp(m, ExponentMode::Biased);
        // q = RNE(|v| / 2^(E-129)) in one SFPMAD (Perf 1, perf_experiments/encode_sfpu_trim): v is bf16-valued
        // (<= 8 significant bits), so the host's truncate-then-RNE equals the exact RNE; |v| + C with
        // C = 2^(E-106) lands on C's binade whose ulp is 2^(E-129), so the single RNE rounding leaves q (0..8)
        // in the low 4 mantissa bits. Groups with E >= 128 prescale v by 2^-32 (B) and use 2^(E-138), so every
        // finite E works. Denormal v (host e == 0 -> q = 0) is flushed by the MAD: q = 0. A group whose max is
        // below 2^-126 has E = 0 -> all q = 0, exponent byte 0 (the host's threshold).
        vUInt t28 = as<vUInt>(E >> 7) << 28;
        vFloat C = as<vFloat>((as<vUInt>(E + 21) << 23) - t28);
        vFloat B = as<vFloat>(vUInt(0x3F800000u) - t28);
        // |v| * B + C: the baseline's v * B + copysgn(C, v) with the sign dropped (RNE is symmetric, so the
        // magnitude bits are identical; only the low byte is used below)
        vUInt re = as<vUInt>(ae * B + C);
        vUInt ro = as<vUInt>(ao * B + C);
        vUInt qb = (ro << 28) | (re << 24);                            // top byte: q_odd << 4 | q_even, q in 0..8
        qb = qb - ((qb & as<vUInt>(vInt(vConstIntPrgm0))) >> 3);       // clamp 8 -> 7 per nibble
        vUInt b = qb | ((qb + as<vUInt>(vInt(vConstIntPrgm1))) & sg);  // sign kept only where q != 0
        vUInt t = b | (ror1u(b) >> 8);                                 // little-endian bytes of the group's nibbles
        vUInt w = t | (ror1u(ror1u(t)) >> 16);                         // lanes 3 / 7: nibble words 0 / 1
        v_if(vInt(vConstIntPrgm2) == 0) { w = as<vUInt>(E); }
        v_endif;
        dst_reg[ROFF * TILE + PR] = w;
        dst_reg += RG;
    }
}

template <int ROFF, int PR, bool ROPE, int COFF, int SOFF>
inline void encode_tile(uint32_t x_slot, uint32_t first_face, uint32_t n_faces) {
    pass_begin(x_slot);
    for (uint32_t f = 0; f < first_face; ++f) {
        step_face();
    }
    encode_iters_c<ROFF, PR, ROPE, COFF, SOFF>(4 * n_faces);
    pass_end();
}

}  // namespace ds41
#endif  // TRISC_MATH

// tail_overlap: the latent is final after C-norm and the encode only reads it, so it is packed and pushed from a
// first commit of the same DEST section while the SFPU encodes (the writer's latent writes overlap the encode).
// Raw LLK (no compute-API helper releases a section without clearing it): the packer's first release is
// _llk_pack_dest_section_done_<.., clear_dest = false> (SEMGET once PACK has read DEST, no ZEROACC); math waits
// for that SEMGET (llk_math_wait_for_dest_available, MATH_PACK max is 1 in SyncFull) before its second commit;
// the second release (tile_regs_release) clears DEST as before.
template <uint32_t cb_latent_out, uint32_t x_tiles, uint32_t ratio>
inline void pack_latent_early() {
    tile_regs_commit();
    {
        MaybeDeviceZoneScope("C-pack-latent");
        cb_reserve_back(cb_latent_out, x_tiles);
        tile_regs_wait();
        pack_reconfig_data_format(cb_latent_out);
        if constexpr (ratio == 2) {
            pack_tile(0, cb_latent_out);
            pack_tile(4, cb_latent_out);
        } else {
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, cb_latent_out);
            }
        }
        PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
        cb_push_back(cb_latent_out, x_tiles);
    }
}

void kernel_main() {
    using namespace ds41_kv_compressor;
    constexpr uint32_t ratio = get_compile_time_arg_val(compute_ct::RATIO);
    constexpr uint32_t cb_p_chunks = get_compile_time_arg_val(compute_ct::CB_P_CHUNKS);
    constexpr uint32_t cb_rope_tables = get_compile_time_arg_val(compute_ct::CB_ROPE_TABLES);
    constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(compute_ct::CB_WEIGHT_TILES);
    constexpr uint32_t cb_latent_out = get_compile_time_arg_val(compute_ct::CB_LATENT_OUT);
    constexpr uint32_t cb_record_words = get_compile_time_arg_val(compute_ct::CB_RECORD_WORDS);
    // per-unit counts: unit_geometry() on the host
    constexpr uint32_t tiles_in = get_compile_time_arg_val(compute_ct::TILES_IN);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(compute_ct::X_TILES);
    constexpr uint32_t r_tiles = get_compile_time_arg_val(compute_ct::R_TILES);
    constexpr uint32_t w_tiles = get_compile_time_arg_val(compute_ct::W_TILES);
    static_assert(tiles_in == (ratio == 2 ? 8 : 4) && x_tiles == (ratio == 2 ? 2 : 4), "DEST slot plan below");
    static_assert(r_tiles == (ratio == 2 ? 1 : 2) && w_tiles == (ratio == 2 ? 1 : 2), "DEST slot plan below");
    // A unit arrives in two parts (Perf 1, perf_experiments/half_unit_overlap): ratio 2 part k = DEST slots
    // [K(2k), K(2k+1), G(2k), G(2k+1)] = kv and gate col tiles 8k .. 8k + 7; ratio 1 part k = X(2k), X(2k+1).
    // Part 0 is pooled (r2) / rounded and summed (r1) while part 1 is still in flight.
    constexpr uint32_t nsplit = get_compile_time_arg_val(compute_ct::NSPLIT);
    constexpr uint32_t part_tiles = tiles_in / nsplit;
    static_assert(nsplit == 2, "the DEST slot plan below pools one half (slots 4k .. 4k + 3) per part");

    const uint32_t count = get_arg_val<uint32_t>(compute_rt::COUNT_UNITS);
    [[maybe_unused]] const uint32_t eps_bits = get_common_arg_val<uint32_t>(compute_common::EPS_BITS);

    compute_kernel_hw_startup(cb_p_chunks, cb_latent_out);

    for (uint32_t u = 0; u < count; ++u) {
        // Unpack-to-dest is handshaked per tile with the math thread (math_unpack_to_dest_math_ready waits for
        // the SFPU to go idle before the unpacker may write DEST), and part 1 lands in slots the part-0 passes
        // never touch, so the split is race free.
        for (uint32_t k = 0; k < nsplit; ++k) {
            {
                MaybeDeviceZoneScope("C-wait-in");
                cb_wait_front(cb_p_chunks, (k + 1) * part_tiles);
                if (k == 0) {
                    tile_regs_acquire();
                }
            }
            {
                // load: exact fp32 p into DEST (UnpackToDestFp32)
                MaybeDeviceZoneScope("C-load");
                reconfig_data_format_srca(cb_p_chunks);
                copy_init(cb_p_chunks);
                for (uint32_t i = k * part_tiles; i < (k + 1) * part_tiles; ++i) {
                    copy_tile(cb_p_chunks, i, i);
                }
                MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
            }
            if constexpr (ratio == 2) {
                MaybeDeviceZoneScope("C-pool");
                MATH((ds41::pair_rows(4 * k)));
                MATH((ds41::pool_round(4 * k)));
                MATH((ds41::compact(4 * k)));
            } else {
                MaybeDeviceZoneScope("C-round");
                if (k == 0) {
                    MATH((ds41::round_sumsq_r1_part<true, false>(0, part_tiles, eps_bits)));
                } else {
                    MATH((ds41::round_sumsq_r1_part<false, true>(k * part_tiles, part_tiles, eps_bits)));
                }
            }
        }
        {
            MaybeDeviceZoneScope("C-wait-rope");
            cb_wait_front(cb_rope_tables, 2);
        }

        if constexpr (ratio == 2) {
            {
                MaybeDeviceZoneScope("C-norm");
                MATH((ds41::row_factors_r2(eps_bits)));

                if (u == 0) {
                    cb_wait_front(cb_weight_tiles, w_tiles);  // built by the writer while unit 0 is read and pooled
                }
                reconfig_data_format_srca(cb_weight_tiles);
                copy_init(cb_weight_tiles);
                copy_tile(cb_weight_tiles, 0, 5);
                copy_tile(cb_rope_tables, 0, 6);
                copy_tile(cb_rope_tables, 1, 7);
                MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
                MATH((ds41::normalize_r2_c()));
                MATH((ds41::unpair_rows()));
            }
            pack_latent_early<cb_latent_out, x_tiles, ratio>();
            MaybeDeviceZoneScope("C-encode");
            MATH((ds41::set_enc_consts()));
            // records: X0 -> slot 5 parity 0, X1 -> slot 5 parity 1; RoPE on X1 face 3 (cos slot 6, sin 7)
            MATH((ds41::encode_tile<5, 0, false, 0, 0>(0, 0, 4)));
            MATH((ds41::encode_tile<1, 1, false, 0, 0>(4, 0, 3)));
            MATH((ds41::encode_tile<1, 1, true, 2, 3>(4, 3, 1)));
        } else {
            {
                MaybeDeviceZoneScope("C-norm");

                if (u == 0) {
                    cb_wait_front(cb_weight_tiles, w_tiles);  // built by the writer while unit 0 is read and pooled
                }
                reconfig_data_format_srca(cb_weight_tiles);
                copy_init(cb_weight_tiles);
                copy_tile(cb_weight_tiles, 0, 4);
                copy_tile(cb_weight_tiles, 1, 5);
                MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
                MATH((ds41::normalize_r1_c()));
                copy_tile(cb_rope_tables, 0, 5);
                copy_tile(cb_rope_tables, 1, 6);
            }
            pack_latent_early<cb_latent_out, x_tiles, ratio>();
            MaybeDeviceZoneScope("C-encode");
            MATH((ds41::set_enc_consts()));
            // records: X0 -> slot 4 p0, X1 -> slot 4 p1, X2 -> slot 7 p0, X3 -> slot 7 p1 (RoPE faces 2, 3)
            MATH((ds41::encode_tile<4, 0, false, 0, 0>(0, 0, 4)));
            MATH((ds41::encode_tile<3, 1, false, 0, 0>(1, 0, 4)));
            MATH((ds41::encode_tile<5, 0, false, 0, 0>(2, 0, 4)));
            MATH((ds41::encode_tile<4, 1, false, 0, 0>(3, 0, 2)));
            MATH((ds41::encode_tile<4, 1, true, 2, 3>(3, 2, 2)));
        }

        MATH((llk_math_wait_for_dest_available()));  // the packer's latent SEMGET (MATH_PACK back below max)
        tile_regs_commit();
        cb_pop_front(cb_p_chunks, tiles_in);
        cb_pop_front(cb_rope_tables, 2);

        {
            MaybeDeviceZoneScope("C-wait-out");
            cb_reserve_back(cb_record_words, r_tiles);
            tile_regs_wait();
        }
        MaybeDeviceZoneScope("C-pack");
        pack_reconfig_data_format(cb_record_words);
        if constexpr (ratio == 2) {
            pack_tile(5, cb_record_words);
        } else {
            pack_tile(4, cb_record_words);
            pack_tile(7, cb_record_words);
        }
        tile_regs_release();
        cb_push_back(cb_record_words, r_tiles);
    }
    if (count > 0) {
        cb_pop_front(cb_weight_tiles, w_tiles);
    }
}
