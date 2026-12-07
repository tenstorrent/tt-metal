// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GDN decode stage: the SFPI math of one item (user b, v-head h) on fp32 DST (8 tiles, full sync).
// Adapted from models/autoports/zai_org_glm_5_3_flash/tt/kernels/kda_rec/kda_rec_v2_sfpu.hpp (KDA = per-key decay;
// GDN = the same recurrence with a scalar decay g broadcast over the key dim), plus the GDN prologue (conv + silu,
// g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b)).
//
// DST: slots 0..3 = state tiles S[mi][0..3] of key tile mi (prologue: conv record 0..1, head constants 2..3);
// slot 4 = VEC (gdn_common.hpp); slot 5 = ACC contraction accumulators (norm window: head constants tile 0, so the
// norm weight is at ACC planes 0..3); slot 6 = BC broadcasts + lane masks; slot 7 = OD (o, delta patterns).
// Math per item (fp32): qn = q / sqrt(|q|^2 + 1e-6) / sqrt(128), kn = k / sqrt(|k|^2 + 1e-6), d = exp(g), qk = qn.kn
//   u_j = sum_i (kn_i d) S_ij; w_j = sum_i (qn_i d) S_ij; delta = (v - u) beta; o = w + qk delta;
//   S'_ij = S_ij d + kn_i delta_j; on = o / sqrt(mean(o^2) + eps) * w_norm * sigmoid(z)
// Cross-lane steps: rotate-and-add over the 8 SFPU columns (SFPSHFT2), 4x4 sub-row transpose (SFPTRANSP). Rule kept
// from kda_rec v2: across a subvec_transp nothing is live but its 4 operands (L4..L7 are clobbered).
#pragma once

namespace ckernel::sfpu::gdnv {
constexpr int PT = 32;
constexpr int CONV = 0, HC = 2 * PT, VEC = 4 * PT, ACC = 5 * PT, BC = 6 * PT, OD = 7 * PT;
constexpr int VQ = 0, VK = 4, VG = 8, VV = 12, VGO = 16, VBETA = 20, VKN = 21, VQK = 25, VA = 28, VB = 29;
constexpr int VT0 = 26, VT1 = 27;
constexpr int BC_A = 0, BC_B = 8, BC_MASK = 16;
constexpr int OD_O = 0;
constexpr int OD_U = 28, OD_W = 29, OD_DL = 30;
// the delta planes (value tile ni, column group cg: i = 4 ni + cg) live in VEC planes that pass 2 and the norm do not
// read (q, k, exp(g) copies 1..3, temps, a, b), so pass 2 unpacks VEC2 only (no DELTA tile per key tile)
constexpr int vd(int i) { return i < 8 ? i : (i < 11 ? i + 1 : i + 15); }  // 0..7, 9..11, 26..30
constexpr int HC_W = HC + 0, HC_NEGA = HC + 4, HC_DTB = HC + 5, HC_TAP = HC + 8;
constexpr int sp(int bb, int cg) { return (2 * (bb >> 2) + (cg >> 1)) * 8 + 2 * (bb & 3) + (cg & 1); }
constexpr int row0(int cg) { return (cg >> 1) * 8 + (cg & 1); }
}  // namespace ckernel::sfpu::gdnv

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat gdn_ror(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }

sfpi_inline sfpi::vFloat gdn_rowsum8(sfpi::vFloat v) {
    v = v + gdn_ror(v);
    v = v + gdn_ror(gdn_ror(v));
    const sfpi::vFloat t = gdn_ror(gdn_ror(v));
    v = v + gdn_ror(gdn_ror(t));
    return v;
}

sfpi_inline void gdn_total(const int P, sfpi::vFloat v) {
    v = gdn_rowsum8(v);
    sfpi::vFloat a = v, b = v, c = v, d = v;
    sfpi::subvec_transp(a, b, c, d);
    sfpi::dst_reg[P] = (a + b) + (c + d);
}

sfpi_inline void gdn_subrow_sum(const int P0, const int P) {
    sfpi::vFloat a = sfpi::dst_reg[P0 + 0], b = sfpi::dst_reg[P0 + 1];
    sfpi::vFloat c = sfpi::dst_reg[P0 + 2], d = sfpi::dst_reg[P0 + 3];
    sfpi::subvec_transp(a, b, c, d);
    sfpi::dst_reg[P] = (a + b) + (c + d);
}

sfpi_inline void gdn_spread4(const int P, const int Q0, const int Q1, const int Q2, const int Q3) {
    sfpi::vFloat a = sfpi::dst_reg[P], b = sfpi::dst_reg[P], c = sfpi::dst_reg[P], d = sfpi::dst_reg[P];
    sfpi::subvec_transp(a, b, c, d);
    sfpi::dst_reg[Q0] = a;
    sfpi::dst_reg[Q1] = b;
    sfpi::dst_reg[Q2] = c;
    sfpi::dst_reg[Q3] = d;
}

sfpi_inline sfpi::vFloat gdn_rsqrt(const sfpi::vFloat x) {
    const sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f3759df) - i);
    const sfpi::vFloat hx = x * 0.5f;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

sfpi_inline sfpi::vFloat gdn_recip(const sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_recip(x);
    sfpi::vFloat t = 2.0f - x * y;
    y = y * t;
    t = 2.0f - x * y;
    return y * t;
}

sfpi_inline sfpi::vFloat gdn_sigmoid(const sfpi::vFloat z) {
    const sfpi::vFloat e = _sfpu_exp_fp32_accurate_<false>(sfpi::min(-z, 88.0f));
    return gdn_recip(e + 1.0f);
}

// softplus(x) = max(x, 0) + log(1 + e), e = exp(-|x|) in (0, 1]: log(1 + e) = 2 atanh(s), s = e / (2 + e) <= 1/3
// (no 1 + e rounding; series to s^13: truncation < 5e-9)
sfpi_inline sfpi::vFloat gdn_softplus(const sfpi::vFloat x) {
    const sfpi::vFloat ax = sfpi::abs(x);
    const sfpi::vFloat e = _sfpu_exp_fp32_accurate_<false>(-ax);
    const sfpi::vFloat s = e * gdn_recip(e + 2.0f);
    const sfpi::vFloat s2 = s * s;
    sfpi::vFloat p = s2 * (1.0f / 13.0f) + (1.0f / 11.0f);
    p = p * s2 + (1.0f / 9.0f);
    p = p * s2 + (1.0f / 7.0f);
    p = p * s2 + (1.0f / 5.0f);
    p = p * s2 + (1.0f / 3.0f);
    p = p * s2 + 1.0f;
    sfpi::vFloat r = 2.0f * s * p;
    v_if(x > 0.0f) { r = r + x; }
    v_endif;
    return r;
}

// GDN prologue on CONV (slots 0..1), HC (slots 2..3) and VEC (slot 4): VEC q / k / v planes <- silu(conv); VEC g planes
// <- -exp(A_log) softplus(a + dt_bias) (every lane); VEC beta <- sigmoid(b)
inline void gdn_pre() {
    using namespace gdnv;
#pragma GCC unroll 3
    for (int g = 0; g < 3; g++) {
        const int vb = g == 0 ? VQ : (g == 1 ? VK : VV);
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            sfpi::vFloat acc = sfpi::dst_reg[HC_TAP + 4 * g + m] * sfpi::dst_reg[CONV + 4 * g + m];
            acc = acc + sfpi::dst_reg[HC_TAP + 12 + 4 * g + m] * sfpi::dst_reg[CONV + 12 + 4 * g + m];
            acc = acc + sfpi::dst_reg[HC_TAP + 24 + 4 * g + m] * sfpi::dst_reg[CONV + 24 + 4 * g + m];
            acc = acc + sfpi::dst_reg[HC_TAP + 36 + 4 * g + m] * sfpi::dst_reg[VEC + vb + m];
            sfpi::dst_reg[VEC + vb + m] = acc * gdn_sigmoid(acc);
        }
    }
    {
        const sfpi::vFloat x = sfpi::vFloat(sfpi::dst_reg[VEC + VA]) + sfpi::dst_reg[HC_DTB];
        const sfpi::vFloat g = sfpi::dst_reg[HC_NEGA] * gdn_softplus(x);
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            sfpi::dst_reg[VEC + VG + m] = g;
        }
    }
    sfpi::dst_reg[VEC + VBETA] = gdn_sigmoid(sfpi::dst_reg[VEC + VB]);
}

inline void gdn_masks() {
    using namespace gdnv;
    const sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
#pragma GCC unroll 8
    for (int c = 0; c < 8; c++) {
        sfpi::vFloat m = 0.0f;
        v_if(col == c) { m = 1.0f; }
        v_endif;
        sfpi::dst_reg[BC + BC_MASK + c] = m;
    }
}

// d = exp(g), the q / k l2 norms, qd / kd / kn, qk; then the column masks
template <uint32_t SCALE_BITS>
inline void gdn_prep() {
    using namespace gdnv;
#pragma GCC unroll 4
    for (int m = 0; m < 4; m++) {
        sfpi::dst_reg[VEC + VG + m] = _sfpu_exp_fp32_accurate_<false>(sfpi::dst_reg[VEC + VG + m]);
    }
    {
        sfpi::vFloat sq = 0.0f;
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            const sfpi::vFloat q = sfpi::dst_reg[VEC + VQ + m];
            sq = sq + q * q;
        }
        gdn_total(VEC + VT0, sq);
    }
    {
        sfpi::vFloat sk = 0.0f;
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            const sfpi::vFloat k = sfpi::dst_reg[VEC + VK + m];
            sk = sk + k * k;
        }
        gdn_total(VEC + VT1, sk);
    }
    sfpi::dst_reg[VEC + VT0] =
        gdn_rsqrt(sfpi::vFloat(sfpi::dst_reg[VEC + VT0]) + 1e-6f) * Converter::as_float(SCALE_BITS);
    sfpi::dst_reg[VEC + VT1] = gdn_rsqrt(sfpi::vFloat(sfpi::dst_reg[VEC + VT1]) + 1e-6f);
    {
        const sfpi::vFloat iq = sfpi::dst_reg[VEC + VT0];
        const sfpi::vFloat ik = sfpi::dst_reg[VEC + VT1];
        sfpi::vFloat qk = 0.0f;
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            const sfpi::vFloat qn = sfpi::dst_reg[VEC + VQ + m] * iq;
            const sfpi::vFloat kn = sfpi::dst_reg[VEC + VK + m] * ik;
            const sfpi::vFloat d = sfpi::dst_reg[VEC + VG + m];
            qk = qk + qn * kn;
            sfpi::dst_reg[VEC + VKN + m] = kn;
            sfpi::dst_reg[VEC + VQ + m] = qn * d;
            sfpi::dst_reg[VEC + VK + m] = kn * d;
        }
        sfpi::dst_reg[VEC + VQK] = qk;
    }
    gdn_total(VEC + VQK, sfpi::dst_reg[VEC + VQK]);
    gdn_masks();
}

template <int MI, int A, int B>
inline void gdn_bcast() {
    using namespace gdnv;
#pragma GCC unroll 8
    for (int bb = 0; bb < 8; bb++) {
        const sfpi::vFloat m = sfpi::dst_reg[BC + BC_MASK + bb];
        sfpi::dst_reg[BC + BC_A + bb] = gdn_rowsum8(sfpi::dst_reg[VEC + A + MI] * m);
        sfpi::dst_reg[BC + BC_B + bb] = gdn_rowsum8(sfpi::dst_reg[VEC + B + MI] * m);
    }
}

// BC_B <- the per-band broadcasts of VEC planes A + MI only (pass 2: the decay is a scalar, VEC plane VG)
template <int MI, int A>
inline void gdn_bcast1() {
    using namespace gdnv;
#pragma GCC unroll 8
    for (int bb = 0; bb < 8; bb++) {
        const sfpi::vFloat m = sfpi::dst_reg[BC + BC_MASK + bb];
        sfpi::dst_reg[BC + BC_B + bb] = gdn_rowsum8(sfpi::dst_reg[VEC + A + MI] * m);
    }
}

// NV: value tiles on this core (SPLIT = 4 / NV cores per item); state tiles of key tile mi in slots 0..NV-1
template <bool FIRST, int NV>
inline void gdn_pass1() {
    using namespace gdnv;
#pragma GCC unroll 4
    for (int ni = 0; ni < NV; ni++) {
#pragma GCC unroll 4
        for (int cg = 0; cg < 4; cg++) {
            sfpi::vFloat au = 0.0f, aw = 0.0f;
#pragma GCC unroll 8
            for (int bb = 0; bb < 8; bb++) {
                const sfpi::vFloat s = sfpi::dst_reg[ni * PT + sp(bb, cg)];
                au = au + s * sfpi::dst_reg[BC + BC_A + bb];
                aw = aw + s * sfpi::dst_reg[BC + BC_B + bb];
            }
            if constexpr (FIRST) {
                sfpi::dst_reg[ACC + 4 * ni + cg] = au;
                sfpi::dst_reg[ACC + 16 + 4 * ni + cg] = aw;
            } else {
                sfpi::dst_reg[ACC + 4 * ni + cg] = sfpi::dst_reg[ACC + 4 * ni + cg] + au;
                sfpi::dst_reg[ACC + 16 + 4 * ni + cg] = sfpi::dst_reg[ACC + 16 + 4 * ni + cg] + aw;
            }
        }
    }
}

// BLK: this core's value block (global value tile = BLK * NV + ni); VEC holds every value (global planes)
template <int NV, int BLK>
inline void gdn_mid() {
    using namespace gdnv;
#pragma GCC unroll 4
    for (int ni = 0; ni < NV; ni++) {
        gdn_subrow_sum(ACC + 4 * ni, OD + OD_U);
        gdn_subrow_sum(ACC + 16 + 4 * ni, OD + OD_W);
        {
            const sfpi::vFloat v = sfpi::dst_reg[VEC + VV + BLK * NV + ni], u = sfpi::dst_reg[OD + OD_U];
            const sfpi::vFloat w = sfpi::dst_reg[OD + OD_W];
            const sfpi::vFloat dl = (v - u) * sfpi::dst_reg[VEC + VBETA];
            sfpi::dst_reg[OD + OD_O + ni] = w + sfpi::dst_reg[VEC + VQK] * dl;
            sfpi::dst_reg[OD + OD_DL] = dl;
        }
        gdn_spread4(
            OD + OD_DL,
            VEC + vd(4 * ni + 0),
            VEC + vd(4 * ni + 1),
            VEC + vd(4 * ni + 2),
            VEC + vd(4 * ni + 3));  // fmt: skip
    }
}

template <int NV>
inline void gdn_pass2() {
    using namespace gdnv;
    const sfpi::vFloat d = sfpi::dst_reg[VEC + VG];  // exp(g), every lane
#pragma GCC unroll 4
    for (int ni = 0; ni < NV; ni++) {
#pragma GCC unroll 4
        for (int cg = 0; cg < 4; cg++) {
            const sfpi::vFloat dl = sfpi::dst_reg[VEC + vd(4 * ni + cg)];
#pragma GCC unroll 8
            for (int bb = 0; bb < 8; bb++) {
                sfpi::vFloat s = sfpi::dst_reg[ni * PT + sp(bb, cg)];
                s = s * d;
                s = s + sfpi::dst_reg[BC + BC_B + bb] * dl;
                sfpi::dst_reg[ni * PT + sp(bb, cg)] = s;
            }
        }
    }
}

// gated norm: the head's four o planes P0..P3 (global value-tile order; SPLIT 1: OD 0..3), this core's o (OD 0..NV-1),
// norm weight (ACC planes = head constants tile 0), z (VEC 16..19) -> row 0 of slots 0..NV-1. Every core of an item
// sums the same four planes in the same order: 1 / rms is bitwise the same on all of them.
template <uint32_t EPS_BITS, uint32_t INV_V_BITS, int NV, int BLK, int P0, int P1, int P2, int P3>
inline void gdn_norm() {
    using namespace gdnv;
    {
        sfpi::vFloat ss = 0.0f;
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            const sfpi::vFloat o = sfpi::dst_reg[m == 0 ? P0 : (m == 1 ? P1 : (m == 2 ? P2 : P3))];
            ss = ss + o * o;
        }
        gdn_total(OD + OD_U, ss);
    }
    sfpi::dst_reg[OD + OD_U] = gdn_rsqrt(
        sfpi::vFloat(sfpi::dst_reg[OD + OD_U]) * Converter::as_float(INV_V_BITS) + Converter::as_float(EPS_BITS));
#pragma GCC unroll 4
    for (int ni = 0; ni < NV; ni++) {
        {
            sfpi::vFloat on = sfpi::vFloat(sfpi::dst_reg[OD + OD_O + ni]) * sfpi::dst_reg[OD + OD_U];
            on = on * sfpi::dst_reg[ACC + BLK * NV + ni];
            on = on * gdn_sigmoid(sfpi::dst_reg[VEC + VGO + BLK * NV + ni]);
            sfpi::dst_reg[OD + OD_DL] = on;
        }
        gdn_spread4(OD + OD_DL, ni * PT + row0(0), ni * PT + row0(1), ni * PT + row0(2), ni * PT + row0(3));
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH
