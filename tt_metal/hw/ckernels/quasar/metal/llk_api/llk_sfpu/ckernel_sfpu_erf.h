// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// erf(x) = x * P(x^2) / Q(x^2) on [-10, 10]. In x^2, P and Q have degree 3 and 4 for BF16 and 7 and 8
// for FP32.

#ifdef INP_FLOAT32
// P(t) = p0 + p1 t + ... + p7 t^7
constexpr int ERF_NUM_TERMS = 8;
constexpr float ERF_NUM[ERF_NUM_TERMS] = {
    1.1283791065e+00f,
    2.1477432549e-01f,
    6.2133435160e-02f,
    5.6230435148e-03f,
    6.1307044234e-04f,
    1.7678321456e-05f,
    2.7384647439e-08f,
    -2.8632063387e-10f};
// Q(t) = 1 + q1 t + ... + q8 t^8
constexpr int ERF_DEN_TERMS = 8;
constexpr float ERF_DEN[ERF_DEN_TERMS] = {
    5.2367275953e-01f,
    1.2961706519e-01f,
    1.9642570987e-02f,
    1.9545555115e-03f,
    1.3179056987e-04f,
    1.3156344494e-06f,
    -3.5153888689e-09f,
    -6.7350725691e-12f};
#else
// n8/d8 rational, coefficients aligned with WH v3 on-device refit (see PR #42540).
constexpr int ERF_NUM_TERMS = 4;
constexpr float ERF_NUM[ERF_NUM_TERMS] = {1.1280932447e+00f, 2.7609212279e-01f, 4.5400281738e-02f, 7.4481184425e-04f};
constexpr int ERF_DEN_TERMS = 4;
constexpr float ERF_DEN[ERF_DEN_TERMS] = {5.7439188334e-01f, 1.3675764810e-01f, 8.2844606784e-03f, 2.4813862145e-05f};
#endif

// Coefficient slots, highest power first (even: numerator, odd: denominator). Slot k < 3 lives in Prgm k
// (erf_init), except slot 0 in accurate mode, where Prgm0 holds Newton's 2.0. The others are one or two
// SFPLOADIs a pass, each shared by the pass's two rows, unless erf_hoist.
template <bool APPROXIMATION_MODE>
constexpr bool erf_in_prgm(int slot) {
    return slot < 3 && (APPROXIMATION_MODE || slot > 0);
}

// Approximate BF16: slots 3..7 fit in LRegs held across a one-row loop, which beats reloading them for two rows.
constexpr int ERF_HOIST_SLOTS = 5;
template <bool APPROXIMATION_MODE>
constexpr bool erf_hoist() {
    return APPROXIMATION_MODE && ERF_NUM_TERMS + ERF_DEN_TERMS <= 3 + ERF_HOIST_SLOTS;
}

struct ErfLRegs {
    sfpi::vFloat h[ERF_HOIST_SLOTS];
};

template <int SLOT>
constexpr float erf_slot_value() {
    if constexpr (SLOT % 2 == 0) {
        return ERF_NUM[ERF_NUM_TERMS - 1 - SLOT / 2];
    } else {
        return ERF_DEN[ERF_DEN_TERMS - 1 - SLOT / 2];
    }
}

template <bool APPROXIMATION_MODE, int SLOT>
sfpi_inline sfpi::vFloat erf_coeff(const ErfLRegs& r) {
    if constexpr (!erf_in_prgm<APPROXIMATION_MODE>(SLOT) && erf_hoist<APPROXIMATION_MODE>()) {
        return r.h[SLOT - 3];
    } else if constexpr (!erf_in_prgm<APPROXIMATION_MODE>(SLOT)) {
        return erf_slot_value<SLOT>();
    } else if constexpr (SLOT == 0) {
        return sfpi::vConstFloatPrgm0;
    } else if constexpr (SLOT == 1) {
        return sfpi::vConstFloatPrgm1;
    } else {
        return sfpi::vConstFloatPrgm2;
    }
}

// Horner step I adds the next coefficient to both chains of each row; Q has one more step, its constant 1.
// With two rows (TWO) one load of a coefficient serves both, and the four chains hide each other's SFPMAD
// latency.
template <bool APPROXIMATION_MODE, bool TWO, int I>
sfpi_inline void erf_horner(
    sfpi::vFloat& n0,
    sfpi::vFloat& d0,
    sfpi::vFloat x0,
    sfpi::vFloat& n1,
    sfpi::vFloat& d1,
    sfpi::vFloat x1,
    const ErfLRegs& r) {
    if constexpr (I < ERF_DEN_TERMS) {
        const sfpi::vFloat c = erf_coeff<APPROXIMATION_MODE, 2 * I + 1>(r);
        d0 = d0 * x0 + c;
        if constexpr (TWO) {
            d1 = d1 * x1 + c;
        }
    } else if constexpr (I == ERF_DEN_TERMS) {
        d0 = d0 * x0 + 1.0f;  // 1.0 is a constant register, no load
        if constexpr (TWO) {
            d1 = d1 * x1 + 1.0f;
        }
    }
    if constexpr (I < ERF_NUM_TERMS) {
        const sfpi::vFloat c = erf_coeff<APPROXIMATION_MODE, 2 * I>(r);
        n0 = n0 * x0 + c;
        if constexpr (TWO) {
            n1 = n1 * x1 + c;
        }
    }
    if constexpr (I < ERF_DEN_TERMS || I + 1 < ERF_NUM_TERMS) {
        erf_horner<APPROXIMATION_MODE, TWO, I + 1>(n0, d0, x0, n1, d1, x1, r);
    }
}

// erf of Dest row 0, and of row 1 too when TWO.
template <bool APPROXIMATION_MODE, bool TWO>
sfpi_inline void erf_rows(const ErfLRegs& r) {
    // Clamping x^2 at 100 clamps |x| at 10, where erf is already +-1, and keeps the chains finite for inf.
    // x0 / x1 hold x^2 from here on.
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = 0.0f, n1 = 0.0f, d1 = 0.0f;
    if constexpr (TWO) {
        x1 = sfpi::dst_reg[1];
    }
    x0 = x0 * x0;
    if constexpr (TWO) {
        x1 = x1 * x1;
    }
    x0 = sfpi::min(x0, 100.0f);
    if constexpr (TWO) {
        x1 = sfpi::min(x1, 100.0f);
    }
    sfpi::vFloat d0 = erf_coeff<APPROXIMATION_MODE, 1>(r) * x0 + erf_coeff<APPROXIMATION_MODE, 3>(r);
    sfpi::vFloat n0 = erf_coeff<APPROXIMATION_MODE, 0>(r) * x0 + erf_coeff<APPROXIMATION_MODE, 2>(r);
    if constexpr (TWO) {
        d1 = erf_coeff<APPROXIMATION_MODE, 1>(r) * x1 + erf_coeff<APPROXIMATION_MODE, 3>(r);
        n1 = erf_coeff<APPROXIMATION_MODE, 0>(r) * x1 + erf_coeff<APPROXIMATION_MODE, 2>(r);
    }
    erf_horner<APPROXIMATION_MODE, TWO, 2 /*I*/>(n0, d0, x0, n1, d1, x1, r);

    // x is read again from Dest so neither row holds it in an LReg through the Horner chains. Q >= 1, so 1/Q
    // needs no 0 / inf / NaN guard; accurate mode adds two Newton steps. The rows' steps alternate so no SFPMAD
    // waits on the one before it.
    n0 = n0 * sfpi::vFloat(sfpi::dst_reg[0]);
    if constexpr (TWO) {
        n1 = n1 * sfpi::vFloat(sfpi::dst_reg[1]);
    }
    sfpi::vFloat y0 = sfpi::approx_recip(d0);
    sfpi::vFloat y1 = 0.0f;
    if constexpr (TWO) {
        y1 = sfpi::approx_recip(d1);
    }
    if constexpr (!APPROXIMATION_MODE) {
        for (int i = 0; i < 2; i++) {
            sfpi::vFloat t0 = sfpi::vConstFloatPrgm0 - d0 * y0;
            if constexpr (TWO) {
                sfpi::vFloat t1 = sfpi::vConstFloatPrgm0 - d1 * y1;
                y0 = y0 * t0;
                y1 = y1 * t1;
            } else {
                y0 = y0 * t0;
            }
        }
    }
    n0 = n0 * y0;
    if constexpr (TWO) {
        n1 = n1 * y1;
    }
    // The fit overshoots 1 slightly in the tail and x * P keeps growing past |x| = 10. Clamp it, since a
    // value above 1 biases later ops (e.g. decomposed GELU in CLIP). For two rows, copysgn(min(|r|, 1), r) is
    // sfpi::symmetric_clamp(r, 1.0f), split so the rows' steps alternate around SFPSWAP's bubble.
    if constexpr (TWO) {
        sfpi::vFloat a0 = sfpi::abs(n0);
        sfpi::vFloat a1 = sfpi::abs(n1);
        a0 = sfpi::min(a0, 1.0f);
        a1 = sfpi::min(a1, 1.0f);
        n0 = sfpi::copysgn(a0, n0);
        n1 = sfpi::copysgn(a1, n1);
        sfpi::dst_reg[0] = n0;
        sfpi::dst_reg[1] = n1;
    } else {
        sfpi::dst_reg[0] = sfpi::clamp(n0, -1.0f, +1.0f);
    }
}

// Whether BF16 DEST runs the generated erf kernel as one call over the whole tile.
inline constexpr bool erf_bf16_whole_tile = false;

template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_erf() {
    static_assert(ERF_NUM_TERMS >= 2 && ERF_DEN_TERMS >= 2, "Horner chains start from two coefficients");
    if constexpr (erf_hoist<APPROXIMATION_MODE>()) {
        const ErfLRegs r = {
            {erf_slot_value<3>(), erf_slot_value<4>(), erf_slot_value<5>(), erf_slot_value<6>(), erf_slot_value<7>()}};
        // Unrolled so the coefficients above stay in LRegs; the compiler replays one pass.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            erf_rows<APPROXIMATION_MODE, false /*TWO*/>(r);
            sfpi::dst_reg++;
        }
    } else {
        const ErfLRegs r = {};
        // Two rows a pass: a reloaded coefficient serves both, and their chains fill each other's SFPMAD latency.
        for (int d = 0; d < ITERATIONS / 2; d++) {
            erf_rows<APPROXIMATION_MODE, true /*TWO*/>(r);
            sfpi::dst_reg += 2;
        }
        if constexpr (ITERATIONS % 2) {
            erf_rows<APPROXIMATION_MODE, false /*TWO*/>(r);
            sfpi::dst_reg++;
        }
    }
}

template <bool APPROXIMATION_MODE>
void erf_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    _init_reciprocal_<APPROXIMATION_MODE>();
    if constexpr (APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = erf_slot_value<0>();
    }
    sfpi::vConstFloatPrgm1 = erf_slot_value<1>();
    sfpi::vConstFloatPrgm2 = erf_slot_value<2>();
}

}  // namespace ckernel::sfpu
