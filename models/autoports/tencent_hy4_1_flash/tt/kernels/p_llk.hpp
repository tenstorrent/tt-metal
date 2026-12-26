// Prefill experts, LLK level: 32 rows at once on top of x_llk.h.
#pragma once
#include "x_llk.h"

#ifdef TRISC_PACK
namespace ckernel::sfpu {
// DEST tiles 0-2 hold 32 rows of [gate | up], 16 intermediates each: faces 0, 1 rows 0-15, faces 2, 3 rows 16-31.
// y = silu(min(gate, 10)) clamp(up) weight goes to three faces in a row: rows 0-15 to tile 3, then rows 16-31 to tile 0, whose
// faces are free by then. The weights sit in face 3 of tile 3. The arithmetic is x_activation's.
template <bool LOWER>
inline void p_activation_half(const volatile uint32_t* weight) {
    using namespace sfpi;
    constexpr uint32_t W = 3 * 32 + 24, UP = 8, FROM = LOWER ? 16 : 0, TO = LOWER ? 0 : 3 * 32;
    for (uint32_t g = 0; g < 4; ++g) {
        vFloat a = Converter::as_float(weight[g * 4]);
        vFloat b = Converter::as_float(weight[g * 4 + 1]);
        vFloat c = Converter::as_float(weight[g * 4 + 2]);
        vFloat d = Converter::as_float(weight[g * 4 + 3]);
        vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        subvec_transp(a, b, c, d, z0, z1, z2, z3);
        dst_reg[W + 2 * g] = a;
    }
    for (uint32_t g = 0; g < 4; ++g) {
        for (uint32_t t = 0; t < 6; ++t) {
            const uint32_t at = 2 * g + (t >> 1) * 32 + (t & 1) + FROM;
            vFloat gate = sfpi::min(vFloat(dst_reg[at]), 10.0f);
            vFloat mag = sfpi::setsgn(gate, 0);
            vFloat z = sfpi::max(mag * vConstFloatPrgm0 + 127.0f, 0.5f);
            vInt m = sfpi::exman(z, MantissaMode::ImplicitOne);
            vInt s = sfpi::shft(m, sfpi::exexp(z), ShiftMode::Logical);
            vFloat y = sfpi::as<vFloat>(s);
            vFloat f = sfpi::convert<vFloat>(sfpi::exman(y), RoundMode::Nearest);
            vFloat e = 1.305414094153441e-22f;
            e = e * f + 3.235038207097512e-15f;
            e = e * f + 8.286510677635306e-08f;
            e = e * f + 1.0f;
            e = sfpi::setexp(e, sfpi::exexp(y, ExponentMode::Biased));
            v_if(gate < 0.0f) { gate = gate * e; }
            v_endif;
            gate = gate * _silu_glu_reciprocal_(e + 1.0f);
            vFloat up = sfpi::clamp(vFloat(dst_reg[at + UP]), -10.0f, 10.0f);
            gate = gate * up;
            dst_reg[TO + 2 * g + (t >> 1) * 8 + (t & 1)] = gate * vFloat(dst_reg[W + 2 * g]);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

#ifdef TRISC_MATH
namespace xp {
// as down_block, results in rows 0-15 (half 0) or 16-31 (half 1) of DEST tiles 0-3
inline void down_half(uint32_t half) {
    math::set_dst_write_addr<DstTileShape::Tile32x16, UnpackDestination::SrcRegs>(half);
    ckernel_template::run();
}
}  // namespace xp
#endif
