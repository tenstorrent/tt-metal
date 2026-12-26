// Prefill: SFPU helpers. An SFPU register dst_reg[p] ("plane") is 4 rows x 8 columns: rows 4 (p % 8 / 2) .. + 3 of face p / 8, even
// columns for even p, odd columns for odd p; 32 planes per tile.
#pragma once
#ifdef TRISC_MATH
#include <utility>
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
namespace ckernel::sfpu {
using namespace sfpi;
constexpr float RMS_EPS = 1e-5f, HC_EPS = 1e-6f;
sfpi_inline vFloat colsum_(vFloat a) {  // the sum over the eight columns, in all of them
    vFloat s = a;
    for (int i = 0; i < 7; ++i) {
        a = subvec_shflror1(a);
        s = s + a;
    }
    return s;
}
sfpi_inline vFloat rsqrt(vFloat x) {
    vFloat y = as<vFloat>(vInt(0x5f3759df) - as<vInt>(as<vUInt>(x) >> 1));
    vFloat hx = x * 0.5f;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}
sfpi_inline vFloat sigmoid32(vFloat z) {
    const vFloat x = _sfpu_exp_fp32_accurate_<false>(sfpi::min(-z, 88.0f)) + 1.0f;
    vFloat y = approx_recip(x);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}
// rounded to bf16, held as fp32: a vFloat16b assigned to dst_reg is stored in 16-bit mode, which hits other rows of a 32-bit DST
sfpi_inline vFloat nearest16(vFloat x) {
    vFloat y = convert<vFloat16b>(x, RoundMode::Nearest);
    return y;
}
constexpr int row_of(int p) { return p % 8 / 2 + p / 16 * 4; }  // token group of plane p of a tile
// vector v (4 equal rows of 32 values) of a constants tile, at the columns of plane p of a data tile
constexpr int vec(int v, int p) { return v / 4 * 16 + p % 16 / 8 * 8 + v % 4 * 2 + p % 2; }
template <template <int> class F, int... p>
sfpi_inline void each(std::integer_sequence<int, p...>) { (F<p>::run(), ...); }
#define PLANES(name, n) inline void name() { each<name##_>(std::make_integer_sequence<int, n>{}); }

}  // namespace ckernel::sfpu
#endif
