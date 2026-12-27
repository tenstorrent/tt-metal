// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int bands>
inline void unpack_route_weight() {
#pragma GCC unroll 2
    for (int i = 0; i < bands; ++i) {
        const sfpi::vFloat u = sfpi::dst_reg[0];
        const sfpi::vUInt code = sfpi::as<sfpi::vUInt>(u) >> 16;
        // Offset 8064 puts a shared weight of one at code 0x3f80.
        // Unassigned rows use code 0 and also decode to zero.
        const sfpi::vFloat raw = sfpi::as<sfpi::vFloat>(code | 0x4b000000u);
#if ROUTE_FINE == 2
        const sfpi::vFloat n = raw - 8388608.f;
        sfpi::vFloat weight = sfpi::max(n - 1792.f, 0.f) * (1.f / 32768.f);
        v_if(n >= 9985.f) { weight = (n + 6399.f) * (1.f / 65536.f); }
        v_endif;
        v_if(n >= 12032.f) { weight = (n + 128.f) * (1.f / 16384.f); }
        v_endif;
        v_if(n >= 23936.f) { weight = (n - 11904.f) * (1.f / 8192.f); }
        v_endif;
        v_if(n >= 32768.f) { weight = (n - 16512.f) * (1.f / 65536.f); }
        v_endif;
#else
        sfpi::vFloat weight = sfpi::max(raw - 8396672.f, 0.f) * (1.f / 8192.f);
#ifdef ROUTE_FINE
        v_if(raw < 8396672.f) { weight = sfpi::max(raw - 8390656.f, 0.f) * (1.f / 32768.f); }
        v_endif;
        // Sign is part of the code. raw represents 2^23 + code.
        v_if(raw >= 8421376.f) { weight = (raw - 8421504.f) * (1.f / 32768.f); }
        v_endif;
#endif
#endif
        sfpi::dst_reg[0] = weight;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

inline void unpack_gate() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, unpack_route_weight, (active_iterations), 1, VectorMode::C));
}
