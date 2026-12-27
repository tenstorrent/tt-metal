// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Store a separate BF16 remainder for each normalized column and each
// routed activation. On B1 the low buffer changes role with the high one.
#ifdef ROUTE_UNION
constexpr uint32_t expert_low_down = 57;
#else
constexpr uint32_t expert_low_down = 60;
#endif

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
        sfpi::vFloat weight = sfpi::max(n - 128.f, 0.f) * (1.f / 32768.f);
        v_if(n >= 12032.f) { weight = (n + 128.f) * (1.f / 16384.f); }
        v_endif;
        v_if(n >= 23936.f) { weight = (n - 11904.f) * (1.f / 8192.f); }
        v_endif;
        v_if(n >= 32768.f) { weight = (n - 16512.f) * (1.f / 65536.f); }
        v_endif;
#else
        sfpi::vFloat weight = sfpi::max(raw - 8396672.f, 0.f) * (1.f / 8192.f);
#ifdef ROUTE_FINE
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

template <uint32_t high>
inline void emit_pair() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_router_input, (active_iterations), 0, active_rows));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(56, 1);
    cb_reserve_back(high, 1);
    pack_reconfig_data_format(high);
    pack_tile(1, 56);
    pack_tile(0, high);
    cb_push_back(56, 1);
    cb_push_back(high, 1);
    tile_regs_release();
}
