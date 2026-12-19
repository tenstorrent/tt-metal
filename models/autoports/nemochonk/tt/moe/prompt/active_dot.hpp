// SPDX-License-Identifier: Apache-2.0
#pragma once

// Keep the full circular-buffer strides and destination tile spacing.
// Select 16x32 or 32x32 geometry only at boundaries between complete
// high+low products. Both modes consume the original 32x32 weights.
namespace active_dot {
template <uint32_t rows>
inline void configure() {
    static_assert(rows == 16 || rows == 32);
    ckernel::tensix_sync();
#ifdef TRISC_UNPACK
    // SrcB is the BF16 activation. This is a full physical page.
    // Like _llk_unpack_AB_matmul_init_ for whole faces, use the
    // transient X limit to request just two or all four. No face
    // stepping, Z increment or change to page descriptors or stride.
    TTI_SETADCXX(p_setadc::UNP_B, rows * 32 - 1, 0);
#else
    static_assert(MM_THROTTLE == 0);
    llk_math_matmul_init_impl<dual_math::fidelity<2>>(rows, 32, 32, 32, false, 1, 1, 1);
    // Exactly dual_math::init<2>'s non-row MOP. The shape change
    // reinstalls standard phase 1, so restore phase 2 on every switch.
    ckernel::addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 2, .clr = 0},
    }
        .set(ckernel::ADDR_MOD_5);
#endif
}

struct Stream {
    uint32_t mask;
    bool top = false;
    inline void next(uint32_t g) {
        if (g && g % 16 == 0) {
            mask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
        }
        const bool half = mask & (1u << (g % 16));
        if (half != top) {
            if (half) {
                configure<16>();
            } else {
                configure<32>();
            }
            top = half;
        }
    }
    inline void reset() {
        if (top) {
            configure<32>();
        }
    }
};
}  // namespace active_dot
