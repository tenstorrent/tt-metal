// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_rsqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace ckernel::sfpu {

// Calculate: result = rsqrt(x * INPUT_SCALE + param0)
// param0 and INPUT_SCALE are the bit representations of floats
// This is useful for operations like RMSNorm: rsqrt(variance + epsilon)
// typed_bf16_store preserves the explicit BF16 destination-store mode used by
// fused normalization callers. Assigning the converted value back to vFloat
// instead retains the default source-format store selected by the SrcB format.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool fp32_dest_acc_en,
    bool FAST_APPROX,
    bool typed_bf16_store = false,
    uint32_t INPUT_SCALE = 0x3f800000u>
inline void calculate_add_rsqrt(uint32_t param0) {
    if constexpr (ITERATIONS <= 0) {
        return;
    }

    if constexpr (APPROXIMATION_MODE && FAST_APPROX && INPUT_SCALE == 0x3f800000u) {
#ifndef DISABLE_SFPLOADMACRO
        // Hoist addend into LREG7
        TT_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, param0 & 0xFFFFu);
        TT_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, (param0 >> 16) & 0xFFFFu);

        // Preload row 0: L2 = dst[0] + L7, then L6 = +inf. In this order the SFPLOADI fills the SFPADD's latency slot
        // before the SFPSHFT that opens the first row reads L2.
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG2, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x7f80);

        constexpr auto store_mod =
            (!fp32_dest_acc_en && typed_bf16_store) ? InstrModLoadStore::FP16B : InstrModLoadStore::DEFAULT;

        auto store = [] {
            TTI_SFPSTORE(p_sfpu::LREG0, store_mod, ADDR_MOD_6, 0);
        };

        auto emit_row = [](auto x_cur_c, auto x_next_c, auto has_preload_c) {
            constexpr int x_cur = decltype(x_cur_c)::value;
            constexpr int x_next = decltype(x_next_c)::value;
            constexpr bool has_preload = decltype(has_preload_c)::value;

            if constexpr (has_preload) {
                TTI_SFPLOAD(x_next, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
                TTI_SFPADD(p_sfpu::LCONST_1, x_next, p_sfpu::LREG7, x_next, 0);
            }
            TTI_SFPSHFT(0xFFF, x_cur, p_sfpu::LREG0, 5);
            TTI_SFPIADD(0, p_sfpu::LREG12, p_sfpu::LREG0, 6);
            TTI_SFPMUL(p_sfpu::LREG0, x_cur, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPMOV(0, x_cur, p_sfpu::LREG4, 2);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG13, p_sfpu::LREG3, 1);
            TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG4, 6);
            TTI_SFPSETCC(0, p_sfpu::LREG4, 0, 2);
            TTI_SFPSHFT(1, x_cur, x_cur, 7);
            TTI_SFPSETCC(0, x_cur, 0, 2);
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
            TTI_SFPCOMPC(0, 0, 0, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            if constexpr (!fp32_dest_acc_en) {
                TTI_SFP_STOCH_RND(
                    sfpi::SFPSTOCHRND_RND_EVEN,
                    0,
                    p_sfpu::LCONST_0,
                    p_sfpu::LREG0,
                    p_sfpu::LREG0,
                    sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
            }
        };

        constexpr int TAIL_LEN = fp32_dest_acc_en ? 0 : 1;
        constexpr int HEAD_LEN = 16;
        static_assert(
            HEAD_LEN <= static_cast<int>(ckernel::math::replay_buf_offset),
            "the recorded row must stay inside the SFPU's replay slots");

        if constexpr (ITERATIONS == 1) {
            emit_row(
                std::integral_constant<int, p_sfpu::LREG2>{},
                std::integral_constant<int, p_sfpu::LREG5>{},
                std::false_type{});
            store();
        } else if constexpr (ITERATIONS == 2) {
            emit_row(
                std::integral_constant<int, p_sfpu::LREG2>{},
                std::integral_constant<int, p_sfpu::LREG5>{},
                std::true_type{});
            store();
            emit_row(
                std::integral_constant<int, p_sfpu::LREG5>{},
                std::integral_constant<int, p_sfpu::LREG2>{},
                std::false_type{});
            store();
        } else {
            load_replay_buf<ExecBool::Exec>(0, HEAD_LEN, [&] {
                emit_row(
                    std::integral_constant<int, p_sfpu::LREG2>{},
                    std::integral_constant<int, p_sfpu::LREG5>{},
                    std::true_type{});
                if constexpr (TAIL_LEN == 0) {
                    store();
                }
            });
            if constexpr (TAIL_LEN == 1) {
                store();
            }

            // Rows alternate between LREG2 and LREG5. One of the two bodies fills the SFPU's replay slots, so the odd
            // rows are issued inline.
            auto odd_row = [&] {
                emit_row(
                    std::integral_constant<int, p_sfpu::LREG5>{},
                    std::integral_constant<int, p_sfpu::LREG2>{},
                    std::true_type{});
                store();
            };
            odd_row();

#pragma GCC unroll 8
            for (int d = 2; d < ITERATIONS - 1; d++) {
                if ((d & 1) == 0) {
                    TTI_REPLAY(0, HEAD_LEN, 0, 0);
                    if constexpr (TAIL_LEN == 1) {
                        store();
                    }
                } else {
                    odd_row();
                }
            }

            if constexpr (((ITERATIONS - 1) & 1) == 0) {
                emit_row(
                    std::integral_constant<int, p_sfpu::LREG2>{},
                    std::integral_constant<int, p_sfpu::LREG5>{},
                    std::false_type{});
            } else {
                emit_row(
                    std::integral_constant<int, p_sfpu::LREG5>{},
                    std::integral_constant<int, p_sfpu::LREG2>{},
                    std::false_type{});
            }
            store();
        }
#else
        // Fallback for simulation / macro-disabled builds
        const sfpi::vFloat addend = Converter::as_float(param0);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat x_plus_addend = x + addend;
            sfpi::vFloat y = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(x_plus_addend);
            if constexpr (!fp32_dest_acc_en && typed_bf16_store) {
                sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(y, RoundMode::Nearest);
            } else {
                if constexpr (!fp32_dest_acc_en) {
                    y = sfpi::convert<sfpi::vFloat16b>(y, RoundMode::Nearest);
                }
                sfpi::dst_reg[0] = y;
            }
            sfpi::dst_reg++;
        }
#endif
    } else if constexpr (!APPROXIMATION_MODE && !FAST_APPROX && fp32_dest_acc_en && INPUT_SCALE == 0x3f800000u) {
        // Hoist addend and +inf outside the 8-row loop (LV-02).
        _sfpu_load_imm32_(p_sfpu::LREG7, param0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x7f80);

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            const int load_dest_offset = (d > 0) ? 2 : 0;
            // 1. Load dst into LREG0
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, load_dest_offset);
            // 2. x = dst + addend (LREG7 holds hoisted addend)
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG0, 0);

            // 3. Shadow of Step 2 (SFPMAD.md:106 guard before SFPSHFT, pipelined store of row d-1)
            if (d > 0) {
                TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
            } else {
                TTI_SFPNOP;
            }

            // 4. logical right shift x >> 1 -> LREG1 (i)
            TTI_SFPSHFT((-1) & 0xFFF, p_sfpu::LREG0, p_sfpu::LREG1, 5);
            // 5. y0 = Prgm0 - i -> LREG1 (LREG12 is Prgm0)
            TTI_SFPIADD(0, p_sfpu::LREG12, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);

            // 6. xy = x * y0 -> LREG2 (late write)
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            // 7. negative_y = -y0 -> LREG3 (fills Step 6 shadow)
            TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPMOV_MOD1_COMPSIGN);

            // 8. c = -y0 * xy -> LREG2 (late write)
            TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            // 9. LREG4 = x (plain copy preserving sign bit, fills Step 8 shadow)
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);

            // 10. Prgm2 + c -> LREG3 (late write, LREG14 is Prgm2)
            TTI_SFPADD(p_sfpu::LREG14, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, 0);
            // 11. LREG4 = +inf - x (fills Step 10 shadow, LREG6 holds hoisted +inf 0x7f80)
            TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG4, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);

            // 12. poly = c * (Prgm2 + c) + Prgm1 -> LREG2 (late write, LREG13 is Prgm1)
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG13, p_sfpu::LREG2, 0);
            // 13. LREG5 = x << 1 (bits_no_sign, fills Step 12 shadow)
            TTI_SFPSHFT(1, p_sfpu::LREG0, p_sfpu::LREG5, 7);

            // 14. y = y0 * poly -> LREG1 (late write)
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
            // 15. save outer CC (fills Step 14 shadow)
            TTI_SFPPUSHC(0, 0, 0, 0);

            // 16. xy = x * y using refined y -> LREG2 (late write)
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            // 17. negative_y = -y using refined y -> LREG3 (fills Step 16 shadow)
            TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPMOV_MOD1_COMPSIGN);

            // 18. one_minus_xyy = 1.0f + (-y) * xy -> LREG2 (late write)
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG2, 0);
            // 19. half_y = addexp(y, -1) using REFINED y -> LREG3 (fills Step 18 shadow)
            TTI_SFPDIVP2((-1) & 0xFFF, p_sfpu::LREG1, p_sfpu::LREG3, 1);

            // 20. inf - x != 0
            TTI_SFPSETCC(0, p_sfpu::LREG4, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
            // 21. && bits_no_sign != 0
            TTI_SFPSETCC(0, p_sfpu::LREG5, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);

            // 22. y = one_minus_xyy * half_y + y -> LREG1 (late write)
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LREG1, 0);
            // 23. save inner CC (fills Step 22 shadow)
            TTI_SFPPUSHC(0, 0, 0, 0);

            // 24. x < 0.0f
            TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
            // 25. quiet_NaN -> LREG1 (under inner CC)
            TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x7fc0);

            // 26. pop inner CC
            TTI_SFPPOPC(0, 0, 0, 0);
            // 27. invert to x == +inf || x == +/-0
            TTI_SFPCOMPC(0, 0, 0, 0);

            // 28. y = inf - x -> LREG1 (under inverted CC)
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);
            // 29. restore outer CC
            TTI_SFPPOPC(0, 0, 0, 0);
        }
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    } else {
        // The loop is fully unrolled, so anything left inside it is re-materialized once per row. The
        // addend is the costliest: it is a run-time argument, so it takes a half-word pair rather than
        // the single SFPLOADI a literal does.
        const sfpi::vFloat addend = Converter::as_float(param0);
        // Unassigned, and unread, at the default scale, where there is no multiply.
        sfpi::vFloat input_scale;
        if constexpr (INPUT_SCALE != 0x3f800000u) {
            input_scale = Converter::as_float(INPUT_SCALE);
        }
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat x_plus_addend;
            if constexpr (INPUT_SCALE == 0x3f800000u) {
                x_plus_addend = x + addend;
            } else {
                x_plus_addend = x * input_scale + addend;
            }

            // Use the rsqrt body function (RECIPROCAL=true for rsqrt)
            sfpi::vFloat y = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(x_plus_addend);

            if constexpr (!fp32_dest_acc_en && typed_bf16_store) {
                sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(y, RoundMode::Nearest);
            } else {
                if constexpr (!fp32_dest_acc_en) {
                    y = sfpi::convert<sfpi::vFloat16b>(y, RoundMode::Nearest);
                }
                sfpi::dst_reg[0] = y;
            }
            sfpi::dst_reg++;
        }
    }
}

// Initialize for add + rsqrt operation (just initializes rsqrt constants)
template <bool APPROXIMATION_MODE>
inline void init_add_rsqrt() {
    sqrt_init<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu
