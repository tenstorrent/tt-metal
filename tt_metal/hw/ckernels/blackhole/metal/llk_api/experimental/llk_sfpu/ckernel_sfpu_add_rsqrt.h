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

        // Preload row 0: L2 = dst[0], L6 = +inf (filling SFPLOAD latency), L2 = L2 + L7
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x7f80);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG2, 0);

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

            load_replay_buf<ExecBool::Exec>(16, HEAD_LEN, [&] {
                emit_row(
                    std::integral_constant<int, p_sfpu::LREG5>{},
                    std::integral_constant<int, p_sfpu::LREG2>{},
                    std::true_type{});
                if constexpr (TAIL_LEN == 0) {
                    store();
                }
            });
            if constexpr (TAIL_LEN == 1) {
                store();
            }

#pragma GCC unroll 8
            for (int d = 2; d < ITERATIONS - 1; d++) {
                if ((d & 1) == 0) {
                    TTI_REPLAY(0, HEAD_LEN, 0, 0);
                } else {
                    TTI_REPLAY(16, HEAD_LEN, 0, 0);
                }
                if constexpr (TAIL_LEN == 1) {
                    store();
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
    } else {
        const sfpi::vFloat addend = Converter::as_float(param0);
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
