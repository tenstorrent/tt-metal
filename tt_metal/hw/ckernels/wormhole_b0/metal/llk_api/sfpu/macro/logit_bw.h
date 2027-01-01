// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

class LogitBw : public Operation {
private:
    // A BF16 word as Dest holds it: exponent in bits 7:0.
    static constexpr std::uint32_t dest_bf16_exponent = 0x00ff;

    static constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();
    static constexpr float positive_infinity = std::numeric_limits<float>::infinity();

    // One row per loop iteration; the face loop stays rolled.
    static constexpr EltwiseOptions::Struct options = EltwiseOptions().unroll_vectors(0).create();

    // Architecture: Wormhole forms 1 / q in software, Blackhole refines its approximate reciprocal. Each keeps the
    // read-only constants its row has registers for in Constants, loaded once per tile.

    // 1 / q for q = 2^e * m, m in [1, 2): y ~ 1 / m is the quadratic seed_c - seed_b * m + seed_a * m^2, refined by two
    // Newton steps, times 2^-e.
    static constexpr float seed_a = 0.323232501745224f;
    static constexpr float seed_b = 1.4545459747314453f;
    static constexpr float seed_c = 2.1212124824523926f;
    // From 2^126 the reciprocal is below the smallest normal: 0.
    static constexpr float reciprocal_zero_from = 8.507059173023462e+37f;

    /// Wormhole: the quadratic's coefficients. The row has no register left for a fourth constant.
    struct Constants {
        sfpi::vFloat a;
        sfpi::vFloat b;
        sfpi::vFloat c;
    };

    [[gnu::always_inline]] static Constants constants() { return {seed_a, seed_b, seed_c}; }

    /// Wormhole: 1 / q, with q's sign.
    [[gnu::always_inline]] static sfpi::vFloat reciprocal(const sfpi::vFloat q, const Constants& k) {
        using sfpi::vFloat;
        const vFloat negative_mantissa = sfpi::copyman(vFloat(-1.0f), q);
        vFloat y = k.b + k.a * negative_mantissa;
        const sfpi::vUInt scale_bits = ~sfpi::as<sfpi::vUInt>(q);
        y = k.c + y * negative_mantissa;
        // 2^-e: q's exponent field complemented, halved.
        vFloat scale = sfpi::setman(sfpi::as<vFloat>(scale_bits), 0);
        vFloat t = 1.0f + negative_mantissa * y;
        scale = scale * 0.5f;
        y = y + y * t;
        t = 1.0f + negative_mantissa * y;
        y = y + y * t;
        vFloat r = sfpi::copysgn(y * scale, q);
        v_if(sfpi::setsgn(q, 0) >= reciprocal_zero_from) { r = 0.0f; }
        v_endif;
        return r;
    }

    /// Wormhole: no register is left for it, so the row loads it.
    [[gnu::always_inline]] static sfpi::vFloat infinity(const Constants&) { return sfpi::sFloat16b(positive_infinity); }

    /// Wormhole: no register is left for it, so the row loads it.
    [[gnu::always_inline]] static sfpi::vUInt exponent_mask(const Constants&) { return dest_bf16_exponent; }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief output = grad * logit'(input) = grad / (input - input^2), rounded to BF16 (ties away from zero), over
     *        shape, in a BF16 Dest: NaN where input is outside [0, 1] or is infinite or NaN, and at input 0 or 1 the
     *        infinity of grad's sign, or NaN for a zero grad. Any of the three tiles may be the same tile.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output, input and grad tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile of x
     * @param grad: Dest tile of the incoming gradient
     * @note Call @ref init before this function.
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t grad) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::LogitBw::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        assert_dest_index_valid<sync>(grad);
        SAN_HOOK(unsupported());

        // Loaded once per tile: the row only reads them.
        const Constants k = constants();

        eltwise_binary<shape, padding, options>(
            output,
            input,
            grad,
            [k](const DestRegister& out, const DestRegister& x_in, const DestRegister& grad_in)
                __attribute__((always_inline)) {
                    using sfpi::vFloat;
                    vFloat factor;
                    {
                        const vFloat x = x_in;
                        factor = reciprocal(-x * x + x, k);
                    }
                    vFloat dy = grad_in;
                    // A NaN grad becomes the positive NaN, so no result reaches L1 as -inf.
                    v_if(sfpi::is_nan(dy)) { dy = quiet_nan; }
                    v_endif;
                    vFloat result = sfpi::convert<sfpi::vFloat16b>(dy * factor, sfpi::RoundMode::Nearest);
                    {
                        // x is read again rather than kept in a register.
                        const vFloat x = x_in;
                        const vFloat q = -x * x + x;
                        v_if(q < 0.0f) { result = quiet_nan; }
                        v_endif;
                        v_if(sfpi::setsgn(q, 0) == 0.0f) {
                            result = sfpi::copysgn(infinity(k), dy);
                            v_if(sfpi::setsgn(dy, 0) == 0.0f) { result = quiet_nan; }
                            v_endif;
                        }
                        v_endif;
                    }
                    // x is infinite or NaN: tested on its raw Dest bits.
                    const sfpi::vUInt raw = x_in.mode<sfpi::DataLayout::U16>();
                    v_if((raw & exponent_mask(k)) == dest_bf16_exponent) { result = quiet_nan; }
                    v_endif;
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out = result;
                });
    }

    /// @brief No-op: LogitBw leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
