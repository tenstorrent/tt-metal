// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel_defs.h"
#include "ckernel_sfpu_is_fp16_zero.h"
#include "ckernel_sfpu_mask.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/// Value @ref Mask writes where the mask is zero.
enum class MaskFill {
    Zero,         ///< 0
    FloatPosInf,  ///< +inf
};

/// Mask: an element whose mask element is zero is replaced by a fill value; the others are left as they are.
class Mask : public Operation {
private:
    static constexpr bool is_integral(::DataFormat format) { return format == ::DataFormat::Int32; }

    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float16_b || format == ::DataFormat::Float16;
    }

    // The store advances Dest whatever the lane flags are, so the data tile is never loaded.
    template <::DataFormat format, ckernel::TensorShape shape, PaddingAgnostic padding, typename Fill>
    [[gnu::always_inline]] static void walk(const std::uint32_t data, const std::uint32_t mask, const Fill& fill) {
        // A vector is three instructions, so the walk is unrolled over the faces as well: the loop branch would show.
        eltwise_unary<shape, padding, EltwiseOptions().unroll_faces(ckernel::MAX_NUM_FACES).create()>(
            data, mask, [&](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                if constexpr (is_integral(format)) {
                    const sfpi::vInt m = in;
                    v_if(m == 0) { out = fill; }
                    v_endif;
                } else {
                    const sfpi::vFloat m = in;
                    v_if(ckernel::sfpu::_sfpu_is_fp16_zero_(m)) { out = fill; }
                    v_endif;
                }
            });
    }

public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::mask_init();
    }

    /**
     * @brief data = mask == 0 ? fill : data, over shape, in place.
     *
     * @tparam fill: Value written where the mask is zero
     * @tparam format: Format of the data and the mask: Float16_b, Float16 or Int32
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the data and mask tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param data: Dest tile that is masked
     * @param mask: Dest tile holding the mask
     */
    template <
        MaskFill fill,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t data, const std::uint32_t mask) {
        static_assert(is_integral(format) || is_floating(format), "Mask: format must be Float16_b, Float16 or Int32");
        static_assert(fill == MaskFill::Zero || is_floating(format), "Mask: FloatPosInf needs a floating-point format");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(data);
        assert_dest_index_valid<sync>(mask);
        assert_distinct(data, mask);
        SAN_HOOK(unsupported());

        if constexpr (fill == MaskFill::FloatPosInf) {
            // Loaded once per call and held across the walk.
            const sfpi::vFloat pos_inf = std::numeric_limits<float>::infinity();
            walk<format, shape, padding>(data, mask, pos_inf);
        } else {
            walk<format, shape, padding>(data, mask, 0.0f);
        }
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
