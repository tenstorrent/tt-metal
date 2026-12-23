// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"

namespace llk::sfpu {

/// Fill: every element of the region is set to one value.
class Fill : public Operation {
private:
    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    template <::DataFormat format>
    using vector_type = std::conditional_t<format == ::DataFormat::UInt16, sfpi::vUInt, sfpi::vInt>;

    // UInt16 is stored as 16 bits; Int32 and UInt32 share the 32-bit store.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16 ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    }

    template <::DataFormat format>
    static vector_type<format> int_value(const std::uint32_t value) {
        if constexpr (format == ::DataFormat::UInt16) {
            return static_cast<std::uint16_t>(value & 0xFFFF);
        } else {
            return value;
        }
    }

    // A vector is one store, so the walk is unrolled over the faces as well: the loop branch would show.
    static constexpr EltwiseOptions::Struct UNROLLED = EltwiseOptions().unroll_faces(ckernel::MAX_NUM_FACES).create();

public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::sfpu::fill_init();
    }

    /**
     * @brief output = value, over shape.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output tile to fill
     * @tparam padding: Whether the call may write lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile to fill
     * @param value: The value to fill with
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const float value) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        // Loaded once per call; every store advances Dest by one vector.
        const sfpi::vFloat fill = value;
        eltwise<shape, padding, UNROLLED>(
            output, [&](const DestRegister& out) __attribute__((always_inline)) { out = fill; });
    }

    /**
     * @brief output = the float whose bits are value_bits, over shape.
     *
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output tile to fill
     * @tparam padding: Whether the call may write lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile to fill
     * @param value_bits: The fp32 bits of the value to fill with
     */
    template <ckernel::DstSync sync, ckernel::TensorShape shape, PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute_bitcast(const std::uint32_t output, const std::uint32_t value_bits) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        // Loaded once per call; every store advances Dest by one vector.
        const sfpi::vFloat fill = ckernel::sfpu::Converter::as_float(value_bits);
        eltwise<shape, padding, UNROLLED>(
            output, [&](const DestRegister& out) __attribute__((always_inline)) { out = fill; });
    }

    /**
     * @brief output = value as an integer of format, over shape.
     *
     * @tparam format: Format Dest holds: Int32, UInt32 or UInt16 (the low 16 bits of value)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output tile to fill
     * @tparam padding: Whether the call may write lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile to fill
     * @param value: The value to fill with
     */
    template <
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute_int(const std::uint32_t output, const std::uint32_t value) {
        static_assert(is_integral(format), "Fill: integer format must be Int32, UInt32 or UInt16");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        // Loaded once per call; every store advances Dest by one vector.
        const vector_type<format> fill = int_value<format>(value);

        eltwise<shape, padding, UNROLLED>(
            output, [&](const DestRegister& out) __attribute__((always_inline)) { out.mode<layout(format)>() = fill; });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
