// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "llk_defs.h"

namespace ckernel {

inline constexpr std::uint32_t llk_size_mode_min_cbs = 36;
inline constexpr std::uint32_t llk_size_mode_gdn_cbs = 32;

/**
 * @brief Whether an entry of a format array holds the given DataFormat.
 */
template <typename T>
constexpr bool llk_format_is(const T format, const DataFormat expected) {
    return format == static_cast<T>(expected);
}

/**
 * @brief Number of CBs of the kernel that have a configured (not Invalid) format.
 */
template <std::size_t n, typename T>
constexpr std::uint32_t llk_configured_cbs(const T (&formats)[n]) {
    std::uint32_t count = 0;
    for (std::size_t i = 0; i < n; i++) {
        count += !llk_format_is(formats[i], DataFormat::Invalid);
    }
    return count;
}

/**
 * @brief Whether the kernel has 32 configured CBs and runs at HiFi4 with a 32-bit DEST (the chunk gated delta rule kernels).
 */
template <std::size_t n, typename T>
constexpr bool llk_32cb_hifi4_fp32(const T (&formats)[n], const MathFidelity fidelity, const bool fp32_dest) {
    return llk_configured_cbs(formats) == llk_size_mode_gdn_cbs && fidelity == MathFidelity::HiFi4 && fp32_dest;
}

}  // namespace ckernel

namespace ckernel {

/**
 * @brief Whether a format array entry is Int32 or UInt32.
 */
template <typename T>
constexpr bool llk_int32_format(const T format) {
    return llk_format_is(format, DataFormat::Int32) || llk_format_is(format, DataFormat::UInt32);
}

/**
 * @brief Whether any CB of the kernel holds Int32 or UInt32 data.
 */
template <std::size_t n, typename T>
constexpr bool llk_int32_cbs(const T (&formats)[n]) {
    for (std::size_t i = 0; i < n; i++) {
        if (llk_int32_format(formats[i])) {
            return true;
        }
    }
    return false;
}

}  // namespace ckernel

namespace ckernel {

/**
 * @brief Whether any CB of the kernel holds integer data: Int32, UInt32, UInt16, UInt8 or Int8.
 */
template <std::size_t n, typename T>
constexpr bool llk_int_cbs(const T (&formats)[n]) {
    for (std::size_t i = 0; i < n; i++) {
        if (llk_int32_format(formats[i]) || llk_format_is(formats[i], DataFormat::UInt16) ||
            llk_format_is(formats[i], DataFormat::UInt8) || llk_format_is(formats[i], DataFormat::Int8)) {
            return true;
        }
    }
    return false;
}

}  // namespace ckernel
