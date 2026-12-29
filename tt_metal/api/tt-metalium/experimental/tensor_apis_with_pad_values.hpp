// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

namespace tt::tt_metal {

// ======================================================================================
//                    Tensor APIs with explicit pad values
// ======================================================================================
//
// Runtime Tensor API offers a variety of ways to change/create the padding of an
// existing Tensor. The value of the padded value can be specified using this set of
// experimental APIs.
//
// These functions are in the experimental stage as specifying padding value is a
// questionable endeavor to begin with; access to these values should be treated as
// undefined behavior and usage of these functions should be avoided.
//
// T is the logical encode / pad element type.
// Explicit instantiations: float, bfloat16, int32_t, uint32_t, uint16_t, uint8_t, int8_t.

/**
 * Converts a float to the element type T without undefined behavior for values T can't hold.
 * An integer T takes the value truncated toward zero and saturated to the range of T, and NaN gives 0, so the result
 * is the same on every host (as for the pad values of the device pad factories). Any other T takes static_cast<T>.
 */
template <typename T>
T saturating_cast(float value) {
    if constexpr (std::is_integral_v<T>) {
        using limits = std::numeric_limits<T>;
        if (std::isnan(value)) {
            return 0;
        }
        if (value <= static_cast<float>(limits::min())) {
            return limits::min();
        }
        return value >= static_cast<float>(limits::max()) ? limits::max() : static_cast<T>(value);
    } else {
        return static_cast<T>(value);
    }
}

/**
 * Same as HostTensor::from_span, but the padded values are filled with **pad_value**.
 */
template <typename T>
HostTensor host_tensor_from_span_with_pad_value(std::span<const T> buffer, TensorSpec spec, T pad_value);

/**
 * Same as HostTensor::from_vector, but the padded values are filled with **pad_value**.
 */
template <typename T>
HostTensor host_tensor_from_vector_with_pad_value(const std::vector<T>& buffer, TensorSpec spec, T pad_value);

/**
 * Same as HostTensor::from_vector, but the padded values are filled with **pad_value**.
 */
template <typename T>
// NOLINTNEXTLINE(performance-unnecessary-value-param) -- Preserve the by-value factory API and caller move semantics.
HostTensor host_tensor_from_vector_with_pad_value(std::vector<T>&& buffer, TensorSpec spec, T pad_value);

/**
 * Same as to_tensor_spec, but the padded values are filled with **pad_value**.
 */
template <typename T>
HostTensor host_tensor_to_tensor_spec_with_pad_value(
    const HostTensor& tensor, const TensorSpec& dest_spec, T pad_value);

}  // namespace tt::tt_metal
