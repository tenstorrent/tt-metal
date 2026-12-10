// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "device/aten_sort_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_sort {

// The arguments a Python caller passed with another Python type than the contract of aten_sort.py requires (dim and k
// an int, not a bool; the flags a bool), each as the repr its refusal names. A C++ caller's arguments are typed: it
// passes none.
struct WrongTypeArguments {
    std::optional<std::string> dim;
    std::optional<std::string> descending;
    std::optional<std::string> largest;
    std::optional<std::string> sorted;
    std::optional<std::string> k;
};

inline bool has_wrong_type(const WrongTypeArguments& wrong) {
    return wrong.dim.has_value() || wrong.descending.has_value() || wrong.largest.has_value() ||
           wrong.sorted.has_value() || wrong.k.has_value();
}

// The contract checks of aten_sort.py from the mode on, in their order: std::invalid_argument (Python ValueError) for
// a malformed call, an argument of `wrong` where the Python checks its type, UnsupportedAxisValue for layout != TILE.
// (The check that x is a ttnn.Tensor is the binding's: it comes right after the mode's.) Returns the attributes the
// call resolves to.
AtenSortParams check_call(
    const Tensor& x,
    const std::string& mode,
    int32_t dim,
    std::optional<int64_t> k,
    bool descending,
    bool largest,
    bool sorted,
    const std::optional<MemoryConfig>& memory_config,
    const WrongTypeArguments& wrong);

}  // namespace ttnn::operations::aten_sort
