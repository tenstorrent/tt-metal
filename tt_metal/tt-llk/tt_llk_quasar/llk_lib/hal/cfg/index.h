// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

namespace hal::cfg
{

/**
 * @brief A table index carried as a type, so passing it by value keeps it a constant expression.
 *
 * `forEach` on a register table passes one per index; `cfg::Unpacker[I]` and `cfg::Packer[I]` with it select
 * the engine-specific entry instead of the common subset.
 */
template <std::uint32_t Value>
using CompileTimeIndex = std::integral_constant<std::uint32_t, Value>;

} // namespace hal::cfg
