// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy (math half): the base's name for copy's math, kept for code written against the base. See copy.h.

#include <cstdint>

#include "llk_lib/copy.h"

namespace llk::llk_lib
{

template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void datacopy(const Counts& counts, const std::uint32_t row)
{
    copy<On, Pl>(counts, row);
}

} // namespace llk::llk_lib
