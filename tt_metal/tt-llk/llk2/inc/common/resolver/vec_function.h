// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The SFPU functions a MathPlan can name, as data. The vec items add their functions here; the base has none.

#include <cstdint>

namespace llk
{

enum class VecFunction : std::uint16_t
{
    None,
};

enum class VecForm : std::uint8_t
{
    Exact,
    Fast,
    Polynomial
};

enum class VecRegion : std::uint8_t
{
    All,
    LeftFaces,
    LeftFacesEvenColumns
};

} // namespace llk
