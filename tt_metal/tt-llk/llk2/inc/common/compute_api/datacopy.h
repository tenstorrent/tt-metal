// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy(src, dst): the base's name for the plain copy, kept for code written against the base:
// datacopy<datacopy_modifiers{.straight = s}>(src, dst) is copy<copy_modifiers{.straight = s}>(src, dst).
// New code calls copy (compute_api/copy.h).

#include "compute_api/copy.h"
#include "llk_lib/datacopy.h"
#include "resolver/datacopy.h"

namespace llk
{

template <datacopy_modifiers M = datacopy_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto datacopy(const Tensor<SS, RS>& src, const Tensor<SD, RD>& dst)
{
    return copy<as_copy_modifiers(M)>(src, dst);
}

} // namespace llk
