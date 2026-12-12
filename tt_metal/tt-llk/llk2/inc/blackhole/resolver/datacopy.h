// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy: the base's name for the plain copy, kept for code written against the base. The rules are copy's
// (resolver/copy.h); datacopy_modifiers{.straight} is copy_modifiers{.straight}.

#include "resolver/copy.h"

namespace llk
{

constexpr copy_modifiers as_copy_modifiers(const datacopy_modifiers& m)
{
    copy_modifiers c {};
    c.straight = m.straight;
    return c;
}

constexpr bool datacopy_straight(const Spec& in0, const datacopy_modifiers& m, const KernelSettings& k)
{
    return copy_straight(in0, as_copy_modifiers(m), k);
}

constexpr Accepts datacopy_accepts(const Spec& in0, const Spec& in1, const datacopy_modifiers& m, const KernelSettings& k)
{
    return copy_accepts(in0, in1, as_copy_modifiers(m), k);
}

constexpr OpConfig datacopy_options(const Spec& in0, const Spec& in1, const datacopy_modifiers& m, const KernelSettings& k)
{
    return copy_options(in0, in1, as_copy_modifiers(m), k);
}

constexpr Plan datacopy_plan(const Spec& in0, const Spec& in1, const datacopy_modifiers& m, const OpConfig& c, const Work& w)
{
    return copy_plan(in0, in1, as_copy_modifiers(m), c, w);
}

inline constexpr OpApi<datacopy_modifiers> datacopy_op {&datacopy_accepts, &datacopy_options, &copy_work, &datacopy_plan};

} // namespace llk
