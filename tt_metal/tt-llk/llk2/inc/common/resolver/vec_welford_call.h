// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_welford's modifiers and what its calls hand the Resolver (resolver/vec_welford.h). Arch-independent, next to
// vec_function.h (a file of its own so the vec family's shared files stay small).

#include "resolver/vec_function.h"

namespace llk
{

struct vec_welford_modifiers
{
    // Fold into the statistics already in stats (true), or start from zero (false: 1.0's welford_init, the first
    // call of a row).
    bool accumulate = true;
};

// The step (Welford or WelfordFinalize), its modifiers, and whether the reciprocals come from a table in L1.
struct vec_welford_call
{
    VecFunction function       = VecFunction::Welford;
    vec_welford_modifiers mods = {};
    bool table                 = false;
};

} // namespace llk
