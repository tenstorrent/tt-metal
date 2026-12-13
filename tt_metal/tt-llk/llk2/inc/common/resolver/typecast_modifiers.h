// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_typecast's modifiers: the format the Dest tensor's datums are converted to, and the thread whose SFPU does it.
// Arch-independent; the arch's Resolver (resolver/vec_typecast.h) says which format pairs it converts.
// (Own file, not resolver/modifiers.h: a deviation of place only, as vec_modifiers.)

#include "tensor/tensor.h"

namespace llk
{

struct typecast_modifiers
{
    DataFormat to = DataFormat::Invalid; // the result's format
    Thread thread = Thread::Math;        // the thread that drives the SFPU: Math or Pack
    // Compile-time configured state (spec A1, scope form): the calling thread still holds this call's
    // configuration (an llk::prepare_* or an earlier call of the same plan, nothing configuring the unit since).
    bool kept = false;
};

} // namespace llk
