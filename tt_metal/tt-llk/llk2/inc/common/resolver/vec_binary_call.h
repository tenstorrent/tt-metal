// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The two-operand SFPU calls (vec_add, vec_sub, vec_mul, vec_max of two Dest tensors) as data: which operation,
// and its modifiers. Arch-independent: the arch's Resolver (resolver/vec_binary.h) says what it accepts and puts
// the operation in the MathPlan (binary, broadcast, round_nearest_even); the arch's llk-lib runs it
// (llk_lib/vec_binary.h).
//
// vec_binary_modifiers lives here, not in resolver/modifiers.h, as vec_modifiers does (resolver/vec_function.h): the
// family is one file to extend.

#include <cstdint>

#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "tensor/tensor.h"

namespace llk
{

// How a result is narrowed to a 16-bit Dest (1.0's DstRoundingMode). With a 32-bit Dest nothing is narrowed.
enum class Rounding : std::uint8_t
{
    Truncate,   // the 16-bit store keeps the high half (1.0's DstRoundingMode::Default)
    NearestEven // round to bf16 nearest-even before the store (1.0's DstRoundingMode::NearestEven)
};

struct vec_binary_modifiers
{
    // None: b has a's tile grid, datum by datum. Col: b is one tile column per tile row of a ([R, 1] for an [R, C]
    // a), and column 0 of b's tile in row r is spread over every column of a's tiles in row r (1.0's
    // sfpu_*_bcast_col); b's other columns are not read.
    Broadcast bcast = Broadcast::None;
    Thread thread   = Thread::Math; // the thread that drives the SFPU: Math or Pack
    // vec_add and vec_sub with a 16-bit Dest. vec_mul always rounds to nearest-even there, as 1.0's mul does;
    // vec_max needs no rounding.
    Rounding round = Rounding::Truncate;
    // Compile-time configured state (spec A1, scope form): the thread's SFPU holds this call's configuration
    // (an llk::prepare_vec_binary or an earlier call of the same plan). Not with .bcast = Col.
    bool kept = false;
};

// What a two-operand call hands the Resolver as its Mods.
struct vec_binary_call
{
    BinaryOp op               = BinaryOp::None;
    vec_binary_modifiers mods = {};
};

} // namespace llk
