// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The SFPU functions with more than one Dest operand (ext.vec_binary_family): vec_add, vec_sub, vec_mul, vec_max,
// vec_copy and vec_silu_glu (compute_api/vec_binary.h). Arch-independent: the Compute API names a function, each
// arch's Resolver (resolver/vec_binary.h) says which modifiers it takes there, and each arch's llk-lib
// (llk_lib/vec_binary.h) picks the SFPI code. The modifiers are the vec_ calls' own (vec_modifiers): one family of
// SFPU calls, one modifier struct.

#pragma once

#include <cstdint>

#include "resolver/modifiers.h" // vec_modifiers

namespace llk
{

/// One SFPU function of two Dest operands (one for Copy) that writes a third Dest operand.
enum class VecBinaryFunction : std::uint32_t
{
    None,
    Add,    ///< a + b                                 (1.0: add_binary_tile)
    Sub,    ///< a - b                                 (1.0: sub_binary_tile)
    Mul,    ///< a * b                                 (1.0: mul_binary_tile)
    Max,    ///< the larger of a and b, sign-magnitude  (1.0: binary_max_tile)
    Copy,   ///< a                                     (1.0: copy_dest_values)
    SiluGlu ///< silu(a) * b, a the gate, b the up     (1.0: silu_glu_tile)
};

/// What a two-operand vec_ call hands the Resolver: the function it names and the caller's modifiers.
struct vec_binary_call
{
    VecBinaryFunction function; ///< which function
    vec_modifiers mods;         ///< the caller's modifiers
};

} // namespace llk
