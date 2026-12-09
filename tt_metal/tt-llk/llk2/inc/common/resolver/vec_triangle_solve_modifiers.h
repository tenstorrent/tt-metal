// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Modifiers of vec_triangle_solve (ext.vec_triangle_solve_op, compute_api/vec_triangle_solve.h). Arch-independent:
// each arch's Resolver (resolver/vec_triangle_solve.h) says which values it takes. In a file of their own (as
// vec_binary_function.h) so the op adds nothing to the shared modifiers.h. L's format is not a modifier: it is L's spec's.

#pragma once

#include "tensor/tensor.h" // Thread

namespace llk
{

/// Modifiers of vec_triangle_solve.
struct vec_triangle_solve_modifiers
{
    bool l_negated = false;       ///< L's tile holds -L below the diagonal (1.0's L_NEGATED)
    Thread thread  = Thread::Math; ///< the thread that drives the SFPU and reads L from L1: Thread::Math only (1.0's)
};

} // namespace llk
