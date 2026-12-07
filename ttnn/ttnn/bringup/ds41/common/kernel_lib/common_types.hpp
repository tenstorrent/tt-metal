// SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// MT.1: deepseek_v41_flash_d_p's (ds41) copy of ttnn/cpp/ttnn/kernel_lib/common_types.hpp at the model_bringup branch's
// content (2026-12-07), in its own namespace so the ds41 ops do not depend on kernel_lib content that differs
// from main. Same code, same calls in the same order. Unchanged but for the namespace.

#pragma once

/**
 * @file common_types.hpp
 * @brief Common types shared between kernel library helpers (reduce, binary_op, etc.)
 *
 * This file contains type definitions that are used by multiple kernel helper libraries
 * to avoid duplication and ensure consistency.
 */

namespace ds41_compute_kernel_lib {

/**
 * @brief Tag type indicating no accumulation (zero overhead)
 *
 * When this type is passed to reduce() or binary_op(), all accumulation code is
 * eliminated at compile-time via `if constexpr`.
 */
struct NoAccumulation {};

/**
 * @brief Default no-op functor for post operation parameter
 *
 * When no custom post operation is needed, this empty functor is used.
 * It compiles away completely due to inlining.
 */
struct NoOp {
    ALWI void operator()(uint32_t = 0) const {}
};

}  // namespace ds41_compute_kernel_lib
