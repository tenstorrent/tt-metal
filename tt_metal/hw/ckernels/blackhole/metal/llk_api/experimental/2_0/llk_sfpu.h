// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole has no 2.0 SFPU op yet: api/compute/experimental/2_0/sfpu.h compiles, and every function in it stops at a
// static_assert on this predicate. Quasar's llk_sfpu.h has the ops.

namespace ckernel {
namespace experimental {
template <typename OP>
constexpr bool llk_sfpu_supported() {
    return false;
}
}  // namespace experimental
}  // namespace ckernel
