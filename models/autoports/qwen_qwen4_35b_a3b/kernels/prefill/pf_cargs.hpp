// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill op runtime args as common args (QWEN4_PF_CARGS, define PF_CARGS + PF_GX = worker grid width).
//
// A generic_op call with per-core runtime args costs ~125 us of host time on 110 cores (3 kernels), ~8 us with
// common args only (tests/time_generic_op.py); short prompts are host-bound. With PF_CARGS every arg is a common
// arg, and an op whose core i had (u0, n) at positions p, p + 1 (its share [i nu / nc, (i + 1) nu / nc) of nu work
// units, nc cores in the host's order x + PF_GX y) gets (nu, nc) there and computes its share from its own logical
// coordinates: the same split, so the same work per core (bitwise). Without PF_CARGS: the per-core args as before.
#pragma once

#include <cstdint>

namespace pfca {
inline __attribute__((always_inline)) uint32_t arg(uint32_t k) {
#if defined(PF_CARGS)
    return get_common_arg_val<uint32_t>(k);
#else
    return get_arg_val<uint32_t>(k);
#endif
}
#if defined(PF_CARGS)
inline __attribute__((always_inline)) uint32_t core_index() {
    return (uint32_t)get_absolute_logical_y() * PF_GX + (uint32_t)get_absolute_logical_x();
}
#endif
// first work unit of this core: per-core arg p, or i nu / nc from the common (nu, nc) at p, p + 1
inline __attribute__((always_inline)) uint32_t u0(uint32_t p) {
#if defined(PF_CARGS)
    const uint32_t nu = get_common_arg_val<uint32_t>(p), nc = get_common_arg_val<uint32_t>(p + 1), i = core_index();
    return i < nc ? i * nu / nc : nu;
#else
    return get_arg_val<uint32_t>(p);
#endif
}
// work units of this core: per-core arg p + 1, or (i + 1) nu / nc - i nu / nc
inline __attribute__((always_inline)) uint32_t n(uint32_t p) {
#if defined(PF_CARGS)
    const uint32_t nu = get_common_arg_val<uint32_t>(p), nc = get_common_arg_val<uint32_t>(p + 1), i = core_index();
    return i < nc ? (i + 1) * nu / nc - i * nu / nc : 0;
#else
    return get_arg_val<uint32_t>(p + 1);
#endif
}
}  // namespace pfca
