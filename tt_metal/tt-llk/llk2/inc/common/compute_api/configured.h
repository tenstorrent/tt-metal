// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Configured state between calls (spec draft A1). A kernel opts in for its whole body by defining
//   #define LLK2_KEEP_CONFIGURED 1
// before any LLK 2.0 header. Then an op whose thread still holds the configuration of the op's plan (the last
// configure on that thread was for the same plan) runs without configuring: its unpack, math and pack halves each
// decide on their own thread. Results are the same; only repeated configures (their writes and their waits for the
// unit to idle) are left out. Default (0): every call configures, as before.
//
//   llk::forget_configured_state()   after code outside LLK 2.0 wrote Tensix config on this thread (e.g. a 1.0
//                                    call): the next op configures in full. Every thread may call it.

#include "llk_lib/configured.h"
#include "tensor/tensor.h"

// Compile-time form (scope): llk::prepare_copy / prepare_pack / prepare_vec_typecast / prepare_eltwise_binary
// configure a plan ahead (e.g. before a loop, before any wait); calls with the modifier .kept = true then skip
// configure by construction, with no runtime state (no tag, no branch), so a compiler that folds configuration
// writes keeps doing so. The kernel states the claim; LLK2_CHECK_KEPT (tests) checks it with the runtime tags.
// spec_of<T>: the spec of a Tensor type (for prepare calls on a view, e.g. spec_of<decltype(llk::cols<1>(o, 0u))>).

namespace llk
{

template <class T>
struct spec_of_t;

template <const auto& S, class R>
struct spec_of_t<Tensor<S, R>>
{
    static constexpr const auto& spec = S;
};
template <class T>
inline constexpr const auto& spec_of = spec_of_t<T>::spec;

inline __attribute__((always_inline)) void forget_configured_state()
{
    llk_lib::configured::forget();
}

} // namespace llk
