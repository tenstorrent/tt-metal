// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: the ops' side of deferred waits (compute_api/deferred.h). An op that unpacks from L1 issues its unpack
// through unpack_arriving: with Tensor inputs only (Arrive = NoArrive) that is llk_lib::unpack as before, one call;
// with a deferred input it is the unpack configure, then the inputs' waits (arrive), then the unpack execute.

#pragma once

#include <cstdint>
#include <type_traits>

#include "compute_api/deferred.h"
#include "llk_lib/unpack.h"

namespace llk::detail
{

/// The unpack thread's part of an op with Plan Pl, and between its configure and its execute `arrive()`: the waits
/// of the op's deferred inputs, on every thread (the buffers act on their own threads).
template <Plan Pl, class Counts, class Arrive, class... Addresses>
inline __attribute__((always_inline)) void unpack_arriving(const Counts& counts, const Arrive& arrive, Addresses... addresses)
{
    if constexpr (std::is_same_v<Arrive, NoArrive>)
    {
        llk_lib::unpack<Thread::Unpack, Pl>(counts, addresses...);
    }
    else
    {
        llk_lib::unpack_configure_entry<Thread::Unpack, Pl>(); // reads no input: issued before the waits
        arrive();                                              // the deferred waits: the pages are there after this
        llk_lib::unpack_execute_entry<Thread::Unpack, Pl>(counts, addresses...);
    }
}

} // namespace llk::detail
