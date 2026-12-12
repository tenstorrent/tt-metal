// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt_stl/span.hpp>

#include "api/tt-metalium/mesh/multihost/distributed_context.hpp"

namespace tt::tt_metal::distributed::multihost {

// Refuses a create_sub_context rank list that repeats a rank, holds one outside a context of `size` ranks, or leaves
// out `self` (the calling rank, one of them), with std::invalid_argument and before any message. MPI calls a list that
// repeats a rank erroneous and Open MPI makes the group anyway, so the repeated rank would wait for its own second
// copy forever.
void check_sub_context_ranks(ttsl::Span<int> ranks, Size size, Rank self);

}  // namespace tt::tt_metal::distributed::multihost
