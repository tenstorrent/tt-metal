// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include <tt_stl/span.hpp>

namespace tt::tt_metal::distributed::multihost {

// Refuses a create_sub_context rank list that repeats a rank, holds one outside a context of `size` ranks, or leaves
// out `self` (the calling rank), with std::invalid_argument and before any message. MPI calls a list that repeats a
// rank erroneous and Open MPI makes the group anyway, so the repeated rank would wait for its own second copy forever.
void check_sub_context_ranks(ttsl::Span<int> ranks, int size, int self);

// Refuses a create_sub_context string tag that is empty, longer than DistributedContext::kMaxSubContextTagLength or
// holds a NUL, with std::invalid_argument: MPI reads the tag up to its first NUL, so two such tags would be one.
void check_sub_context_tag(std::string_view string_tag);

}  // namespace tt::tt_metal::distributed::multihost
