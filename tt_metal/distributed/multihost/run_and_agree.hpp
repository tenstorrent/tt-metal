// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <exception>
#include <utility>

#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include <tt-metalium/mesh/multihost/distributed_context.hpp>

namespace tt::tt_metal::distributed::multihost {

// Runs `step` on every host of `context` and waits for all of them, as a barrier after it would, but returns on every
// host or throws on every host. A plain barrier is skipped by a host whose step throws, and the others then wait in it
// for good. Here that host joins first and rethrows its own exception after; the others throw naming it.
template <typename Step>
void run_and_agree(const DistributedContext& context, Step&& step) {
    if (*context.size() == 1) {
        std::forward<Step>(step)();
        return;
    }
    std::exception_ptr error;
    try {
        std::forward<Step>(step)();
    } catch (...) {
        error = std::current_exception();
    }
    // 1 + the rank of a host that failed (the highest, when several did), 0 when none did.
    std::uint32_t local = error ? static_cast<std::uint32_t>(*context.rank()) + 1 : 0;
    std::uint32_t failed = 0;
    context.all_reduce<std::uint32_t>(
        ttsl::Span<std::uint32_t>(&local, 1), ttsl::Span<std::uint32_t>(&failed, 1), ReduceOp::MAX);
    if (error) {
        std::rethrow_exception(error);
    }
    TT_FATAL(
        failed == 0,
        "Host rank {} of this mesh failed while the mesh's hosts waited for their devices; its log has the cause",
        failed - 1);
}

}  // namespace tt::tt_metal::distributed::multihost
