// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string_view>

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt_stl/span.hpp>

// EXPERIMENTAL: the declarations in this file may change or be removed without notice and carry no stability
// guarantee.
namespace tt::tt_metal::experimental::DistributedContext {

// The longest string tag create_sub_context takes, on every context.
inline constexpr std::size_t kMaxSubContextTagLength = 255;

// Like context.create_sub_context(ranks), but under MPI the members agree through the launcher's runtime, under
// `string_tag`, so no message pending between them can be taken. Every listed rank passes the same tag (1 to
// kMaxSubContextTagLength characters, no NUL; std::invalid_argument otherwise), which can be reused for any group;
// concurrent calls from several threads of one process need distinct tags. A blocking send from one member to another
// must not be pending through the creation, as through any collective. It costs milliseconds (a list of this rank
// alone costs nothing), and a list of several ranks throws where supports_tagged_sub_context(context) is false.
[[nodiscard]] tt::tt_metal::distributed::multihost::ContextPtr create_sub_context(
    const tt::tt_metal::distributed::multihost::DistributedContext& context,
    ttsl::Span<int> ranks,
    std::string_view string_tag);
// A literal 0 would otherwise convert to a null string tag.
tt::tt_metal::distributed::multihost::ContextPtr create_sub_context(
    const tt::tt_metal::distributed::multihost::DistributedContext& context, ttsl::Span<int> ranks, int) = delete;

// Whether create_sub_context(context, ranks, string_tag) can make a context of several ranks here: under MPI, it needs
// MPI_Comm_create_from_group and a job launched by mpirun, prterun or tt-run.
[[nodiscard]] bool supports_tagged_sub_context(const tt::tt_metal::distributed::multihost::DistributedContext& context);

}  // namespace tt::tt_metal::experimental::DistributedContext
