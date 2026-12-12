// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/tt-metalium/mesh/multihost/distributed_context.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/distributed_context.hpp>
#include <tt_stl/assert.hpp>

#include "single_host_context.hpp"
#include "sub_context_checks.hpp"
#if defined(OPEN_MPI)
#include "mpi_distributed_context.hpp"
#endif

namespace tt::tt_metal::distributed::multihost {

namespace {

#if defined(OPEN_MPI)
// Set for every rank by mpirun/prterun (OMPI_COMM_WORLD_SIZE) and by any PMIx launcher, including tt-run (which wraps
// mpirun) and srun --mpi=pmix (PMIX_RANK).
constexpr std::array<const char*, 2> kMpiLauncherEnvVars = {"OMPI_COMM_WORLD_SIZE", "PMIX_RANK"};

// Starting MPI outside an MPI job makes OpenMPI run as a singleton, which leaves a shared-memory segment in /dev/shm
// and a session directory in TMPDIR behind on every run. TT_METAL_MPI_INIT=always forces it anyway.
bool decide_use_mpi() {
    const char* mode_env = std::getenv("TT_METAL_MPI_INIT");
    const std::string_view mode = mode_env != nullptr ? mode_env : "auto";
    TT_FATAL(
        mode == "auto" || mode == "always" || mode == "never",
        "TT_METAL_MPI_INIT must be one of auto, always, never; got '{}'",
        mode);
    if (mode != "auto") {
        return mode == "always";
    }
    int mpi_already_initialized = 0;
    MPI_Initialized(&mpi_already_initialized);
    const bool launched_by_mpi =
        std::any_of(kMpiLauncherEnvVars.begin(), kMpiLauncherEnvVars.end(), [](const char* var) {
            return std::getenv(var) != nullptr;
        });
    if (!launched_by_mpi && mpi_already_initialized == 0) {
        log_debug(tt::LogMetal, "No MPI launcher detected; using the single-host distributed context");
    }
    return launched_by_mpi || mpi_already_initialized != 0;
}

bool use_mpi() {
    static const bool use = decide_use_mpi();
    return use;
}
#endif

}  // namespace

/* -------------------- factory for generic interface --------------------- */
void DistributedContext::create(int argc, char** argv) {
#if defined(OPEN_MPI)
    if (use_mpi()) {
        MPIContext::create(argc, argv);
        return;
    }
#endif
    SingleHostContext::create(argc, argv);
}

const ContextPtr& DistributedContext::get_current_world() {
    if (!current_world_) {
        create(0, nullptr);
    }
    return current_world_;
}

ContextPtr DistributedContext::get_world_context() { return get_current_world()->job_world(); }

void DistributedContext::set_current_world(const ContextPtr& ctx) {
    TT_FATAL(ctx != nullptr, "set_current_world: context is nullptr");
    if (current_world_) {
        const DistributedContext& incoming = *ctx;
        const DistributedContext& active = *current_world_;
        TT_FATAL(
            typeid(incoming) == typeid(active), "set_current_world: context type does not match the active backend");
    }
    current_world_ = ctx;
}

Size DistributedContext::subcontext_size(SubcontextId subcontext_id) const {
    TT_FATAL(*subcontext_id == 0, "subcontext_id {} invalid for default single-context layout", *subcontext_id);
    return size();
}

ttsl::Span<const int> DistributedContext::subcontext_sizes() const {
    static thread_local std::array<int, 1> backing;
    backing[0] = *size();
    return {backing.data(), backing.size()};
}

Rank DistributedContext::local_to_world_rank(SubcontextId subcontext_id, Rank local_rank) const {
    TT_FATAL(*subcontext_id == 0, "subcontext_id {} invalid for default single-context layout", *subcontext_id);
    TT_FATAL(
        *local_rank >= 0 && *local_rank < *size(),
        "local_rank {} out of range for sub-context 0 (size {})",
        *local_rank,
        *size());
    return local_rank;
}

bool DistributedContext::is_initialized() {
    if (current_world_) {
        return current_world_->is_runtime_initialized();
    }
    return false;
}

DistributedContextId DistributedContext::id() const { return id_; }

/* -------------------- DistributedContext ID generation --------------------- */
DistributedContextId DistributedContext::generate_unique_id() {
    // Atomic, so threads that make contexts at the same time get distinct ids.
    static std::atomic<std::size_t> next_id{0};
    return DistributedContextId(next_id.fetch_add(1, std::memory_order_relaxed));
}

/* -------------------- create_sub_context's rank list --------------------- */
void check_sub_context_ranks(ttsl::Span<int> ranks, Size size, Rank self) {
    std::vector<bool> seen(static_cast<std::size_t>(*size), false);
    std::string problem;
    for (int rank : ranks) {
        if (rank < 0 || rank >= *size) {
            problem = fmt::format("holds rank {}, outside this context of {} ranks", rank, *size);
            break;
        }
        if (seen[static_cast<std::size_t>(rank)]) {
            problem = fmt::format("repeats rank {}", rank);
            break;
        }
        seen[static_cast<std::size_t>(rank)] = true;
    }
    if (problem.empty() && !seen[static_cast<std::size_t>(*self)]) {
        problem = fmt::format("leaves out this rank ({}), which would not be a member", *self);
    }
    if (!problem.empty()) {
        throw std::invalid_argument(
            fmt::format("create_sub_context: the list [{}] {}", fmt::join(ranks.begin(), ranks.end(), ", "), problem));
    }
}

ContextPtr DistributedContext::create_tagged_sub_context(
    ttsl::Span<int> ranks [[maybe_unused]], std::string_view string_tag [[maybe_unused]]) const {
    TT_THROW("create_sub_context: this distributed context makes no tagged sub-context of several ranks");
}

}  // namespace tt::tt_metal::distributed::multihost

namespace tt::tt_metal::experimental::DistributedContext {

namespace {

// MPI reads a string tag up to its first NUL, so two tags that differ only past one would be the same tag.
void check_sub_context_tag(std::string_view string_tag) {
    if (string_tag.empty() || string_tag.size() > kMaxSubContextTagLength ||
        string_tag.find('\0') != std::string_view::npos) {
        throw std::invalid_argument(fmt::format(
            "create_sub_context: the string tag must be 1 to {} characters without a NUL, got {} characters",
            kMaxSubContextTagLength,
            string_tag.size()));
    }
}

}  // namespace

tt::tt_metal::distributed::multihost::ContextPtr create_sub_context(
    const tt::tt_metal::distributed::multihost::DistributedContext& context,
    ttsl::Span<int> ranks,
    std::string_view string_tag) {
    check_sub_context_tag(string_tag);
    tt::tt_metal::distributed::multihost::check_sub_context_ranks(ranks, context.size(), context.rank());
    if (ranks.size() == 1) {
        // This rank alone agrees with no other, so no message can collide with the creation, and the untagged one
        // needs no launcher, where under MPI a process started without one cannot make even this context with a tag.
        return context.create_sub_context(ranks);
    }
    return context.create_tagged_sub_context(ranks, string_tag);
}

bool supports_tagged_sub_context(const tt::tt_metal::distributed::multihost::DistributedContext& context) {
    return context.supports_tagged_sub_context();
}

}  // namespace tt::tt_metal::experimental::DistributedContext
