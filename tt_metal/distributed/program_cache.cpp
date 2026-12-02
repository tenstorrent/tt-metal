// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/utils/program_cache.hpp>

#include <algorithm>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>

namespace tt::tt_metal::program_cache::detail {

namespace {

// Beyond this many held workloads, holding another waits for the oldest.
constexpr std::size_t kMaxHeldWorkloads = 256;

}  // namespace

void ProgramCache::hold_until_complete(distributed::MeshEvent completion, CachedProgramFactory&& workload) {
    release_completed();
    std::optional<HeldWorkload> oldest;
    {
        std::lock_guard lock(held_mutex_);
        held_.push_back(HeldWorkload{.completion = std::move(completion), .workload = std::move(workload)});
        if (held_.size() > kMaxHeldWorkloads) {
            oldest.emplace(std::move(held_.front()));
            held_.erase(held_.begin());
        }
    }
    if (oldest.has_value()) {
        distributed::EventSynchronize(oldest->completion);
    }
}

void ProgramCache::release_completed() {
    std::vector<HeldWorkload> released;  // destroyed after the lock is released
    std::lock_guard lock(held_mutex_);
    auto still_held = std::stable_partition(
        held_.begin(), held_.end(), [](const HeldWorkload& held) { return !distributed::EventQuery(held.completion); });
    std::move(still_held, held_.end(), std::back_inserter(released));
    held_.erase(still_held, held_.end());
}

std::size_t ProgramCache::num_held() const {
    std::lock_guard lock(held_mutex_);
    return held_.size();
}

}  // namespace tt::tt_metal::program_cache::detail
