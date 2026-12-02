// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/dry_run.hpp>
#include <internal/dry_run.hpp>

#include <atomic>
#include <utility>

#include "impl/dispatch/dry_run_device.hpp"
#include "impl/program/queued_builds.hpp"
#include "jit_build/kernel_build_job.hpp"

namespace tt::tt_metal {
namespace {
// Process-wide, so work started from any thread sees it.
std::atomic<int> dry_run_depth{0};
// Device opens and closes in progress on any thread; a dry run is off for the process while one is.
std::atomic<int> dry_run_suspended{0};
}  // namespace
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental::dry_run {

void begin() { dry_run_depth.fetch_add(1, std::memory_order_acq_rel); }

void end() {
    int current = dry_run_depth.load(std::memory_order_acquire);
    while (current > 0 && !dry_run_depth.compare_exchange_weak(current, current - 1, std::memory_order_acq_rel)) {
    }
}

bool active() {
    return dry_run_depth.load(std::memory_order_acquire) > 0 && dry_run_suspended.load(std::memory_order_acquire) == 0;
}

size_t finish_queued_builds(bool drop_queued) {
    detail::finish_queued_kernel_builds(drop_queued);
    return queued_builds_result().built;
}

}  // namespace tt::tt_metal::experimental::dry_run

namespace tt::tt_metal::internal::dry_run {

// A device is not asked: a dry run covers every device of the process.
bool active(const IDevice* /*device*/) { return experimental::dry_run::active(); }
bool active(const distributed::MeshDevice* /*mesh_device*/) { return experimental::dry_run::active(); }
bool active(const distributed::MeshDevice& mesh_device) { return active(&mesh_device); }

Suspended::Suspended() { dry_run_suspended.fetch_add(1, std::memory_order_acq_rel); }
Suspended::~Suspended() { dry_run_suspended.fetch_sub(1, std::memory_order_acq_rel); }

static QueuedBuildsCount to_count(QueuedBuildsResult&& result) {
    return {
        .built = result.built,
        .present = result.present,
        .failed = result.failed,
        .dropped = result.dropped,
        .failures = std::move(result.failures)};
}

QueuedBuildsCount finish_queued_builds(bool drop_queued) {
    return to_count(detail::finish_queued_kernel_builds(drop_queued));
}

QueuedBuildsCount queued_builds() { return to_count(queued_builds_result()); }

size_t queued_builds_listed() { return tt::tt_metal::queued_builds_listed(); }

}  // namespace tt::tt_metal::internal::dry_run
