// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/dry_run.hpp>
#include <internal/dry_run.hpp>

#include <atomic>
#include <utility>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dry_run_device.hpp"
#include "impl/program/queued_builds.hpp"
#include "jit_build/kernel_build_job.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal {
namespace {
// Process-wide, so work started from any thread sees it.
std::atomic<int> dry_run_depth{0};

bool is_mock(const MetalContext& context) {
    return context.get_cluster().get_target_device_type() == tt::TargetDevice::Mock;
}
}  // namespace
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental::dry_run {

void begin() { dry_run_depth.fetch_add(1, std::memory_order_acq_rel); }

void end() {
    int current = dry_run_depth.load(std::memory_order_acquire);
    while (current > 0 && !dry_run_depth.compare_exchange_weak(current, current - 1, std::memory_order_acq_rel)) {
    }
}

bool active() { return dry_run_depth.load(std::memory_order_acquire) > 0; }

size_t finish_queued_builds(bool drop_queued) {
    detail::finish_queued_kernel_builds(drop_queued);
    return queued_builds_result().built;
}

}  // namespace tt::tt_metal::experimental::dry_run

namespace tt::tt_metal::internal::dry_run {

// A dry run applies to mock devices only; the target is asked only while one is on.
bool active(const IDevice* device) {
    return experimental::dry_run::active() && is_mock(MetalContext::instance(extract_context_id(device)));
}
bool active(const distributed::MeshDevice* mesh_device) {
    return experimental::dry_run::active() && is_mock(mesh_device->impl().metal_context());
}
bool active(const distributed::MeshDevice& mesh_device) { return active(&mesh_device); }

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
