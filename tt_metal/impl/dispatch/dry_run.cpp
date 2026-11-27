// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/dry_run.hpp>
#include <internal/dry_run.hpp>

#include <atomic>
#include <stdexcept>
#include <string>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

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

bool active(const MetalContext& context) {
    return experimental::dry_run::active() || context.chip_access() == ChipAccess::None;
}
bool active(const IDevice* device) { return active(MetalContext::instance(extract_context_id(device))); }
bool active(const distributed::MeshDevice* mesh_device) { return active(mesh_device->impl().metal_context()); }
bool active(const distributed::MeshDevice& mesh_device) { return active(&mesh_device); }

Suspended::Suspended() { dry_run_suspended.fetch_add(1, std::memory_order_acq_rel); }
Suspended::~Suspended() { dry_run_suspended.fetch_sub(1, std::memory_order_acq_rel); }

size_t queued_builds_built() { return queued_builds_result().built; }

QueuedBuilds finish_queued_builds(bool drop_queued) {
    const auto to_report = [](QueuedBuildsResult&& result) {
        return QueuedBuildsCount{
            .built = result.built,
            .present = result.present,
            .failed = result.failed,
            .dropped = result.dropped,
            .failures = std::move(result.failures)};
    };
    QueuedBuilds report;
    report.stage = to_report(detail::finish_queued_kernel_builds(drop_queued));
    report.total = to_report(queued_builds_result());
    return report;
}

QueuedBuildsCount queued_builds() {
    auto result = queued_builds_result();
    return {
        .built = result.built,
        .present = result.present,
        .failed = result.failed,
        .dropped = result.dropped,
        .failures = std::move(result.failures)};
}

size_t queued_builds_listed() { return tt::tt_metal::queued_builds_listed(); }

void request_chip_access(bool live) {
    MetalContext::request_default_chip_access(live ? ChipAccess::Live : ChipAccess::None);
}

std::map<std::string, size_t> chip_access_fallbacks() {
    return MetalContext::instance_exists() ? MetalContext::instance().chip_access_fallbacks()
                                           : std::map<std::string, size_t>{};
}

size_t blocked_chip_accesses() {
    // Python opens its devices on the default context; asking must not create it.
    return MetalContext::instance_exists() ? MetalContext::instance().get_cluster().blocked_chip_io() : 0;
}

}  // namespace tt::tt_metal::internal::dry_run
