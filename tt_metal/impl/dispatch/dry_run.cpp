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
#include "jit_build/build.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::experimental::dry_run {

namespace {
// Process-wide, so work started from any thread sees it.
std::atomic<int> depth{0};
// Device opens and closes in progress on any thread; a dry run is off for the process while one is.
std::atomic<int> suspended{0};
}  // namespace

void begin() { depth.fetch_add(1, std::memory_order_acq_rel); }

void end() {
    int current = depth.load(std::memory_order_acquire);
    while (current > 0 && !depth.compare_exchange_weak(current, current - 1, std::memory_order_acq_rel)) {
    }
}

bool active() { return depth.load(std::memory_order_acquire) > 0 && suspended.load(std::memory_order_acquire) == 0; }

bool active(const MetalContext& context) { return active() || context.chip_access() == ChipAccess::None; }
bool active(const IDevice* device) { return active(MetalContext::instance(extract_context_id(device))); }
bool active(const distributed::MeshDevice* mesh_device) { return active(mesh_device->impl().metal_context()); }

Suspended::Suspended() { suspended.fetch_add(1, std::memory_order_acq_rel); }
Suspended::~Suspended() { suspended.fetch_sub(1, std::memory_order_acq_rel); }

size_t finish_queued_builds(bool drop_queued) { return wait_for_ahead_builds(drop_queued); }

}  // namespace tt::tt_metal::experimental::dry_run

namespace tt::tt_metal::internal::dry_run {

namespace {
std::atomic<bool> pass{false};
}  // namespace

bool active(const distributed::MeshDevice& mesh_device) { return experimental::dry_run::active(&mesh_device); }

void set_pass(bool in_dry_pass) { pass.store(in_dry_pass, std::memory_order_release); }
bool in_pass() { return pass.load(std::memory_order_acquire); }

void hold_queued_builds(bool hold) { hold_ahead_builds(hold); }

size_t queued_builds_built() { return ahead_builds_built(); }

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
