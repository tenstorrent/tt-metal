// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/dry_run.hpp>

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dry_run_device.hpp"
#include "impl/metal2_host_api/program_spec/collection/collect_metadata.hpp"
#include "impl/metal2_host_api/program_spec/construction/construct_program.hpp"
#include "impl/metal2_host_api/program_spec/validation/validate_spec.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::experimental::dry_run {

namespace {
// Process-wide, so work started from any thread sees it.
std::atomic<int> depth{0};
std::atomic<bool> pass{false};
}  // namespace

void begin() { depth.fetch_add(1, std::memory_order_acq_rel); }

void end() {
    int current = depth.load(std::memory_order_acquire);
    while (current > 0 && !depth.compare_exchange_weak(current, current - 1, std::memory_order_acq_rel)) {
    }
}

bool active() { return depth.load(std::memory_order_acquire) > 0; }

bool active(const MetalContext& context) { return active() || context.chip_access() == ChipAccess::None; }
bool active(const IDevice* device) { return active(MetalContext::instance(extract_context_id(device))); }
bool active(const distributed::MeshDevice* mesh_device) { return active(mesh_device->impl().metal_context()); }

Suspended::Suspended() : depth_(depth.exchange(0, std::memory_order_acq_rel)) {}
Suspended::~Suspended() { depth.fetch_add(depth_, std::memory_order_acq_rel); }

size_t finish_queued_builds(bool drop_queued) { return wait_for_ahead_builds(drop_queued); }

void hold_queued_builds(bool hold) { hold_ahead_builds(hold); }

std::vector<std::string> take_queued_builds() { return take_queued_ahead_builds(); }

void set_pass(bool in_dry_pass) { pass.store(in_dry_pass, std::memory_order_release); }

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

bool in_pass() { return pass.load(std::memory_order_acquire); }

bool queues_spec_builds(const distributed::MeshDevice& mesh_device) {
    static const bool in_captures = std::getenv("TT_METAL_DRY_NO_DISPATCH") != nullptr;
    return active(&mesh_device) || (in_captures && in_pass() && GraphTracker::instance().hook_program(nullptr));
}

void queue_spec_builds(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec) {
    // The steps of the public constructors up to the compile (program_spec.cpp), for the program of `spec` that runs
    // on `devices`, on a program that stays in here.
    MetalContext& metal_ctx = mesh_device.impl().metal_context();
    CollectedSpecData collected = CollectSpecData(spec);
    ValidateProgramSpec(spec, collected, metal_ctx, *mesh_device.allocator());
    Program program = BuildProgram(mesh_device, devices, spec, collected, metal_ctx);
    program.impl().queue_builds(&mesh_device);
}

}  // namespace tt::tt_metal::experimental::dry_run
