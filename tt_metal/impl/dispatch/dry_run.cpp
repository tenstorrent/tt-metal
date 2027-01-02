// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/dry_run.hpp>

#include <utility>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/dispatch/dry_run_impl.hpp"
#include "impl/program/queued_builds.hpp"
#include "jit_build/kernel_build_job.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::internal::dry_run {

namespace {
KernelBuildQueue& queue_of(MetalEnv& env) { return MetalEnvAccessor(env).impl().get_kernel_build_queue(); }

QueuedBuildsReport to_report(QueuedBuildsResult&& result) {
    return {
        .built = result.built,
        .present = result.present,
        .failed = result.failed,
        .dropped = result.dropped,
        .failures = std::move(result.failures)};
}
}  // namespace

MetalEnv& process_default_env() { return MetalContext::instance().get_env(); }

void begin(MetalEnv& env) { queue_of(env).begin_dry_run(); }

void end(MetalEnv& env) { queue_of(env).end_dry_run(); }

// The target is asked only while a dry run is on.
bool active(const MetalEnvImpl& env) {
    return env.get_kernel_build_queue().in_dry_run() &&
           env.get_cluster().get_target_device_type() == tt::TargetDevice::Mock;
}

bool active(const distributed::MeshDevice& mesh_device) { return active(mesh_device.impl().metal_env()); }

QueuedBuildsReport finish_queued_builds(MetalEnv& env, bool drop_queued) {
    return to_report(detail::finish_queued_kernel_builds(queue_of(env), drop_queued));
}

QueuedBuildsReport finished_builds(MetalEnv& env) { return to_report(queue_of(env).total()); }

size_t num_queued_builds(MetalEnv& env) { return queue_of(env).num_listed(); }

}  // namespace tt::tt_metal::internal::dry_run
