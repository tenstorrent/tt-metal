// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "impl/kernels/kernel_source.hpp"
#include "jit_build/build.hpp"
#include "jit_build/jit_build_options.hpp"

namespace tt::tt_metal {

struct DeviceBuildEnv;
class JitBuildSettings;

// Kernel builds queued by dry runs (tt-metalium/experimental/dry_run.hpp). A dry run does not build: it lists one
// KernelBuildJob per kernel hash. The jobs are built by build_queued_kernels(), a joined stage on the calling thread
// and the executor, and at no other time: between the listing and the stage the queue has no task anywhere.
//
// A job owns everything a build of the kernel reads: `env` is a frozen copy of the device's build environment
// (BuildEnvManager::get_frozen_build_env), `settings` a private snapshot of the kernel behind the const
// JitBuildSettings interface, and source, plan and options are copies whose pointers go into `env`. A job holds no
// pointer to the Program, the live Kernel, a device, a Metal context or runtime options, and a build of it reads none
// of them.
struct KernelBuildJob {
    size_t kernel_hash = 0;
    std::string kernel_name;  // as it is reported: the kernel's full name, "<name>/<hash>/"
    std::shared_ptr<const DeviceBuildEnv> env;
    std::shared_ptr<const JitBuildSettings> settings;
    KernelSource source;
    KernelBuildPlan plan;
    JitBuildOptions options;
};

// The state of a kernel hash in the queue. Failed and Dropped are not final: such a hash can be listed again.
// JitBuildCache stays the arbiter at run time: a program that needs a kernel asks it, never this.
enum class QueuedBuildState : uint8_t { NotListed, Listed, Building, Built, Failed, Dropped };

struct QueuedBuildsResult {
    size_t built = 0;    // jobs the stage built (a binary found up to date on disk is reused, as in any build)
    size_t present = 0;  // jobs whose kernel this process had built meanwhile, for a program that needed it
    size_t failed = 0;   // builds that threw: the program that needs the kernel builds it again and reports
    size_t dropped = 0;  // not built: an input was gone, another thread was building it, or the caller asked
    // "<kernel name>: <first line of the error>" for each failed build.
    std::vector<std::string> failures;
};

// Claims `kernel_hash` for the caller to list: true if it is not listed, being built or built. The caller then
// either hands over the job with list_kernel_build() or gives the claim back with unclaim_kernel_build().
bool claim_kernel_build(size_t kernel_hash);
void list_kernel_build(KernelBuildJob job);
void unclaim_kernel_build(size_t kernel_hash);
QueuedBuildState queued_build_state(size_t kernel_hash);

// The build stage: builds every listed job (or drops them with drop_listed) and returns what this call did when the
// last one has ended. It never throws: a job that fails is counted and named in the result, with a warning in the log.
QueuedBuildsResult build_queued_kernels(bool drop_listed = false);
// For a stage that builds the jobs by other means (the remote compile server): takes every listed job, which is
// then Building, and reports each one's end.
std::vector<KernelBuildJob> take_listed_kernel_builds();
// With state Built, built_here says whether this stage built the kernel (counted as built) or found it (present).
void end_kernel_build(
    const KernelBuildJob& job, QueuedBuildState state, const std::string& error = {}, bool built_here = true);
// What the stages of this process have done so far. Does not wait and does not build.
QueuedBuildsResult queued_builds_result();
// How many jobs are listed and not built yet.
size_t queued_builds_listed();

}  // namespace tt::tt_metal
