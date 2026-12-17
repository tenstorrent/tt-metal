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

// How a queued build ended, for the counts in QueuedBuildsResult.
enum class QueuedBuildEnd : uint8_t { Built, Present, Failed, Dropped };

struct QueuedBuildsResult {
    size_t built = 0;    // jobs the stage built (a binary found up to date on disk is reused, as in any build)
    size_t present = 0;  // jobs whose kernel this process had built meanwhile, for a program that needed it
    size_t failed = 0;   // builds that threw: the program that needs the kernel builds it again and reports
    size_t dropped = 0;  // not built: an input was gone, another thread was building it, or the caller asked
    // "<kernel name>: <first line of the error>" for each failed build.
    std::vector<std::string> failures;
};

// Whether a job for kernel_hash is listed and not taken by a stage yet. JitBuildCache stays the arbiter of what is
// built: a program that needs a kernel asks it, never this.
bool kernel_build_listed(size_t kernel_hash);
// Lists the job; a job already listed for its kernel hash is kept and this one dropped.
void list_kernel_build(KernelBuildJob job);

// The build stage: builds every listed job (or drops them with drop_listed) and returns what this call did when the
// last one has ended. It never throws: a job that fails is counted and named in the result, with a warning in the log.
QueuedBuildsResult build_queued_kernels(bool drop_listed = false);
// For a stage that builds the jobs by other means (the remote compile server): takes every listed job, and reports
// each one's end.
std::vector<KernelBuildJob> take_listed_kernel_builds();
void end_kernel_build(const KernelBuildJob& job, QueuedBuildEnd end, const std::string& error = {});
// What the stages of this process have done so far. Does not wait and does not build.
QueuedBuildsResult queued_builds_result();
// How many jobs are listed and not built yet.
size_t queued_builds_listed();

}  // namespace tt::tt_metal
