// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "jit_build/kernel_build_job.hpp"

namespace tt::tt_metal::detail {

// The build stage of the kernel builds listed in `queue`: on the remote compile server when TT_METAL_JIT_SERVER_ENABLE is
// set, as programs compile then, else with the local compiler (KernelBuildQueue::build). It never throws; failures are
// counted and named in the result.
QueuedBuildsResult finish_queued_kernel_builds(KernelBuildQueue& queue, bool drop_listed);

}  // namespace tt::tt_metal::detail
