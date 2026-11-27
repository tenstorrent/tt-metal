// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "jit_build/kernel_build_job.hpp"

namespace tt::tt_metal::detail {

// The build stage of the kernel builds that dry runs listed (jit_build/kernel_build_job.hpp), where programs
// compile: locally (build_queued_kernels), or on the remote compile server when TT_METAL_JIT_SERVER_ENABLE is set,
// with every RPC made on the calling thread. It never throws; failures are counted and named in the result.
QueuedBuildsResult finish_queued_kernel_builds(bool drop_listed);

}  // namespace tt::tt_metal::detail
