// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "jit_build/kernel_build_job.hpp"

namespace tt::tt_metal::detail {

// The build stage of the kernel builds that dry runs listed (ProgramImpl::queue_builds, jit_build/kernel_build_job.hpp):
// builds every listed job and returns when the last one has ended, or drops them with drop_listed. It builds where
// programs compile: locally (build_queued_kernels), or on the remote compile server when TT_METAL_JIT_SERVER_ENABLE
// is set, in which case every RPC is made on the calling thread. It never throws; failures are counted and named in
// the result, each with a warning in the log.
QueuedBuildsResult finish_queued_kernel_builds(bool drop_listed);

}  // namespace tt::tt_metal::detail
