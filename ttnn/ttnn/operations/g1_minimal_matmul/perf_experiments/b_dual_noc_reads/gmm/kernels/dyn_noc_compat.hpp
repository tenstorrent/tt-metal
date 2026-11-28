// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// P2E2 b_dual_noc_reads (perf experiment): DM_DYNAMIC_NOC support for the kernel_lib mcast pipes.
// The pipes' source-reuse fence (kernel_lib/mcast/kernel/pipes/pipe_common.hpp wait_write_sources_read) calls
// Noc::async_writes_flushed<TXN_ID>({.trid = 0}), which static_asserts noc_mode != DM_DYNAMIC_NOC (noc.h, a TODO:
// the per-trid "sent" counter NIU_MST_WRITE_REQS_OUTGOING_ID is per NoC, shared by both RISCs under dynamic mode).
// Waiting on that shared counter only over-waits (the other RISC's untagged writes on the same NoC too), so it is
// still a correct source fence; under the R1a split lines the other RISC issues no untagged writes on this RISC's
// multicast NoC anyway. This explicit specialization (declared before the pipes are instantiated) issues the same
// poll through the dataflow API, which is dynamic-mode aware (per-RISC command buffers).
#if defined(NOC_MODE) && NOC_MODE == 1  // DM_DYNAMIC_NOC
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/pipe_common.hpp"
namespace dataflow_kernel_lib::detail {
template <>
FORCE_INLINE void wait_write_sources_read<Noc>(Noc& noc) {
    noc_async_write_flushed_with_trid(0, noc.get_noc_id());
}
}  // namespace dataflow_kernel_lib::detail
#endif
