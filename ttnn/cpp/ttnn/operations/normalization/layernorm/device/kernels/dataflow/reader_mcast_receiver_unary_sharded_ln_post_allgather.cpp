// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/dataflow_buffer.h"

// split REDUCE across cores
void kernel_main() {
    constexpr auto block_h = get_arg(args::block_h);
#ifdef RMSNORM
    constexpr bool rms_norm = true;
#else
    constexpr bool rms_norm = false;
#endif

    constexpr uint32_t stats_tiles = rms_norm ? 1 : 2;

    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    DataflowBuffer dfb_ex_global_obj(dfb::ex_global);

    // The semaphore starts at INVALID on every launch. Do not reset it here: nothing orders this
    // kernel before the sender's multicast, so a reset could erase a VALID that already arrived.
    dfb_ex_global_obj.reserve_back(stats_tiles * block_h);
    reduce_sender_sem.wait(VALID);
    dfb_ex_global_obj.push_back(stats_tiles * block_h);
}
