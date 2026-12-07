// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

/**
 *
 * Two possible invokation locations:
 * 1. Reader at UNPACKER core as Compute Kernel, no test will be performed (no cb_pages_available_at_front in compute
 *    kernel).
 * 2. Reader at a Dataflow Kernel, test will be performed.
 *
 */

// Metal 2.0 kernel: the buffer is the DataflowBuffer bound as "cb". Wormhole/Blackhole only: there a DataflowBuffer
// is backed by the circular buffer interface, whose 16-bit page counters (in NOC stream registers) this test wraps.

void core_agnostic_main();

#ifdef COMPILE_FOR_BRISC
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/common.h"
// We are in compute kernel land
#endif

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

using namespace tt;

static constexpr std::size_t CB_STEP_SIZE = 32;

static constexpr std::size_t CHURN_TARGET = (0x10000 - 2 * CB_STEP_SIZE);
static constexpr std::size_t CHURN_LOOP_COUNT = CHURN_TARGET / CB_STEP_SIZE;

void core_agnostic_main() {
    DataflowBuffer cb(dfb::cb);
    for (auto i = 0ul; i < CHURN_LOOP_COUNT; i++) {
        cb.wait_front(CB_STEP_SIZE);
        cb.pop_front(CB_STEP_SIZE);
    }

#ifdef CHECK_FRONT
    auto result_ptr = reinterpret_cast<uint32_t*>(get_arg(args::result_addr));
    uint32_t success_token = get_arg(args::success_token);

    if (!cb.pages_available_at_front(CB_STEP_SIZE)) {
        *result_ptr = success_token;
    } else {
        *result_ptr = 0;
    }
#endif
}

void kernel_main() { core_agnostic_main(); }
