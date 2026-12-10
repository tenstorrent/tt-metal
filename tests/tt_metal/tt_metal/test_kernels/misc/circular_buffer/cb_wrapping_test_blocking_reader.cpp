// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 *
 * Two possible invokation locations:
 * 1. Reader at UNPACKER core as Compute Kernel
 * 2. Reader at a Dataflow Kernel
 *
 * Test will be performed in both cases.
 *
 */

// Metal 2.0 kernel: the buffer is the DataflowBuffer bound as "cb". Wormhole/Blackhole only: there a DataflowBuffer
// is backed by the circular buffer interface, whose 16-bit page counters (in NOC stream registers) this test wraps.

void core_agnostic_main();

#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif

#include <cstdint>
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

using namespace tt;

// The circular buffer index of the DataflowBuffer.
static constexpr uint32_t CB_ID = static_cast<uint16_t>(dfb::cb);
static constexpr std::size_t CB_STEP_SIZE = 32;

using DataT = std::uint32_t;
static constexpr std::size_t PAGE_SIZE_BYTES = 16;
static constexpr std::size_t PAGE_SIZE = PAGE_SIZE_BYTES / sizeof(DataT);

static constexpr std::size_t CHURN_TARGET = (0x10000 - 2 * CB_STEP_SIZE);
static constexpr std::size_t CHURN_LOOP_COUNT = CHURN_TARGET / CB_STEP_SIZE;

// This should be enough spining time for the writer to fill the CB with 2 steps of data.
static constexpr std::size_t NUM_WAIT_CYCLES = 1024 * 1024;

// Returns the sample of the page.
// The page should contain the same value, so the sample is the or product of every element in the page.
void report_page(std::size_t i) {
    invalidate_l1_cache();
    auto result_ptr = reinterpret_cast<DataT*>(get_arg(args::result_addr));

    DataT* read_ptr;

// Getting the raw read pointer for CB differes across TRISC and BRISC.
#ifdef TRISC_UNPACK
    read_ptr = reinterpret_cast<DataT*>(get_local_cb_interface(CB_ID).fifo_rd_ptr << cb_addr_shift);
#elif defined(COMPILE_FOR_BRISC)
    read_ptr = reinterpret_cast<DataT*>(get_read_ptr(CB_ID));
#else
    // Non unpack core on TRISC
    read_ptr = nullptr;
#endif

    if (read_ptr != nullptr) {
        result_ptr[i] = read_ptr[0];
    }
}

void core_agnostic_main() {
    DataflowBuffer cb(dfb::cb);
    for (auto i = 0ul; i < CHURN_LOOP_COUNT; i++) {
        cb.wait_front(CB_STEP_SIZE);
        cb.pop_front(CB_STEP_SIZE);
    }

    DPRINT("Reader Wait\n");
    riscv_wait(NUM_WAIT_CYCLES);
    DPRINT("Reader Wait Done\n");

    for (auto i = 0ul; i < 3; i++) {
        cb.wait_front(CB_STEP_SIZE);
        report_page(i);
        cb.pop_front(CB_STEP_SIZE);
    }
}

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
#ifdef TRISC_UNPACK
    core_agnostic_main();
#endif
#else
    core_agnostic_main();
#endif
}
