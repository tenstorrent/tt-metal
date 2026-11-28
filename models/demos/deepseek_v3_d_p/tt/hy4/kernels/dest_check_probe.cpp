// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A test of the fabric destination check on one chip, with no fabric and no write through the value: one core
// publishes a word in a program semaphore as a mux in program-local L1 does, another polls it as a mux client does,
// through the checked poll_fabric_mux_l1_base. Built with HY4_FABRIC_DEST_CHECK and HY4_FABRIC_DEST_CHECK_OBSERVE
// (the check records and goes on): the host then reads the client's record (dest_check_report.cpp).
//
// compile-time args: [cb, semaphore id]
// runtime args (per core): [0, value]: publish `value` (0: the address of this core's buffer `cb`, as a mux
//                          publishes its map's); [1, x, y]: poll the word of the core at NoC (x, y)

#include "../../../../../../ttnn/cpp/ttnn/operations/ccl/common/kernels/hy4_fabric_dest_check.hpp"

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"

#if !defined(HY4_FABRIC_DEST_CHECK_ARMED) || !defined(HY4_FABRIC_DEST_CHECK_OBSERVE)
#error "dest_check_probe.cpp is built with the check on and observing"
#endif

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t semaphore_id = get_compile_time_arg_val(1);
    const uint32_t role = get_arg_val<uint32_t>(0);
    if (role == 0) {
        const uint32_t value = get_arg_val<uint32_t>(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_id)) =
            value ? value : get_write_ptr(cb);
        return;
    }
    const uint32_t x = get_arg_val<uint32_t>(1);
    const uint32_t y = get_arg_val<uint32_t>(2);
    // (the value is polled and checked, and never used as an address)
    volatile uint32_t polled =
        tt::tt_fabric::poll_fabric_mux_l1_base(x, y, semaphore_id, (get_write_ptr(cb) + 63) & ~63u, noc_index);
    (void)polled;
}
