// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe of the NIU per-transaction-id counters of this core, both NoCs.
// Page layout (uint32): [noc * 16 + trid]      = NIU_MST_REQS_OUTSTANDING_ID(trid)
//                       [32 + noc * 16 + trid] = NIU_MST_WRITE_REQS_OUTGOING_ID(trid)
//                       [64 + noc * 4 + cmd_buf] = NOC_PACKET_TAG of command buffer cmd_buf
// On an idle core every entry must be 0: these counters persist across programs, and a native
// kernel that waits on a trid (noc_async_write_barrier_with_trid, ...) waits for exactly 0.
// The packet tags must be 0 too: NOC_PACKET_TAG is sticky per command buffer and plain reads and
// writes never rewrite it, so a tag left by one program tags every later "untagged" request
// (the firmware's own end-of-kernel check, ncrisc_noc_packet_tags_cleared, asserts the same).

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t page = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t l1 = get_write_ptr(cb_scratch);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    // Read every counter before this kernel issues any NoC transaction of its own.
    for (uint32_t n = 0; n < 2; ++n) {
        for (uint32_t t = 0; t < 16; ++t) {
            p[n * 16 + t] = NOC_STATUS_READ_REG(n, NIU_MST_REQS_OUTSTANDING_ID(t));
            p[32 + n * 16 + t] = NOC_STATUS_READ_REG(n, NIU_MST_WRITE_REQS_OUTGOING_ID(t));
        }
        for (uint32_t b = 0; b < 4; ++b) {
            p[64 + n * 4 + b] = NOC_CMD_BUF_READ_REG(n, b, NOC_PACKET_TAG);
        }
    }
    for (uint32_t w = 72; w < 128; ++w) {  // unused tail of the page
        p[w] = 0;
    }
    const auto out = TensorAccessor(out_args, out_addr);
    noc_async_write(l1, out.get_noc_addr(page), 128 * sizeof(uint32_t));
    noc_async_write_barrier();
}
