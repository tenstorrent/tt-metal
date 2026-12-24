// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute-core x receiver (NCRISC / NoC0), BASELINE: the op's loop — reserve slot, ttnn.Mcast receive(round)
// (handshake ack to round's sender + Flag wait), push.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "xs_common.hpp"

using namespace xs;
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr auto xmc =
        McastArgs<get_named_compile_time_arg_val("xmc_ct_offset"), get_named_compile_time_arg_val("xmc_rt_offset")>();
    Table table;
    table.load();
    CircularBuffer cb_x(cb_x_id);
    Noc noc;
    auto x_receiver = xmc.receiver(noc);
    const uint32_t n_rounds = table.rounds();
    for (uint32_t t = 0; t < n_rounds; ++t) {
        cb_x.reserve_back(XBLK);
        x_receiver.receive(t);
        cb_x.push_back(XBLK);
    }
}
