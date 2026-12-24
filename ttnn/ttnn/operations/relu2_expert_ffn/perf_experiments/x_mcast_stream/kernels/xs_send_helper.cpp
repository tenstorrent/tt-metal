// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prep core x sender (BRISC / NoC1) via ttnn.Mcast rotating sender. RECV_OTHERS=1 is the op's baseline (prep
// cores receive the rounds they do not send); RECV_OTHERS=0 pairs with handshake_cores = compute cores only.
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
    constexpr uint32_t RECV_OTHERS = get_named_compile_time_arg_val("recv_others");
    Table table;
    table.load();
    const uint32_t q = get_arg_val<uint32_t>(0);
    CircularBuffer cb_x_tilized(cb_x_tilized_id);
    CircularBuffer cb_x(cb_x_id);
    const uint32_t x_landing_base = cb_x.get_write_ptr();
    const uint32_t xblk_bytes = XBLK * get_tile_size(cb_x_id);
    Noc noc;
    auto x_sender = xmc.sender(noc);
    auto x_receiver = xmc.receiver(noc);
    const uint32_t n_rounds = table.rounds();
    for (uint32_t t = 0; t < n_rounds; ++t) {
        const uint32_t landing = x_landing_base + (t % X_DEPTH) * xblk_bytes;
        if (t % N_PREP != q) {
            if constexpr (RECV_OTHERS) {
                x_receiver.receive(t);
            }
            continue;
        }
        cb_x_tilized.wait_front(XBLK);
        x_sender.send(cb_x_tilized.get_read_ptr(), landing, xblk_bytes);
        cb_x_tilized.pop_front(XBLK);
    }
}
