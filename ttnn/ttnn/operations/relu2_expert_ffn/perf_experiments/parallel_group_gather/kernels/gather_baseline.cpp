// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// BASELINE in-group a all-gather (BRISC / NoC1) — faithful copy of relu2_expert_ffn_writer.cpp `gather`:
// S rotating ttnn.Mcast rounds per chunk; in round r member r multicasts its slice (with handshake:
// 7 receiver acks -> data mcast incl. loopback -> flag mcast), the others receive.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t A_LOCAL_TILES = get_named_compile_time_arg_val("slice_tiles");
constexpr uint32_t N_CHUNKS = get_named_compile_time_arg_val("n_chunks");
constexpr uint32_t cb_a_local_id = get_named_compile_time_arg_val("cb_a_local");
constexpr uint32_t cb_a_gathered_id = get_named_compile_time_arg_val("cb_a_gathered");

void kernel_main() {
    constexpr auto amc =
        McastArgs<get_named_compile_time_arg_val("amc_ct_offset"), get_named_compile_time_arg_val("amc_rt_offset")>();
    Noc noc;
    const uint32_t s = get_arg_val<uint32_t>(1);
    CircularBuffer cb_a_local(cb_a_local_id);
    CircularBuffer cb_a_gathered(cb_a_gathered_id);
    auto a_sender = amc.sender(noc);
    auto a_receiver = amc.receiver(noc);
    const uint32_t a_slice_bytes = A_LOCAL_TILES * get_tile_size(cb_a_local_id);
    for (uint32_t n = 0; n < N_CHUNKS; ++n) {
        cb_a_gathered.reserve_back(S * A_LOCAL_TILES);
        const uint32_t gathered_l1 = cb_a_gathered.get_write_ptr();
        cb_a_local.wait_front(A_LOCAL_TILES);
        for (uint32_t r = 0; r < S; ++r) {
            if (r == s) {
                a_sender.send(cb_a_local.get_read_ptr(), gathered_l1 + s * a_slice_bytes, a_slice_bytes);
            } else {
                a_receiver.receive(n * S + r);
            }
        }
        cb_a_local.pop_front(A_LOCAL_TILES);
        cb_a_gathered.push_back(S * A_LOCAL_TILES);
    }
}
