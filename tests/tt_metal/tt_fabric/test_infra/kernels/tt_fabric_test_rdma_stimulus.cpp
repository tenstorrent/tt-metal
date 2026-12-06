// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Source side of host RDMA flows. Has no fabric connection: for each flow it fills a ring in its own L1 with the test
// pattern and publishes how many requests are ready (wrptr). The host has the host_rdma service send them and
// publishes how many have completed (rdptr), which frees their slots.
//
// Runtime args: {local args address, result buffer address, flow state address, number of flows}.
// Local args: STIMULUS_FLOW_ARG_WORDS words per flow (kernels/tt_fabric_test_pattern.hpp).

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_fabric_test_pattern.hpp"

using namespace tt::tt_fabric::fabric_tests;

namespace {

struct Flow {
    uint32_t num_requests;
    uint32_t seed;
    uint32_t request_bytes;
    uint32_t ring_base;
    uint32_t ring_bytes;
    volatile tt_l1_ptr uint32_t* wrptr;
    volatile tt_l1_ptr uint32_t* rdptr;
    uint32_t generated;
    uint32_t offset;
};

// Word i of a request is seed + i, as the receiver expects of every packet.
inline void fill(uint32_t address, uint32_t num_bytes, uint32_t seed) {
    auto* words = reinterpret_cast<tt_l1_ptr uint32_t*>(address);
    const uint32_t num_words = num_bytes / sizeof(uint32_t);
    for (uint32_t i = 0; i < num_words; i++) {
        words[i] = seed + i;
    }
}

}  // namespace

void kernel_main() {
    size_t rt_args_idx = 0;
    const uint32_t local_args_address = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t result_buffer_address = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t flow_state_address = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t num_flows = get_arg_val<uint32_t>(rt_args_idx++);

    auto* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_buffer_address);
    results[TT_FABRIC_WORD_CNT_INDEX] = 0;
    results[TT_FABRIC_WORD_CNT_INDEX + 1] = 0;
    results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_STARTED;

    const auto* local_args = reinterpret_cast<const tt_l1_ptr uint32_t*>(local_args_address);
    auto* flows = reinterpret_cast<Flow*>(flow_state_address);
    for (uint32_t i = 0; i < num_flows; i++) {
        const uint32_t* args = local_args + (i * STIMULUS_FLOW_ARG_WORDS);
        Flow& flow = flows[i];
        flow.num_requests = args[0];
        flow.seed = args[1];
        flow.request_bytes = args[2];
        flow.ring_base = args[3];
        flow.ring_bytes = args[4];
        flow.wrptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args[5]);
        flow.rdptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args[6]);
        flow.generated = 0;
        flow.offset = 0;
    }

    // Runs until the host has completed every request of every flow, or tells the kernel to stop.
    uint32_t total_generated = 0;
    bool aborted = false;
    bool requests_left = num_flows > 0;
    while (requests_left && !aborted) {
        requests_left = false;
        for (uint32_t i = 0; i < num_flows; i++) {
            Flow& flow = flows[i];
            invalidate_l1_cache();
            const uint32_t completed = *flow.rdptr;
            if (completed == STIMULUS_ABORT) {
                aborted = true;
                break;
            }
            if (completed < flow.num_requests) {
                requests_left = true;
            }
            const uint32_t slots = flow.ring_bytes / flow.request_bytes;
            if (flow.generated == flow.num_requests || flow.generated - completed >= slots) {
                continue;
            }

            fill(flow.ring_base + flow.offset, flow.request_bytes, flow.seed);
            flow.seed = prng_next(flow.seed);
            flow.offset += flow.request_bytes;
            if (flow.offset + flow.request_bytes > flow.ring_bytes) {
                flow.offset = 0;
            }
            // Published after the request's data is in L1.
            flow.generated++;
            *flow.wrptr = flow.generated;
            total_generated++;
        }
    }

    results[TT_FABRIC_WORD_CNT_INDEX] = total_generated;
    results[TT_FABRIC_STATUS_INDEX] = aborted ? TT_FABRIC_STATUS_TIMEOUT : TT_FABRIC_STATUS_PASS;
}
