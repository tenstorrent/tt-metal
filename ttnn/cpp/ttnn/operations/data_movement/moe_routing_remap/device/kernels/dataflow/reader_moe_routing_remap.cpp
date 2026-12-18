// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include "api/numeric/bfloat16.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

void kernel_main() {
    constexpr uint32_t num_cluster_experts = get_arg(args::num_cluster_experts);
    constexpr uint32_t num_non_zero_per_device = get_arg(args::num_non_zero_per_device);
    constexpr uint32_t weight_datum_size_bytes = get_arg(args::weight_datum_size_bytes);

    constexpr uint32_t routing_weights_page_size_bytes = weight_datum_size_bytes * num_cluster_experts;

    using weight_addr_t = tt::data_movement::common::ByteSizeAddressType<weight_datum_size_bytes>::type;

    const auto device_weights_count_offset = get_arg(args::device_weights_count_offset);

    const auto routing_weights_addrgen = TensorAccessor(tensor::routing_weights);

    Noc noc;
    DataflowBuffer routing_weights_dfb(dfb::routing_weights);
    DataflowBuffer local_weights_idxs_dfb(dfb::local_weights_idxs);

    routing_weights_dfb.reserve_back(1);
    const uint32_t routing_weights_l1_addr = routing_weights_dfb.get_write_ptr();
    noc.async_read(
        routing_weights_addrgen,
        routing_weights_dfb,
        routing_weights_page_size_bytes,
        {.page_id = 0, .offset_bytes = 0},
        {.offset_bytes = 0});

    local_weights_idxs_dfb.reserve_back(1);
    const uint32_t local_weights_idxs_l1_addr = local_weights_idxs_dfb.get_write_ptr();

    auto routing_weights_ptr = reinterpret_cast<volatile tt_l1_ptr weight_addr_t*>(routing_weights_l1_addr);
    auto local_weight_idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(local_weights_idxs_l1_addr);

    noc.async_read_barrier();
    // Mask off the IEEE-754 sign bit so -0.0 (bf16 0x8000 / fp32 0x80000000) is treated as zero.
    constexpr weight_addr_t magnitude_mask =
        static_cast<weight_addr_t>(static_cast<weight_addr_t>(~weight_addr_t{0}) >> 1);
    for (uint32_t i = 0, weight_offset_count = 0, device_weights_count = 0; i < num_cluster_experts; ++i) {
        const auto& val = routing_weights_ptr[i];
        if ((val & magnitude_mask) != 0) {
            if (weight_offset_count < device_weights_count_offset) {
                ++weight_offset_count;
            } else {
                local_weight_idx_ptr[device_weights_count++] = static_cast<uint16_t>(i);
            }
        }
        if (device_weights_count == num_non_zero_per_device) {
            break;
        }
    }
    routing_weights_dfb.push_back(1);
    local_weights_idxs_dfb.push_back(1);
}
