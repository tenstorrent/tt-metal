// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"

#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

using namespace tt::data_movement::common;

void kernel_main() {
    constexpr uint32_t num_cluster_experts = get_arg(args::num_cluster_experts);
    constexpr uint32_t num_non_zero_per_device = get_arg(args::num_non_zero_per_device);
    constexpr uint32_t weight_datum_size_bytes = get_arg(args::weight_datum_size_bytes);
    constexpr uint32_t local_weights_page_size_bytes = weight_datum_size_bytes * num_cluster_experts;

    using weight_addr_t = ByteSizeAddressType<weight_datum_size_bytes>::type;

    const auto local_weights_addrgen = TensorAccessor(tensor::local_weights);

    Noc noc;
    Scratchpad<weight_addr_t> local_weights_sp(scratch::local_weights);
    DataflowBuffer routing_weights_dfb(dfb::routing_weights);
    DataflowBuffer local_weights_idxs_dfb(dfb::local_weights_idxs);

    const uint32_t local_weights_l1_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(local_weights_sp.local_mem()));

    {
        // On Quasar DM the zeros are cached stores; releasing the lock writes them to L1 before the NoC scatters.
        const auto local_weights_lock = local_weights_sp.scoped_lock(0, num_cluster_experts);
        fill_with_val<weight_addr_t>(local_weights_l1_addr, num_cluster_experts, 0u);
    }

    routing_weights_dfb.wait_front(1);
    local_weights_idxs_dfb.wait_front(1);

    const uint32_t routing_weights_addr = routing_weights_dfb.get_read_ptr();
    const uint32_t local_weights_idxs_addr = local_weights_idxs_dfb.get_read_ptr();
    auto local_weights_idxs_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(local_weights_idxs_addr);

    for (uint32_t i = 0; i < num_non_zero_per_device; ++i) {
        const uint32_t offset = local_weights_idxs_ptr[i] * weight_datum_size_bytes;
        tt_memmove<false, false, false, weight_datum_size_bytes>(
            noc, local_weights_l1_addr + offset, routing_weights_addr + offset, weight_datum_size_bytes);
    }
    noc.async_write_barrier();

    CoreLocalMem<uint32_t> src(local_weights_l1_addr);
    noc.async_write(
        src,
        local_weights_addrgen,
        local_weights_page_size_bytes,
        {.offset_bytes = 0},
        {.page_id = 0, .offset_bytes = 0});
    // Popped while the output write is in flight: after its barrier they add ~25 ns to the op on BH.
    routing_weights_dfb.pop_front(1);
    local_weights_idxs_dfb.pop_front(1);
    noc.async_write_barrier();
}
