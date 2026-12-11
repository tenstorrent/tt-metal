// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include "api/debug/dprint_pages.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"

#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

void kernel_main() {
    constexpr uint32_t selected_experts_k = get_arg(args::selected_experts_k);
    constexpr uint32_t num_local_experts = get_arg(args::num_local_experts);
    constexpr uint32_t output_mapping_page_size_bytes =
        get_arg(args::output_mapping_page_size_bytes);  // num_local_experts * datum size
    constexpr uint32_t datum_size_bytes = get_arg(args::datum_size_bytes);
    constexpr uint32_t output_reduced_page_size_bytes = get_arg(args::output_reduced_page_size_bytes);
    constexpr uint32_t reduction_size = get_arg(args::reduction_size);

    using data_addr_t = tt::data_movement::common::ByteSizeAddressType<datum_size_bytes>::type;

    const auto start_idx = get_arg(args::start_idx);
    const auto end_idx = get_arg(args::end_idx);
    const auto reduce_start_idx = get_arg(args::reduce_start_idx);

    const auto output_mapping_addrgen = TensorAccessor(tensor::output_mapping);
    const auto output_reduced_addrgen = TensorAccessor(tensor::output_reduced);

    Noc noc;
    DataflowBuffer local_experts_dfb(dfb::local_experts);
    DataflowBuffer metadata_dfb(dfb::metadata);
    DataflowBuffer data_dfb(dfb::data);
    Scratchpad<data_addr_t> output_mapping_sp(scratch::output_mapping);
    Scratchpad<uint16_t> output_reduced_sp(scratch::output_reduced);

    // scratch space for mapping
    const uint32_t output_l1_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(output_mapping_sp.local_mem()));

    // scratch space for reduction
    const uint32_t reduced_l1_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(output_reduced_sp.local_mem()));
    // On Quasar DM, CPU stores to the scratchpads are cached: releasing each lock below writes them to L1
    // before the NoC scatters into the scratchpad or writes it out.
    {
        const auto reduced_lock = output_reduced_sp.scoped_lock(0, num_local_experts);
        tt::data_movement::common::fill_with_val<uint16_t>(reduced_l1_addr, num_local_experts, 0u);
    }
    auto reduced_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(reduced_l1_addr);

    local_experts_dfb.wait_front(1);
    auto local_experts_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(local_experts_dfb.get_read_ptr());

    // reduction_count is advanced only inside the body (see the group-boundary check below) so that the
    // reset and the increment cannot both apply to the same iteration.
    for (uint32_t bs = start_idx, reduce_idx = reduce_start_idx, reduction_count = 0; bs < end_idx; ++bs) {
        metadata_dfb.wait_front(1);
        const uint32_t metadata_l1_addr = metadata_dfb.get_read_ptr();
        auto metadata_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(metadata_l1_addr);

        {
            const auto output_mapping_lock = output_mapping_sp.scoped_lock(0, num_local_experts);
            tt::data_movement::common::fill_with_val<data_addr_t>(output_l1_addr, num_local_experts, 0);
        }

        bool found = false;
        for (uint32_t e = 0; e < num_local_experts; ++e) {
            const auto& expert_idx = local_experts_ptr[e];
            if (ttnn::operations::ccl::common::find_if<uint16_t, selected_experts_k, false>(metadata_ptr, expert_idx)) {
                if (!found) {
                    data_dfb.wait_front(1);
                    const uint32_t data_l1_addr = data_dfb.get_read_ptr();
                    found = true;
                }

                const uint32_t topk_l1_addr = data_dfb.get_read_ptr() + expert_idx * datum_size_bytes;
                const uint32_t output_l1_element_addr = output_l1_addr + e * datum_size_bytes;
                tt::data_movement::common::tt_memmove<false, false, false, datum_size_bytes>(
                    noc, output_l1_element_addr, topk_l1_addr, datum_size_bytes);

                const auto reduced_lock = output_reduced_sp.scoped_lock(e, 1);
                reduced_l1_ptr[e] = 1;
            }
        }
        CoreLocalMem<uint32_t> map_src(output_l1_addr);
        noc.async_write(
            map_src,
            output_mapping_addrgen,
            output_mapping_page_size_bytes,
            {.offset_bytes = 0},
            {.page_id = bs, .offset_bytes = 0});
        // WAR: the next iteration's fill_with_val overwrites output_l1_addr, so the mapping write
        // must finish reading it as source first. A flush (departed) guarantees the source has been
        // read into the NoC and preserves remote-completion overlap; landing is drained once after
        // the loop. Mirrors the reduced-buffer path below.
        noc.async_writes_flushed();

        if (found) {
            data_dfb.pop_front(1);
            found = false;
        }

        if (++reduction_count == reduction_size) {
            CoreLocalMem<uint32_t> red_src(reduced_l1_addr);
            noc.async_write(
                red_src,
                output_reduced_addrgen,
                output_reduced_page_size_bytes,
                {.offset_bytes = 0},
                {.page_id = reduce_idx++, .offset_bytes = 0});
            // WAR on reduced_l1_addr, same as the mapping path: flush (source read) is enough here,
            // final landing is drained after the loop.
            noc.async_writes_flushed();
            {
                const auto reduced_lock = output_reduced_sp.scoped_lock(0, num_local_experts);
                tt::data_movement::common::fill_with_val<uint16_t>(reduced_l1_addr, num_local_experts, 0u);
            }
            reduction_count = 0;
        }

        metadata_dfb.pop_front(1);
    }
    // Final drain: the per-iteration guards above only flush (depart); land all mapping/reduced
    // writes before the kernel returns so the downstream op can't read not-yet-landed output.
    noc.async_write_barrier();
    local_experts_dfb.pop_front(1);
}
