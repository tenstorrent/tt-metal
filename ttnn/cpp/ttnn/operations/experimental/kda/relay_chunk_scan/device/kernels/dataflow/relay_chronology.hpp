// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/chronology.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/dataflow/relay_slab.hpp"

namespace kda_relay {

// Both readers use the same token bounds. Only the relay reader needs the slab index.
struct Chronology {
    static constexpr uint32_t sp_size = get_named_compile_time_arg_val("sp_size");
    static constexpr uint32_t local_rows = get_named_compile_time_arg_val("local_rows");
    static constexpr bool has_actual_end = get_named_compile_time_arg_val("has_actual_end");
    static constexpr auto start_args = TensorAccessorArgs<0>();
    static constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    static constexpr auto index_args =
        TensorAccessorArgs<Slab::enabled ? end_args.next_compile_time_args_offset() : 0>();
    static constexpr uint32_t next_ct =
        Slab::enabled ? index_args.next_compile_time_args_offset() : end_args.next_compile_time_args_offset();
    enum Arg : uint32_t { start_arg, end_arg, rank_arg, next_common = rank_arg + 1 + Slab::enabled };

    kda_chronology::Topology interval;
    uint32_t sp_rank;
    uint32_t position;  // this rank's place in the relay, 0 on the chronologically first rank (the holder)
    uint32_t index;     // the slab index
    bool zero_entry;    // the chunk starts from zeros (a request's head, or no slab entry)

    // Reserves cb_chron and cb_ctl, reads actual_start (word 0 of cb_chron), the slab index and the end into them,
    // and derives the chronology. The caller fills and pushes both.
    Chronology() {
        using namespace config;
        cb_reserve_back(cb_chron, 1);
        cb_reserve_back(cb_ctl, 1);
        const uint32_t chron = get_write_ptr(cb_chron);
        const auto start = TensorAccessor(start_args, get_common_arg_val<uint32_t>(start_arg));
        noc_async_read(start.get_noc_addr(0), chron, sizeof(uint32_t));
        if constexpr (Slab::enabled) {
            const auto slab_index = TensorAccessor(index_args, get_common_arg_val<uint32_t>(rank_arg + 1));
            noc_async_read(slab_index.get_noc_addr(0), chron + Slab::index_word * sizeof(uint32_t), sizeof(uint32_t));
        }
        if constexpr (has_actual_end) {
            const auto end = TensorAccessor(end_args, get_common_arg_val<uint32_t>(end_arg));
            noc_async_read(end.get_noc_addr(0), get_write_ptr(cb_ctl), sizeof(uint32_t));
        }
        noc_async_read_barrier();
        const auto* chron_words = dataflow_kernel_lib::addr_to_l1_ptr(chron);
        sp_rank = get_common_arg_val<uint32_t>(rank_arg);
        const uint32_t actual_start = chron_words[0];
        index = Slab::index(chron);
        const auto topology = kda_chronology::derive(actual_start, sp_rank, sp_size, local_rows);
        interval = has_actual_end ? kda_chronology::derive_interval(
                                        actual_start,
                                        *dataflow_kernel_lib::addr_to_l1_ptr(get_write_ptr(cb_ctl)),
                                        sp_rank,
                                        sp_size,
                                        local_rows)
                                  : topology;
        position = (topology.rank + sp_size - topology.first_rank) % sp_size;
        zero_entry = Slab::zero_entry(actual_start, index);
    }

    bool holder() const { return position == 0; }
};

}  // namespace kda_relay
