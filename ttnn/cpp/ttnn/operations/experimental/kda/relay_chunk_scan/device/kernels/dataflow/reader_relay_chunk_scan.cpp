// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/relay_config.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/state_layout.hpp"

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/persistent_counter.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/correction_core.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/dataflow/gate_matmul_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/dataflow/relay_chronology.hpp"

// The chronology (relay_chronology.hpp), from common arg 0.
using Chronology = kda_relay::Chronology<0, 0>;
using namespace kda_relay::config;
constexpr bool raw = get_named_compile_time_arg_val("raw_output");
constexpr uint32_t cores_per_head = get_named_compile_time_arg_val("cores_per_head");
constexpr uint32_t heads_per_column = get_named_compile_time_arg_val("heads_per_column");
constexpr uint32_t core_chunks = get_named_compile_time_arg_val("core_chunks");
constexpr uint32_t first_row = get_named_compile_time_arg_val("first_row");
constexpr uint32_t kt = get_named_compile_time_arg_val("key_tiles");
constexpr uint32_t vt = get_named_compile_time_arg_val("state_value_tiles");
using State = kda_relay::StateLayout<kt, vt>;
constexpr bool streamed = get_named_compile_time_arg_val("streamed");
constexpr auto terms_args = TensorAccessorArgs<Chronology::next_ct>();
constexpr uint32_t state_tiles = State::tiles;
constexpr uint32_t num_chunks = Chronology::local_rows / tt::constants::TILE_HEIGHT;
// The common args after the chronology's: the terms, then the norm weight.
constexpr uint32_t terms_arg = Chronology::next_common;
constexpr uint32_t weight_arg = terms_arg + 1;

// The raw path has no gate or norm accessor in its argument list.
template <uint32_t norm_ct>
inline void load_gate(uint32_t head, uint32_t chunks) {
    constexpr auto weight_args = TensorAccessorArgs<norm_ct>();
    using Gate = kda_gate::Operands<weight_args.next_compile_time_args_offset(), weight_arg + 1>;
    // The head's W for the core's matmul.
    Gate::move_w(head);

    // The norm's scaler and weight.
    if (chunks != 0) {
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_scaler,
            ckernel::PoolType::AVG,
            ckernel::ReduceDim::REDUCE_ROW,
            kt * tt::constants::TILE_WIDTH>();
        const auto weight = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(weight_arg));
        const uint32_t tile = get_tile_size(cb_weight);
        cb_reserve_back(cb_weight, kt);
        for (uint32_t j = 0; j < kt; ++j) {
            noc_async_read_page(j, weight, get_write_ptr(cb_weight) + j * tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_weight, kt);
    }
}

// Every correction core of a head corrects its share of the head's chunks from the seeds its relay core writes into
// it, and moves the head's W for its own matmul and the head's other cores (the writer moves x).
void kernel_main() {
    // Every core takes the same args (common, per device): its head and share follow from its place in the grid.
    const auto self = kda_relay::correction_core<heads_per_column, first_row, cores_per_head>();
    const uint32_t head = self.head;
    const uint32_t place = self.place;
    const uint32_t first_chunk = place * core_chunks;

    const Chronology chronology;
    // This core's valid chunks; those before the reset start from the entry state, the rest from the tail's seed.
    const uint32_t valid = chronology.interval.valid_chunks(0, 1);
    const uint32_t reset = chronology.interval.reset_chunk(0, 1);
    const uint32_t end_chunk = first_chunk + core_chunks < valid ? first_chunk + core_chunks : valid;
    const uint32_t chunks = end_chunk > first_chunk ? end_chunk - first_chunk : 0;
    uint32_t group_chunks = chunks;
    if (reset != 0) {
        group_chunks = reset <= first_chunk ? 0 : (reset - first_chunk < chunks ? reset - first_chunk : chunks);
    }
    // The writer's chronology: this core's chunk count; compute's: its chunk count and how many start from the entry.
    auto* chron_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(Chronology::cb_chron));
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(Chronology::cb_ctl));
    chron_words[0] = chunks;
    cb_push_back(Chronology::cb_chron, 1);
    ctl[0] = chunks;
    ctl[1] = group_chunks;
    cb_push_back(Chronology::cb_ctl, 1);

    if constexpr (!raw) {
        load_gate<terms_args.next_compile_time_args_offset()>(head, chunks);
    }

    // The chunks that start from the entry state. Their terms are in place, or streamed a chunk row at a time: head h's
    // F(0) rows are tile rows h * 2 * num_chunks + chunk of the terms, its F(I) rows num_chunks further.
    const auto stream_terms = [&](uint32_t begin, uint32_t end) {
        const auto terms = TensorAccessor(terms_args, get_common_arg_val<uint32_t>(terms_arg));
        const uint32_t tile = get_tile_size(cb_terms);
        for (uint32_t c = begin; c < end; ++c) {
            const uint32_t zero_page = (head * 2 * num_chunks + first_chunk + c) * kt;
            cb_reserve_back(cb_terms, 2 * kt);
            for (uint32_t j = 0; j < kt; ++j) {
                noc_async_read_page(zero_page + j, terms, get_write_ptr(cb_terms) + j * tile);
                noc_async_read_page(zero_page + num_chunks * kt + j, terms, get_write_ptr(cb_terms) + (kt + j) * tile);
            }
            noc_async_read_barrier();
            cb_push_back(cb_terms, 2 * kt);
        }
    };
    if (!streamed && chunks != 0) {
        cb_reserve_back(cb_terms, 2 * core_chunks * kt);
        cb_push_back(cb_terms, 2 * core_chunks * kt);
    }
    // A seed's tile columns (column-major by tile), as its relay core writes them here: the entry state's are counts
    // 1..vt of the landed semaphore (a program semaphore, zero at launch), the tail's vt + 1..2 vt.
    const uint32_t landed = get_semaphore(landed_semaphore_id);
    const auto receive = [&](uint32_t cb, uint32_t counted) {
        cb_reserve_back(cb, state_tiles);
        for (uint32_t j = 0; j < vt; ++j) {
            kda_counter::wait(landed, counted + j + 1);
            cb_push_back(cb, kt);
        }
    };
    if (group_chunks != 0) {
        receive(cb_seed, 0);
    }
    if constexpr (streamed) {
        stream_terms(0, group_chunks);
    }
    // The separated tail's chunks start from P.
    if (chunks != group_chunks) {
        receive(cb_tail, vt);
    }
    if constexpr (streamed) {
        stream_terms(group_chunks, chunks);
    }
    noc_async_atomic_barrier();
}
