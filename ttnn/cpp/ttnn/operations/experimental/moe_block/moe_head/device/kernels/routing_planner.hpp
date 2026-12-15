// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routing exchange's planner (routing_planner::plan), parametrized by the named compile-time args routing_planner_*
// and routing_exchange_* (head_named_args.hpp; head_router_program.cpp planner_args_named / routing_args). The host's
// kernels that run a planner instance - router_input_feeder, router_output_writer, routing_planner_core - include it:
// the padded chunk's args and metadata read (padded_chunk), then the planner - routing_planner::read_planner_args once
// in kernel_main, routing_planner::plan per row block. Earlier blocks only synchronize the chips.
// Only the final block uses the planner region. routing_planner_none disables the
// planner code (a PlannerArgs with nothing in it, a plan that does nothing). The routing kernels' DRAM tensors are
// routing_accessors.hpp's.
#pragma once

#include <cstdint>
#include <type_traits>
#include "api/tensor/tensor_accessor.h"
#include "api/alignment.h"
// (the entries' / table rows' fields, the planner's limits and the 64 B alignment, shared with the host)
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_named_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/routing_accessors.hpp"
// (every kernel's args: moe_block_args, read once in kernel_main; row_block::is_last for the per-block planner)
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/combine_plan_words.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/routing_placement.hpp"

FORCE_INLINE RouterPaddingArgs read_router_padding_args(const volatile tt_l1_ptr uint32_t* args) {
    return RouterPaddingArgs{read_padded_forward_args(args), args[5], args[6], args[7], args[8]};
}
// issue only - noc_async_read_barrier + invalidate_l1_cache before reading them: the metadata words into metadata_l1,
// or actual_start's 16 B into metadata_l1 and actual_end's into metadata_l1 + 64 (metadata_l1: padded_metadata_slot)
FORCE_INLINE void padded_metadata_read(const PaddedForwardArgs& args, uint32_t metadata_l1) {
    if constexpr (kPaddedForwardMetadata) {
        constexpr uint32_t bytes = kPaddedForwardChunks == 1 ? 16 : (4 * (2 + 3 * kPaddedForwardChunks) + 15) / 16 * 16;
        noc_async_read(
            TensorAccessor(routing_accessors::start, args.metadata_address, 64).get_noc_addr(0), metadata_l1, bytes);
    } else {
        noc_async_read(
            TensorAccessor(routing_accessors::start, args.metadata_address, 64).get_noc_addr(0), metadata_l1, 16);
        noc_async_read(
            TensorAccessor(routing_accessors::end, args.actual_end_address, 64).get_noc_addr(0), metadata_l1 + 64, 16);
    }
}

namespace routing_planner {
// (the routing rows' and the slots' accessor args: positional compile-time args, from the named arg's offset)
constexpr auto routing_rows_accessor_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kRoutingPlannerAccessorsOffset)>();
constexpr auto slots_accessor_args = TensorAccessorArgs<routing_rows_accessor_args.next_compile_time_args_offset()>();

// (no instance on this kernel's cores: nothing to hold)
struct NoPlannerArgs {};
using PlannerArgs = std::conditional_t<none, NoPlannerArgs, InstanceArgs>;
// (kernel_main, once) planner_args: the planner's first arg (moe_block_args::arg_pointer); padding_args: common arg [2]
// (moe_block_args::common_pointer(2) - read with padded_chunk only)
FORCE_INLINE auto read_planner_args(
    [[maybe_unused]] const volatile tt_l1_ptr uint32_t* planner_args,
    [[maybe_unused]] const volatile tt_l1_ptr uint32_t* padding_args) {
    if constexpr (none) {
        return NoPlannerArgs{};
    } else {
        InstanceArgs args;
        args.words = planner_args;
        args.routing_rows_address = planner_args[0];
        args.slots_address = planner_args[1];
        args.calls_word_address = planner_args[4];
        args.counts_address = planner_args[5];
        args.regions_address = planner_args[6];
        args.token_index_address = planner_args[7];
        args.table_address = planner_args[8];
        args.plan_address = planner_args[9];
        args.instance = planner_args[InstanceArgs::instance_at];
        args.my_chip = ROUTING_PLANNER_MY_CHIP;
        args.my_first_expert = args.my_chip * experts_per_chip;
        args.chip_ports = ROUTING_PLANNER_PORTS;
        args.served_ports = ROUTING_PLANNER_NUM_PORTS;
        args.go_semaphore = planner_args[args.semaphores_at()];
        args.parts_semaphore = planner_args[args.semaphores_at() + 1];
        args.exchange_semaphore = planner_args[args.semaphores_at() + 2];
        args.planner_helper = planner_args[args.semaphores_at() + 3];
        if constexpr (padded_chunk) {
            args.padding = read_router_padding_args(padding_args);
        }
        return args;
    }
}

// Step 6 works entirely in L1 after the BRISC reads the headers and runs. The
// two RISCs own disjoint rows, partitioned by expert or by token slice.
// (the router output writer: my NCRISC's polled word, if the host made it my planner helper - a template: with
// routing_planner_none the planner args are empty)
template <typename Args>
FORCE_INLINE void set_planner_helper_word(Args& args, [[maybe_unused]] uint32_t word_address) {
    if constexpr (!none) {
        if (args.planner_helper) {
            args.planner_helper_word = word_address;
        }
    }
}

inline bool has_helper(const NoPlannerArgs&) { return false; }
inline bool has_helper(const InstanceArgs& args) { return args.planner_helper_word != 0; }

struct TokenRows {
    uint32_t base, first_row, owner_rows, block_rows;
    PaddedRows rows;
    bool all_real;

    bool real(uint32_t token) const {
        if constexpr (padded_chunk) {
            return all_real || rows.real(first_row + (token / owner_rows) * block_rows + token % owner_rows);
        }
        return true;
    }

    const uint32_t* operator[](uint32_t token) const {
        return reinterpret_cast<const uint32_t*>(
            base + (token / tokens_per_page) * page_stride + (token % tokens_per_page) * row_bytes);
    }
};

// The two writers fill disjoint ends of each expert's run. Reverse the pair
// order AND the order within pairs so repeated picks of a folded expert keep
// the original (token, k) ordering, even when they straddle a pair boundary.
template <bool reverse>
FORCE_INLINE void stage_entries(
    const TokenRows& rows, uint32_t begin, uint32_t end, uint32_t* staging, uint16_t* cursors) {
    namespace words = moe_head_routing_words;
    for (uint32_t i = 0; i < end - begin; ++i) {
        const uint32_t token = reverse ? end - 1 - i : begin + i;
        if (!rows.real(token)) {
            continue;
        }
        const uint32_t* row = rows[token];
        auto put = [&](uint32_t expert, uint32_t weight) __attribute__((always_inline)) {
            const uint32_t slot = reverse ? --cursors[expert] : cursors[expert]++;
            staging[slot] = words::kEntryToken.pack(token) | words::kEntryExpert.pack(expert % experts_per_chip) |
                            words::kEntryWeight.pack(weight & words::kEntryWeight.mask());
        };
        for (uint32_t j = 0; j < top_k / 2; ++j) {
            const uint32_t pair = reverse ? top_k / 2 - 1 - j : j;
            const uint32_t ids = row[pair], weights = row[top_k / 2 + pair];
            if constexpr (reverse) {
                put(ids >> 16, weights >> 16);
                put(ids & 0xffff, weights);
            } else {
                put(ids & 0xffff, weights);
                put(ids >> 16, weights >> 16);
            }
        }
    }
}

// Step 3 borrows the incoming header space until both writers have finished.
struct Outgoing {
    TokenRows rows;
    uint32_t staging, prefix, begin, end;
    uint32_t staged_at[num_chips];
};
static_assert(none || sizeof(Outgoing) <= num_chips * header_bytes);

inline void stage_back(const Outgoing& job, uint16_t* cursors) {
    for (uint32_t chip = 0; chip < num_chips; ++chip) {
        const auto* prefix = reinterpret_cast<const uint16_t*>(job.prefix + chip * instance_block_bytes);
        const uint32_t base = (job.staged_at[chip] - job.staging) / 4;
        for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
            cursors[chip * experts_per_chip + expert] = base + prefix[expert + 1];
        }
    }
    stage_entries<true>(job.rows, job.begin, job.end, reinterpret_cast<uint32_t*>(job.staging), cursors);
}

// The NCRISC helps twice in the final block. Clear the
// mailbox after staging, then wait for the placement task in the same word.
inline void planner_helper(uint32_t word_address) {
    if constexpr (!none) {
        if (routing_exchange::barrier_only()) {
            return;
        }
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word_address);
        while (*word == 0) {
            invalidate_l1_cache();
        }
        alignas(4) uint16_t local_counters[local_counter_words];
        set_l1_data_cache<true>();
        invalidate_l1_cache();
        stage_back(*reinterpret_cast<const Outgoing*>(*word), local_counters);
        asm volatile("fence" ::: "memory");
        set_l1_data_cache<false>();
        *word = 0;
        while (*word == 0) {
            invalidate_l1_cache();
        }
        // Placement rereads the same source runs for counting and scattering.
        set_l1_data_cache<true>();
        Step6Block* block = reinterpret_cast<Step6Block*>(*word);
        *word = 0;
        invalidate_l1_cache();
        uint32_t injections[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const InstanceArgs args = block->args;
        uint32_t expert_regions[experts_per_chip];
        for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
            expert_regions[expert] = block->expert_regions[expert];
        }
        step6_range(
            args,
            block->region_base,
            block->first_expert,
            block->first_row,
            expert_regions,
            block->range_first,
            block->range_end,
            block->split_by_token ? instances / 2 : instances,
            block->split_by_token,
            injections,
            local_counters);
        for (uint32_t i = 0; i < 8; ++i) {
            block->injections[i] = injections[i];
        }
        asm volatile("fence" ::: "memory");
        set_l1_data_cache<false>();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&block->done) = 1;
    }
}

FORCE_INLINE void plan_instance(const InstanceArgs& args, uint32_t region_base) {
    const uint32_t instance = args.instance;
    volatile tt_l1_ptr uint32_t* calls = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.calls_word_address);
    const uint32_t parity = calls[0] & 1;
    calls[0] = calls[0] + 1;
    auto notify_ports = [&]() {
        for (uint32_t port = 0; port < args.served_ports; ++port) {
            noc_semaphore_inc(get_noc_addr(args.port_x(port), args.port_y(port), args.port_semaphore(port)), 1);
        }
    };
    // Each call, including a barrier, consumes one parity slot on every chip.
    auto wait_for_arrivals = [&]() {
        DeviceZoneScopedN("SE-RPWAIT");
        if (instance == 0) {
            const uint32_t arrival_counter = args.arrival_counter(parity);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_counter), num_chips);
            noc_semaphore_inc(get_noc_addr(arrival_counter), 0u - num_chips);
            for (uint32_t other = 1; other < instances; ++other) {
                noc_semaphore_inc(get_noc_addr(args.instance_x(other), args.instance_y(other), args.go_semaphore), 1);
            }
        } else {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.go_semaphore), 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.go_semaphore) = 0;
        }
    };
    // The router still owns its scratch until the final block. Earlier blocks
    // use only the port counters and never touch the planner region.
    if (routing_exchange::barrier_only()) {
        notify_ports();
        wait_for_arrivals();
        noc_async_atomic_barrier();
        return;
    }
    // (the RISC's L1 data cache - off by default: every L1 load is then ~10+ cycles; write-through, so only NoC
    // arrivals need the invalidations this kernel already does; off again before returning, for the firmware)
    set_l1_data_cache<true>();

    // Fetch the pages covering this instance's contiguous range first, including any shared edge pages.
    const uint32_t first_token = instance * planner_tokens / instances;
    const uint32_t end_token = (instance + 1) * planner_tokens / instances;
    const uint32_t first_page = first_token / tokens_per_page;
    const uint32_t end_page = (end_token + tokens_per_page - 1) / tokens_per_page;
    auto prefetch_pages = [&](uint32_t start, uint32_t end) {
        const auto routing_rows = TensorAccessor(routing_rows_accessor_args, args.routing_rows_address, page_bytes);
        for (uint32_t page = start; page < end; ++page) {
            noc_async_read(
                routing_rows.get_noc_addr(page),
                region_base + layout.routing_rows_offset + page * page_stride,
                page_bytes);
        }
    };
    prefetch_pages(first_page, end_page);
    // (padded_chunk: a padded chunk's actual_start / actual_end, into want_offset: local scratch of step 4 - nothing
    // writes it before)
    [[maybe_unused]] uint32_t metadata_l1 = 0;
    static_assert(align_64(128 * owned_accumulators_max) >= 128, "the scalars' slots: 64 B aligned in want, 128 B");
    if constexpr (padded_chunk) {
        metadata_l1 = padded_metadata_slot(region_base + layout.want_offset);
        padded_metadata_read(args.padding.forward, metadata_l1);
    }
    alignas(4) uint16_t local_counters[local_counter_words];  // (local memory: entries per global expert, then cursors;
                                                              // later per (my expert, token))
    for (uint32_t i = 0; i < global_experts; ++i) {
        local_counters[i] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const RouterPaddingArgs& padding = args.padding;
    PaddedRows padded_rows{};
    bool all_real = true;
    if constexpr (padded_chunk) {
        padded_rows = padded_rows_of(metadata_l1, padding.forward);
        // A packed forward can have no padding on this chip. Check each owned range once so
        // counting, staging and home routing can skip the per-token row mapping in that case.
        uint32_t first = padding.first_block_first_row;
        for (uint32_t t = 0; t < planner_tokens; t += padding.owner_rows, first += padding.block_rows) {
            if (padded_rows.count(first, padding.owner_rows) != padding.owner_rows) {
                all_real = false;
                break;
            }
        }
    }
    const TokenRows rows{
        region_base + layout.routing_rows_offset,
        padding.first_block_first_row,
        padding.owner_rows,
        padding.block_rows,
        padded_rows,
        all_real};

    // Steps 1-3 only touch our range. Overlap the remaining reads with counting and packet staging.
    prefetch_pages(end_page, layout.pages);
    prefetch_pages(0, first_page);
    // (1) Split the input into contiguous token ranges. The receiving planner
    // can finish one range at a time in token order. Step 4 still owns whole
    // accumulators, independently of how the entries travel.
    for (uint32_t token = first_token; token < end_token; ++token) {
        if (!rows.real(token)) {
            continue;
        }
        const uint32_t* row = rows[token];
        for (uint32_t pair = 0; pair < top_k / 2; ++pair) {
            const uint32_t expert_pair = row[pair];
            ++local_counters[expert_pair & 0xFFFF];
            ++local_counters[expert_pair >> 16];
        }
    }
    // (2) Form the per-expert header and destination totals in one pass. Even if all entries
    // target one destination, the sum in either 16-bit lane cannot carry into the other.
    static_assert(planner_tokens * top_k < 65536, "packed destination counts");
    constexpr uint32_t packed_total_words = (experts_per_chip + 1) / 2;
    uint32_t* my_totals = reinterpret_cast<uint32_t*>(region_base + layout.my_totals_offset);
    for (uint32_t destination = 0; destination < num_chips; ++destination) {
        auto* counts = reinterpret_cast<uint32_t*>(
            region_base + layout.expert_counts_offset + destination * expert_count_block_bytes);
        const uint16_t* local = local_counters + destination * experts_per_chip;
        uint32_t sum = 0;
        for (uint32_t expert = 0; expert < experts_per_chip / 2; ++expert) {
            const uint32_t pair = local[2 * expert] | (static_cast<uint32_t>(local[2 * expert + 1]) << 16);
            counts[expert] = pair;
            sum += pair;
        }
        if constexpr (experts_per_chip % 2 != 0) {
            counts[experts_per_chip / 2] = local[experts_per_chip - 1];
            sum += local[experts_per_chip - 1];
        }
        for (uint32_t i = packed_total_words; i < expert_count_block_bytes / 4; ++i) {
            counts[i] = 0;
        }
        my_totals[destination] = (sum & 0xffff) + (sum >> 16);
    }
    for (uint32_t other = 0; other < instances; ++other) {
        noc_async_write(
            region_base + layout.my_totals_offset,
            get_noc_addr(
                args.instance_x(other),
                args.instance_y(other),
                args.instance_base(other) + layout.instance_totals_offset + instance * num_chips * 4),
            num_chips * 4);
    }
    {  // my per-expert counts of destination d to its owner instance d % instances (slot `instance`): the owner sums
       // the instances' slices into the packet header's totals - the sender then only sends
        for (uint32_t destination = 0, owner = 0; destination < num_chips;
             ++destination, owner = owner + 1 == instances ? 0 : owner + 1) {
            noc_async_write(
                region_base + layout.expert_counts_offset + destination * expert_count_block_bytes,
                get_noc_addr(
                    args.instance_x(owner),
                    args.instance_y(owner),
                    args.instance_base(owner) + layout.count_slices_offset +
                        ((destination / instances) * instances + instance) * expert_count_block_bytes),
                expert_count_block_bytes);
        }
    }
    noc_async_write_barrier();
    for (uint32_t other = 0; other < instances; ++other) {
        if (other != instance) {
            noc_semaphore_inc(get_noc_addr(args.instance_x(other), args.instance_y(other), args.exchange_semaphore), 1);
        }
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.exchange_semaphore), instances - 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.exchange_semaphore) = 0;
    invalidate_l1_cache();
    // (3) my entries sorted by global expert into staging (each destination's run aligned as its place in the packet,
    // mod 16), straight into the port cores' packet buffers
    const uint32_t* instance_totals = reinterpret_cast<const uint32_t*>(region_base + layout.instance_totals_offset);
    {
        uint32_t packet_offset[num_chips], staged_at[num_chips];
        uint32_t staging_pointer = region_base + layout.staging_offset;
        for (uint32_t destination = 0; destination < num_chips; ++destination) {
            uint32_t entries_before = 0;  // (the earlier instances' entries for this destination)
            for (uint32_t other = 0; other < instance; ++other) {
                entries_before += instance_totals[other * num_chips + destination];
            }
            packet_offset[destination] = header_bytes + 4 * entries_before;
            staging_pointer += (packet_offset[destination] - staging_pointer) & 15u;
            staged_at[destination] = staging_pointer;
            uint16_t* prefix =
                reinterpret_cast<uint16_t*>(region_base + layout.prefix_offset + destination * instance_block_bytes);
            uint32_t count = 0, staging_word = (staging_pointer - (region_base + layout.staging_offset)) / 4;
            for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
                prefix[expert] = static_cast<uint16_t>(count);
                const uint32_t entries = local_counters[destination * experts_per_chip + expert];
                local_counters[destination * experts_per_chip + expert] =
                    static_cast<uint16_t>(staging_word);  // (cursor: word index in the staging)
                staging_word += entries;
                count += entries;
            }
            prefix[experts_per_chip] = static_cast<uint16_t>(count);
            staging_pointer += 4 * count;
        }
        uint32_t* staging = reinterpret_cast<uint32_t*>(region_base + layout.staging_offset);
        auto* helper = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.planner_helper_word);
        // Fill opposite ends of each run in parallel. The BRISC also sums the
        // packet headers while the helper reconstructs the end cursors.
        const uint32_t split_token = helper ? end_token - (end_token - first_token) / 2 : end_token;
        if (helper) {
            auto* job = reinterpret_cast<Outgoing*>(region_base + layout.headers_offset);
            job->rows = rows;
            job->staging = region_base + layout.staging_offset;
            job->prefix = region_base + layout.prefix_offset;
            job->begin = split_token;
            job->end = end_token;
            for (uint32_t chip = 0; chip < num_chips; ++chip) {
                job->staged_at[chip] = staged_at[chip];
            }
            asm volatile("fence" ::: "memory");
            *helper = reinterpret_cast<uint32_t>(job);
        }
        stage_entries<false>(rows, first_token, split_token, staging, local_counters);
        for (uint32_t destination = instance; destination < num_chips;
             destination += instances) {  // (my destinations' header totals: the instances' counts, two 16-bit lanes
                                          // a word - a lane's sum <= the destination's entries <= tokens top_k)
            const uint32_t* slice_counts = reinterpret_cast<const uint32_t*>(
                region_base + layout.count_slices_offset +
                (destination / instances) * instances * expert_count_block_bytes);
            uint32_t* totals = reinterpret_cast<uint32_t*>(
                region_base + layout.header_totals_offset + (destination / instances) * expert_count_block_bytes);
            for (uint32_t i = 0; i < expert_count_block_bytes / 4; ++i) {
                uint32_t sum = 0;
                for (uint32_t slice = 0; slice < instances; ++slice) {
                    sum += slice_counts[slice * (expert_count_block_bytes / 4) + i];
                }
                totals[i] = sum;
            }
        }
        if (helper) {
            while (*helper) {
                invalidate_l1_cache();
            }
            invalidate_l1_cache();
        }
        for (uint32_t destination = 0; destination < num_chips; ++destination) {
            const uint32_t x = args.destination_x(destination), y = args.destination_y(destination);
            const uint32_t packet_buffer = args.destination_buffer(destination);  // (the port's CB 0: the same base)
            if (my_totals[destination]) {
                noc_async_write(
                    staged_at[destination],
                    get_noc_addr(x, y, packet_buffer + packet_offset[destination]),
                    4 * my_totals[destination]);
            }
            noc_async_write(
                region_base + layout.prefix_offset + destination * instance_block_bytes,
                get_noc_addr(x, y, packet_buffer + 64 + expert_count_block_bytes + instance * instance_block_bytes),
                instance_block_bytes);
            noc_inline_dw_write(get_noc_addr(x, y, packet_buffer + 4 * instance), my_totals[destination]);
            if (destination % instances == instance) {
                noc_async_write(
                    region_base + layout.header_totals_offset + (destination / instances) * expert_count_block_bytes,
                    get_noc_addr(x, y, packet_buffer + 64),
                    expert_count_block_bytes);
            }
        }
        noc_async_write_barrier();
        notify_ports();
    }
    // Home routing can read any token, including pages prefetched outside our range.
    noc_async_read_barrier();
    invalidate_l1_cache();
    // (4) while the packets fly: my home tokens' rows (local: I am their home) - n_local / want / n_ret; want rows
    // straight to the plan, n_local to instance 0
    uint32_t returns_by_port[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // (n_ret)
    {
        uint32_t* want_rows = reinterpret_cast<uint32_t*>(region_base + layout.want_offset);
        const auto plan_accessor =
            TensorAccessor(routing_accessors::plan, args.plan_address, moe_block_plan_words::kPlanBytes);
        for (uint32_t i = 0, accumulator = instance; accumulator < accumulators; ++i, accumulator += instances) {
            uint32_t want[num_chips];
            for (uint32_t source = 0; source < num_chips; ++source) {
                want[source] = 0;
            }
            for (uint32_t token = accumulator; token < planner_tokens; token += accumulators) {
                if (!rows.real(token)) {
                    continue;
                }
                const uint32_t* row = rows[token];
                for (uint32_t pair = 0; pair < top_k / 2; ++pair) {
                    const uint32_t expert_pair = row[pair];
                    const uint32_t first_source = (expert_pair & 0xFFFF) / experts_per_chip,
                                   second_source = (expert_pair >> 16) / experts_per_chip;
                    ++want[first_source];
                    ++want[second_source];
                }
            }
            // All returns from one source to this accumulator take the same link.
            const uint32_t local_entries = want[args.my_chip];
            want[args.my_chip] = 0;
            for (uint32_t source = 0; source < num_chips; ++source) {
                if (want[source]) {
                    const uint32_t link = (accumulator + source + args.my_chip) % links;
                    returns_by_port[args.link_port(args.first_hop(source) * 2 + link)] += want[source];
                }
            }
            for (uint32_t source = 0; source < moe_block_plan_words::kMaxChips; ++source) {
                want_rows[i * 32 + source] = source < num_chips ? want[source] : 0;
            }
            noc_async_write(
                region_base + layout.want_offset + i * 128,
                plan_accessor.get_noc_addr(0) +
                    (moe_block_plan_words::kPlanWant + accumulator * moe_block_plan_words::kMaxChips) * 4,
                128);
            noc_inline_dw_write(
                get_noc_addr(
                    args.instance_x(0),
                    args.instance_y(0),
                    args.instance_base(0) + layout.plan_offset + (moe_block_plan_words::kPlanNloc + accumulator) * 4),
                local_entries);
        }
    }
    // (5) Wait for this parity before reading the slots.
    wait_for_arrivals();
    // (6) the headers (every expert's total -> regions; my experts: a contiguous range balanced by rows), then every
    // packet's entries
    const auto slots = TensorAccessor(slots_accessor_args, args.slots_address, slot_bytes);
    // (a packet's source: other chips' land in my DRAM slot parity num_chips + source through the fabric router's NOC1
    // endpoint - I run on NOC1, the same port. My own chip's packet is written into its slot by its port core's sender
    // on that core's NoC - possibly NOC0, the other port - so I read it from the sender's packet buffer in L1 instead:
    // final once its arrival is counted, and not rewritten before every instance is past this call (the step-2
    // exchange of the next))
    auto packet_source = [&](uint32_t source) -> uint64_t {
        return source == args.my_chip ? get_noc_addr(
                                            args.destination_x(args.my_chip),
                                            args.destination_y(args.my_chip),
                                            args.destination_buffer(args.my_chip))
                                      : slots.get_noc_addr(parity * num_chips + source);
    };
    for (uint32_t source = 0; source < num_chips; ++source) {
        noc_async_read(
            packet_source(source), region_base + layout.headers_offset + source * header_bytes, header_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t expert_totals[experts_per_chip], expert_regions[experts_per_chip];
    // (every expert's total over the headers: two 16-bit lanes a word - a lane's sum <= num_chips tokens, one entry a
    // token)
    static_assert(num_chips * planner_tokens < 65536, "packed expert totals");
    uint32_t packed_totals[packed_total_words];
    for (uint32_t i = 0; i < packed_total_words; ++i) {
        packed_totals[i] = 0;
    }
    for (uint32_t source = 0; source < num_chips; ++source) {
        const uint32_t* header_totals = reinterpret_cast<const uint32_t*>(
            region_base + layout.headers_offset + source * header_bytes +
            64);  // (experts_per_chip uint16: expert_count_block_bytes >= 2 packed_total_words words)
        for (uint32_t i = 0; i < packed_total_words; ++i) {
            packed_totals[i] += header_totals[i];
        }
    }
    for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
        expert_totals[expert] = (packed_totals[expert / 2] >> (16 * (expert & 1))) & 0xFFFF;
    }
    uint32_t region_end = 0, total_entries = 0;  // (the chip's rows, its experts' regions padded to 32; its entries)
    for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
        total_entries += expert_totals[expert];
        expert_regions[expert] = region_end;
        region_end += (expert_totals[expert] + 31) / 32 * 32;
    }
    // my experts: from boundary `instance` to instance + 1 - boundary j the expert boundary nearest j total_entries /
    // instances entries (whole experts: the nearest, not the next - an instance's work is its entries)
    auto expert_boundary = [&](uint32_t boundary) __attribute__((always_inline)) -> uint32_t {
        if (boundary == 0) {
            return 0;
        }
        if (boundary >= instances) {
            return experts_per_chip;
        }
        for (uint32_t expert = 0, entries_before = 0; expert < experts_per_chip; ++expert) {
            const uint32_t entries_through = entries_before + expert_totals[expert];
            if (entries_through * instances >= boundary * total_entries) {
                return 2 * boundary * total_entries <= (entries_before + entries_through) * instances ? expert
                                                                                                      : expert + 1;
            }
            entries_before = entries_through;
        }
        return experts_per_chip;
    };
    const uint32_t first_expert = expert_boundary(instance), end_expert = expert_boundary(instance + 1);
    const uint32_t first_row = first_expert < experts_per_chip ? expert_regions[first_expert] : region_end,
                   end_row = end_expert < experts_per_chip ? expert_regions[end_expert] : region_end;
    // The run pointers always refer to the start of a slice. Placement applies
    // the expert prefixes to those pointers, regardless of how much we read.
    uint32_t* runs = reinterpret_cast<uint32_t*>(region_base + layout.runs_offset);
    {
        uint32_t entries_read = 0, read_pointer = region_base + layout.entries_offset;
        for (uint32_t source = 0; source < num_chips; ++source) {
            const uint32_t header = region_base + layout.headers_offset + source * header_bytes;
            const uint32_t* slice_totals = reinterpret_cast<const uint32_t*>(header);
            // If the whole chip's entries fit this planner, fetch each source's
            // payload in one read. The per-slice alignment allowance in runs_offset
            // covers rounding up once per source. Empty slices have equal prefixes.
            if (total_entries <= layout.entries_capacity) {
                uint32_t source_entries = 0;
                for (uint32_t slice = 0; slice < instances; ++slice) {
                    runs[source * instances + slice] = read_pointer + 4 * source_entries;
                    source_entries += slice_totals[slice];
                }
                if (source_entries) {
                    const uint32_t bytes = align(4 * source_entries, moe_head_alignment::kAlignBytes);
                    noc_async_read(packet_source(source) + header_bytes, read_pointer, bytes);
                    read_pointer += bytes;
                }
                continue;
            }
            // A busy chip can exceed one planner's capacity. Read only our
            // experts in each slice, preserving the source's 64-byte alignment.
            for (uint32_t slice = 0, slice_first = 0; slice < instances; slice_first += slice_totals[slice], ++slice) {
                const uint16_t* prefix = reinterpret_cast<const uint16_t*>(
                    header + 64 + expert_count_block_bytes + slice * instance_block_bytes);
                const uint32_t first_entry = slice_first + prefix[first_expert],
                               entries = prefix[end_expert] - prefix[first_expert];
                runs[source * instances + slice] = 0;
                if (!entries || entries_read + entries > layout.entries_capacity) {
                    continue;  // (past the worst case: dropped - region_end > rows_capacity or the plan's over flag)
                }
                constexpr uint32_t kAlignBytes = moe_head_alignment::kAlignBytes;
                const uint32_t source_offset = header_bytes + 4 * first_entry,
                               aligned_offset = source_offset & ~(kAlignBytes - 1),
                               length = align(source_offset - aligned_offset + 4 * entries, kAlignBytes);
                noc_async_read(packet_source(source) + aligned_offset, read_pointer, length);
                runs[source * instances + slice] =
                    read_pointer + (source_offset - aligned_offset) - 4 * prefix[first_expert];
                read_pointer += length;
                entries_read += entries;
            }
        }
    }
    // my experts' counts / regions (instance 0: the 64-byte span of the page that holds them, the rest of the span
    // other chips' experts: zero) - now, under the entries' reads and the fill
    const uint32_t span_first = (args.my_first_expert * 4) & ~(moe_head_alignment::kAlignBytes - 1),
                   span_end = align((args.my_first_expert + experts_per_chip) * 4, moe_head_alignment::kAlignBytes);
    if (instance == 0) {
        uint32_t* counts = reinterpret_cast<uint32_t*>(region_base + layout.counts_offset);
        uint32_t* regions = reinterpret_cast<uint32_t*>(region_base + layout.regions_offset);
        for (uint32_t i = 0; i < (span_end - span_first) / 4; ++i) {
            counts[i] = regions[i] = 0;
        }
        for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
            counts[args.my_first_expert + expert - span_first / 4] = expert_totals[expert];
            regions[args.my_first_expert + expert - span_first / 4] = expert_regions[expert];
        }
        noc_async_write(
            region_base + layout.counts_offset,
            TensorAccessor(routing_accessors::counts, args.counts_address, global_experts * 4).get_noc_addr(0) +
                span_first,
            span_end - span_first);
        noc_async_write(
            region_base + layout.regions_offset,
            TensorAccessor(routing_accessors::regions, args.regions_address, global_experts * 4).get_noc_addr(0) +
                span_first,
            span_end - span_first);
    }
    const uint32_t capped_end_row = end_row < layout.rows_capacity ? end_row : layout.rows_capacity,
                   written_end_row = capped_end_row < first_row + layout.instance_rows
                                         ? capped_end_row
                                         : first_row + layout.instance_rows;
    noc_async_read_barrier();
    invalidate_l1_cache();
    // Prefer the finer partition when there are too few experts to balance the two RISCs.
    // Sharing experts requires private cursors. The L1 spill area is indexed only by expert.
    uint32_t injections_by_port[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // (n_inj)
    const uint32_t experts = end_expert - first_expert;
    const bool split_by_token = !compute_helpers && args.planner_helper_word && experts > 0 && experts < instances &&
                                experts * layout.slice_tokens <= local_counter_words &&
                                region_end <= layout.rows_capacity && end_row - first_row <= layout.entries_capacity;
    uint32_t split_expert = end_expert;
    Step6Block* block = nullptr;
    if (args.planner_helper_word) {
        block = reinterpret_cast<Step6Block*>(region_base + layout.staging_offset);
        if constexpr (compute_helpers) {
            // Balance entries plus the cost of scanning token cursors.
            // The measured scan cost is about one entry per twelve tokens.
            constexpr uint32_t scan_cost = layout.tokens / 12;
            uint32_t total = 0;
            for (uint32_t e = first_expert; e < end_expert; ++e) {
                total += expert_totals[e] + scan_cost;
            }
            uint32_t left = 0, expert = first_expert;
            auto cut = [&](uint32_t quarter) {
                while (expert < end_expert) {
                    const auto weight = expert_totals[expert] + scan_cost;
                    if (2 * (2 * left + weight) >= quarter * total) {
                        break;
                    }
                    left += weight;
                    ++expert;
                }
                return expert;
            };
            split_expert = cut(1);
            block->boundaries[0] = cut(2);
            block->boundaries[1] = cut(3);
            block->boundaries[2] = end_expert;
        } else if (!split_by_token && experts >= 2) {
            // Choose the closest whole-expert split to half the entries. Keep both
            // cursor arrays in local memory whenever a split that fits exists.
            const bool both_local = ((experts + 1) / 2) * layout.slice_tokens <= local_counter_words;
            uint32_t entries = 0;
            for (uint32_t expert = first_expert; expert < end_expert; ++expert) {
                entries += expert_totals[expert];
            }
            uint32_t best = ~0u;
            for (uint32_t cut = first_expert + 1, left = 0; cut < end_expert; ++cut) {
                left += expert_totals[cut - 1];
                const uint32_t front = cut - first_expert, back = end_expert - cut;
                if (both_local && (front > back ? front : back) * layout.slice_tokens > local_counter_words) {
                    continue;
                }
                const uint32_t right = entries - left;
                const uint32_t largest = left > right ? left : right;
                if (largest < best) {
                    split_expert = cut;
                    best = largest;
                }
            }
        }
        block->done = 0;
        block->region_base = region_base;
        block->first_expert = first_expert;
        block->first_row = first_row;
        block->split_by_token = split_by_token;
        block->range_first = split_by_token ? first_expert : split_expert;
        block->range_end = compute_helpers ? block->boundaries[0] : end_expert;
        // For a token split the helper walks back from each unpadded end. Both
        // sides still visit sources in order, preserving ties without a midpoint exchange.
        for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
            block->expert_regions[expert] = expert_regions[expert] + (split_by_token ? expert_totals[expert] : 0);
        }
        block->args = args;
        asm volatile("fence" ::: "memory");
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.planner_helper_word) = reinterpret_cast<uint32_t>(block);
        if constexpr (compute_helpers) {
            const auto done_words = args.planner_helper_word - router_done_words::kPlannerHelper;
            for (uint32_t i = 0; i < 2; ++i) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_words + helper_offset(i)) =
                    reinterpret_cast<uint32_t>(block);
            }
        }
    }
    step6_range(
        args,
        region_base,
        first_expert,
        first_row,
        expert_regions,
        first_expert,
        split_expert,
        split_by_token ? (instances + 1) / 2 : instances,
        false,
        injections_by_port,
        local_counters);
    if (block) {
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&block->done);
        while (*done == 0) {
            invalidate_l1_cache();
        }
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 8; ++i) {
            injections_by_port[i] += reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block->injections)[i];
        }
        if constexpr (compute_helpers) {
            const auto done_words = args.planner_helper_word - router_done_words::kPlannerHelper;
            for (uint32_t i = 0; i < 2; ++i) {
                auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_words + helper_offset(i));
                while (*word) {
                    invalidate_l1_cache();
                }
                invalidate_l1_cache();
                for (uint32_t port = 0; port < link_port_words; ++port) {
                    injections_by_port[port] += block->helper_injections[i][port];
                }
            }
        }
    }
    // (7) Publish port counts as soon as placement finishes. Instance zero can
    // reduce them while other planners pad and write their independent tables.
    {
        uint32_t* partials = reinterpret_cast<uint32_t*>(region_base + layout.partials_offset + instance * 64);
        for (uint32_t i = 0; i < 8; ++i) {
            partials[i] = injections_by_port[i];
            partials[8 + i] = returns_by_port[i];
        }
        if (instance != 0) {
            noc_async_write(
                region_base + layout.partials_offset + instance * 64,
                get_noc_addr(
                    args.instance_x(0),
                    args.instance_y(0),
                    args.instance_base(0) + layout.partials_offset + instance * 64),
                64);
        }
        // Also drain each planner's earlier n_local writes into the plan.
        noc_async_write_barrier();
        if (instance != 0) {
            noc_semaphore_inc(get_noc_addr(args.instance_x(0), args.instance_y(0), args.parts_semaphore), 1);
        }
    }
    uint32_t* token_index = reinterpret_cast<uint32_t*>(region_base + layout.token_index_offset);
    uint32_t* table_rows = reinterpret_cast<uint32_t*>(region_base + layout.table_offset);
    for (uint32_t expert = first_expert; expert < end_expert; ++expert) {  // (padding rows: zero)
        const uint32_t next_region = expert + 1 < experts_per_chip ? expert_regions[expert + 1] : region_end,
                       padding_end = next_region < written_end_row ? next_region : written_end_row;
        for (uint32_t row = expert_regions[expert] + expert_totals[expert]; row < padding_end; ++row) {
            token_index[row - first_row] = 0;
            table_rows[2 * (row - first_row)] = 0;
            table_rows[2 * (row - first_row) + 1] = 0;
        }
    }
    if (written_end_row > first_row) {
        const auto table_accessor = TensorAccessor(routing_accessors::table, args.table_address, 256);
        noc_async_write(
            region_base + layout.token_index_offset,
            TensorAccessor(routing_accessors::token_index, args.token_index_address, layout.rows_capacity * 4)
                    .get_noc_addr(0) +
                first_row * 4,
            (written_end_row - first_row) * 4);
        for (uint32_t page = first_row / 32; page < written_end_row / 32; ++page) {
            noc_async_write(
                region_base + layout.table_offset + (page - first_row / 32) * 256,
                table_accessor.get_noc_addr(page),
                256);
        }
    }
    // All table writes drain at the final barrier below.
    if (instance == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.parts_semaphore), instances - 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.parts_semaphore) = 0;
        invalidate_l1_cache();
        uint32_t* plan_head =
            reinterpret_cast<uint32_t*>(region_base + layout.plan_offset);  // (n_local[]: the owners')
        for (uint32_t i = 0; i < moe_block_plan_words::kPlanNloc; ++i) {
            plan_head[i] = 0;
        }
        for (uint32_t accumulator = accumulators;
             accumulator < moe_block_plan_words::kPlanWant - moe_block_plan_words::kPlanNloc;
             ++accumulator) {
            plan_head[moe_block_plan_words::kPlanNloc + accumulator] = 0;  // (no accumulator: no owner writes it)
        }
        for (uint32_t other = 0; other < instances; ++other) {
            const uint32_t* other_partials =
                reinterpret_cast<const uint32_t*>(region_base + layout.partials_offset + other * 64);
            for (uint32_t i = 0; i < 16; ++i) {
                plan_head[i] += other_partials[i];
            }
        }
        uint32_t* rows_block =
            reinterpret_cast<uint32_t*>(region_base + layout.rows_block_offset);  // (the plan's rows block: 16 words)
        for (uint32_t i = 0; i < 16; ++i) {
            rows_block[i] = 0;
        }
        rows_block[8] = region_end;
        rows_block[9] = region_end > layout.rows_capacity ? 1 : 0;
        const uint64_t plan_noc_address =
            TensorAccessor(routing_accessors::plan, args.plan_address, moe_block_plan_words::kPlanBytes)
                .get_noc_addr(0);
        noc_async_write(region_base + layout.plan_offset, plan_noc_address, moe_block_plan_words::kPlanHeadBytes);
        noc_async_write(
            region_base + layout.rows_block_offset, plan_noc_address + moe_block_plan_words::kPlanRowsBlock * 4, 64);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    set_l1_data_cache<false>();
}

// The planner of this kernel's cores' instance (a template: with routing_planner_none the call is discarded, and the
// arguments are NoPlannerArgs)
template <typename Args>
FORCE_INLINE void plan([[maybe_unused]] const Args& args, [[maybe_unused]] uint32_t region_base) {
    if constexpr (!none) {
        plan_instance(args, region_base);
    }
}
}  // namespace routing_planner
