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

namespace routing_planner_names = moe_head_named_args;

// padded_chunk (a padded forward), read on device every call (a trace replays with the values of the moment):
//  * moe_head(..., actual_start=, actual_end=): one chunk, main's chunked-prefill metadata scalars - two one-element
//    uint32 DRAM tensors, the chunk's first real token's absolute position and one past its last (common [2], [3]);
//  * padded_forward_metadata, moe_head(..., metadata=): the forward's metadata words (common/prefill/prefill_chunk.py,
//    one uint32 DRAM tensor, common [2]) - kPaddedForwardChunks (forward_chunks) chunks packed in the forward: at 1
//    (slot, start, end), above {num_chunks, 0} then kPaddedForwardChunks (slot, start, end) records (past num_chunks
//    unused, empty).
// Each SP row holds every chunk's rows_per_chunk = tokens_per_sp_row / kPaddedForwardChunks rows back to back, each
// chunk laid out as main's KV-pad-aware rotated block-cyclic layout over the SP rows (moe_padding_config's writer,
// update_padded_kv_cache): an SP row's real rows of chunk k are a prefix of its block, their count main's closed form.
// Within the SP row, TP chip p owns rows p S .. (p + 1) S (S: owner_rows). A token of this chip is real when its row is
// (PaddedRows::real): the planner counts, stages and plans only those, and the route words of the rest are zero - a
// padding token is not routed, dispatched, computed or combined.
// The router / planner kernels' common args [2] .. [10] (head_router_program.cpp ChipProgram::router), read once in
// kernel_main (read_router_padding_args(moe_block_args::common_pointer(2)); only with padded_chunk):
struct RouterPaddingArgs {
    PaddedForwardArgs forward;       // [2] .. [6]: the scalars' / metadata's addresses, my SP row, SP rows, its tokens
    uint32_t first_row;              // [7] my first row in my SP row (p S; with row blocks the block's first row + p S)
    uint32_t owner_rows;             // [8] S: the rows a TP chip owns in a row block of the SP row
    uint32_t block_rows;             // [9] a row block's rows of the SP row
    uint32_t first_block_first_row;  // [10] the first row block's first row of mine
};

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

// The model and the exchange (the named args: head_router_program.cpp planner_args_named, routing_args)
namespace names = routing_planner_names;
constexpr uint32_t top_k = get_named_compile_time_arg_val(names::kTopK);
constexpr uint32_t experts_per_chip = get_named_compile_time_arg_val(names::kRoutingExchangeExpertsPerChip);
constexpr uint32_t sp_rows = get_named_compile_time_arg_val(names::kSpRows);
constexpr uint32_t tp_columns = get_named_compile_time_arg_val(names::kTpColumns);
constexpr uint32_t num_chips = sp_rows * tp_columns;
// (token t's home accumulator: t % accumulators)
constexpr uint32_t accumulators = get_named_compile_time_arg_val(names::kRoutingPlannerAccumulators);
constexpr uint32_t links = get_named_compile_time_arg_val(names::kRoutingPlannerLinks);  // (fabric links a direction)
// (routing rows a DRAM page)
constexpr uint32_t tokens_per_page = get_named_compile_time_arg_val(names::kRoutingPlannerTokensPerPage);
// (planner instances of the chip)
constexpr uint32_t instances = get_named_compile_time_arg_val(names::kRoutingExchangePlannerInstances);
constexpr uint32_t global_experts = num_chips * experts_per_chip;
// (a packet's header, padded)
constexpr uint32_t header_bytes = get_named_compile_time_arg_val(names::kRoutingExchangeHeaderBytes);
// (per-expert uint16 counts)
constexpr uint32_t expert_count_block_bytes =
    get_named_compile_time_arg_val(names::kRoutingExchangeExpertCountBlockBytes);
// (an instance's expert prefixes)
constexpr uint32_t instance_block_bytes = get_named_compile_time_arg_val(names::kRoutingExchangeInstanceBlockBytes);
// (a DRAM slot: a packet's capacity)
constexpr uint32_t slot_bytes = get_named_compile_time_arg_val(names::kRoutingPlannerSlotBytes);
constexpr uint32_t planner_tokens = get_named_compile_time_arg_val(names::kRoutingPlannerTokens);
constexpr uint32_t planner_rows_capacity = get_named_compile_time_arg_val(names::kRoutingPlannerRowsCapacity);
constexpr uint32_t planner_entries_capacity = get_named_compile_time_arg_val(names::kRoutingPlannerEntriesCapacity);
// (no instance on this kernel's cores: no planner code)
constexpr bool none = get_named_compile_time_arg_val(names::kRoutingPlannerNone) != 0;
// (the padded chunk's args and metadata: the router / planner kernels' padded_chunk)
constexpr bool padded_chunk = get_named_compile_time_arg_val(names::kPaddedChunk) != 0;
// (a token's routing row: top_k uint16 expert ids, then top_k bf16 weights; a page of them, its L1 stride)
constexpr uint32_t row_bytes = 4 * top_k, page_bytes = tokens_per_page * row_bytes,
                   page_stride = align(page_bytes, moe_head_alignment::kAlignBytes);
constexpr uint32_t owned_accumulators_max = (accumulators + instances - 1) / instances;  // accumulators a core owns
constexpr uint32_t align_64(uint32_t value) { return align(value, moe_head_alignment::kAlignBytes); }
// (destinations an instance owns the header totals of: destination % instances == instance)
constexpr uint32_t owned_destinations_max = (num_chips + instances - 1) / instances;
// The tokens' layout of an instance's region (offsets from its base): tokens (planner_tokens),
// rows_capacity / entries_capacity (an instance's entries, worst case).
struct PlannerLayout {
    uint32_t tokens, rows_capacity, entries_capacity;
    uint32_t instance_rows;  // an instance's rows: its entries' worst case + an expert's padding, within the capacity
    uint32_t pages;          // the routing rows' pages
    uint32_t slice_tokens;   // maximum tokens staged by an instance
    uint32_t routing_rows_offset;     // the routing rows' pages (page_stride each)
    uint32_t instance_totals_offset;  // every instance's per-destination totals [instances][num_chips]
    uint32_t my_totals_offset;        // my per-destination entry totals [num_chips]
    uint32_t prefix_offset;           // my per-expert prefixes a destination (instance_block_bytes each)
    uint32_t staging_offset;          // my entries sorted by destination and expert
    uint32_t headers_offset;          // every source's packet header (header_bytes each)
    uint32_t entries_offset;          // my experts' entries read from the packets
    uint32_t runs_offset;             // per (source, slice): where its run of my experts' entries landed
    uint32_t expert_token_offset;     // per (my expert, token) counts, then rows (when local memory is too small)
    uint32_t token_index_offset;      // my rows' token index
    uint32_t table_offset;            // my rows' table (2 words a row)
    uint32_t want_offset;             // my home accumulators' want rows (128 B each); the padded metadata's scratch
    uint32_t partials_offset;         // every instance's n_inj / n_ret partials (64 B each, instance 0's)
    uint32_t plan_offset;             // the plan's head words (instance 0's: n_inj, n_ret, n_local)
    uint32_t counts_offset;           // my experts' counts (instance 0's, a 64 B span)
    uint32_t regions_offset;          // my experts' regions (instance 0's, a 64 B span)
    uint32_t rows_block_offset;       // the plan's rows block (16 words, instance 0's)
    uint32_t expert_counts_offset;    // my per-expert counts of each destination (expert_count_block_bytes each)
    uint32_t count_slices_offset;     // the instances' count slices of my destinations, summed into the totals
    uint32_t header_totals_offset;    // my destinations' packet header totals (expert_count_block_bytes each)
    constexpr PlannerLayout(uint32_t layout_tokens, uint32_t layout_rows_capacity, uint32_t layout_entries_capacity) :
        tokens(layout_tokens),
        rows_capacity(layout_rows_capacity),
        entries_capacity(layout_entries_capacity),
        instance_rows(
            layout_entries_capacity + 32 * experts_per_chip < layout_rows_capacity
                ? layout_entries_capacity + 32 * experts_per_chip
                : layout_rows_capacity),
        pages(layout_tokens / tokens_per_page),
        slice_tokens(moe_head_routing_words::max_slice_tokens(layout_tokens, instances)),
        routing_rows_offset(0),
        instance_totals_offset(align_64(pages * page_stride)),
        my_totals_offset(instance_totals_offset + align_64(4 * instances * num_chips)),
        prefix_offset(my_totals_offset + align_64(4 * num_chips)),
        staging_offset(prefix_offset + num_chips * instance_block_bytes),
        headers_offset(
            staging_offset + align_64(
                                 4 * slice_tokens * top_k + 16 * num_chips > moe_head_routing_words::kStep6BlockBytes
                                     ? 4 * slice_tokens * top_k + 16 * num_chips
                                     : moe_head_routing_words::kStep6BlockBytes)),
        entries_offset(headers_offset + num_chips * header_bytes),
        runs_offset(entries_offset + align_64(4 * entries_capacity + 128 * num_chips * instances)),
        expert_token_offset(runs_offset + align_64(4 * num_chips * instances)),
        token_index_offset(
            expert_token_offset +
            align_64(2 * experts_per_chip * moe_head_routing_words::cursor_stride(tokens, instances))),
        table_offset(token_index_offset + align_64(4 * instance_rows)),
        want_offset(table_offset + align_64(8 * instance_rows)),
        partials_offset(want_offset + align_64(128 * owned_accumulators_max)),
        plan_offset(partials_offset + instances * 64),
        counts_offset(plan_offset + moe_block_plan_words::kPlanHeadBytes),
        regions_offset(counts_offset + align_64(4 * (experts_per_chip + 32))),
        rows_block_offset(regions_offset + align_64(4 * (experts_per_chip + 32))),
        expert_counts_offset(rows_block_offset + 64),
        count_slices_offset(expert_counts_offset + num_chips * expert_count_block_bytes),
        header_totals_offset(count_slices_offset + owned_destinations_max * instances * expert_count_block_bytes) {}
};
constexpr PlannerLayout layout(planner_tokens, planner_rows_capacity, planner_entries_capacity);
// local-memory counters: per global expert, later per (my expert, token) if they fit
constexpr uint32_t local_counter_words = moe_head_routing_words::kLocalCounterWords;
static_assert(global_experts <= local_counter_words, "local counters: global experts up to 1024");
static_assert(
    planner_tokens <= moe_head_routing_words::kMaxTokens &&
        experts_per_chip <= moe_head_routing_words::kMaxExpertsPerChip,
    "an entry: token (11 bits) | expert (6 bits) | weight (15 bits)");
static_assert(
    accumulators <= moe_block_plan_words::kAccMax && num_chips <= moe_block_plan_words::kMaxChips,
    "the plan's want[accumulators][num_chips]");
// (the routing rows' and the slots' accessor args: positional compile-time args, from the named arg's offset)
constexpr auto routing_rows_accessor_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kRoutingPlannerAccessorsOffset)>();
constexpr auto slots_accessor_args = TensorAccessorArgs<routing_rows_accessor_args.next_compile_time_args_offset()>();

// The fabric's first hop from this chip to each chip (the host asks the fabric: MoEBlockResources::first_hops; the
// combine's ports follow the same table): direction index 0 X+, 1 X-, 2 Y+, 3 Y-, 16 a word, 2 bits each
constexpr uint32_t first_hop_words = (num_chips + 15) / 16;
constexpr uint32_t link_port_words = 8;  // (the port of each (direction, link): direction 2 + link)

// The planner's args (head_router_program.cpp planner_args), read once in kernel_main: the scalars into the fields,
// the tables read in place (`words`: the args from the first, moe_block_args::arg_pointer) through the accessors.
//   [0] the routing rows' address, [1] the exchange slots', [2] / [3] the arrival counters (even / odd call),
//   [4] the call counter word, [5] counts', [6] regions', [7] token index', [8] table's, [9] the plan's address,
//   [10] link_port_words ports, then first_hop_words first-hop words, my instance, (x, y) of every instance's core,
//   every instance's region base, per destination chip (x, y, packet buffer), per served port (x, y, semaphore),
//   the common go, parts and exchange semaphores, then the planner helper flag.
struct InstanceArgs {
    static constexpr uint32_t link_ports_at = 10;
    static constexpr uint32_t first_hops_at = link_ports_at + link_port_words;
    static constexpr uint32_t instance_at = first_hops_at + first_hop_words;
    static constexpr uint32_t instance_cores_at = instance_at + 1;
    static constexpr uint32_t instance_bases_at = instance_cores_at + 2 * instances;
    static constexpr uint32_t destinations_at = instance_bases_at + instances;
    static constexpr uint32_t ports_at = destinations_at + 3 * num_chips;

    const volatile tt_l1_ptr uint32_t* words = nullptr;
    uint32_t routing_rows_address = 0, slots_address = 0, calls_word_address = 0;
    uint32_t counts_address = 0, regions_address = 0, token_index_address = 0, table_address = 0, plan_address = 0;
    uint32_t instance = 0;  // my instance
    // this chip's index, its first expert, its fabric ports (the index of its first local-entry destination) and the
    // sender ports it serves: chip values - ROUTING_PLANNER_MY_CHIP / _PORTS / _NUM_PORTS (per-chip defines) read this
    // chip's common args
    // (head_program.cpp chip_values), so they are run-time values, read here once
    uint32_t my_chip = 0, my_first_expert = 0, chip_ports = 0, served_ports = 0;
    // Every planner uses the same local semaphore addresses.
    uint32_t semaphores_at() const { return ports_at + 3 * served_ports; }
    uint32_t go_semaphore = 0, parts_semaphore = 0, exchange_semaphore = 0;
    // On a router core the NCRISC helps stage entries and place rows. The output
    // writer supplies its local mailbox. Dedicated planner cores work alone.
    uint32_t planner_helper = 0, planner_helper_word = 0;
    RouterPaddingArgs padding{};  // (padded_chunk only)
    // the arrival counter of a call of this parity (every chip's packet counted)
    uint32_t arrival_counter(uint32_t parity) const { return words[2 + parity]; }
    // the port of a (first-hop direction, link) pair: direction 2 + link
    uint32_t link_port(uint32_t index) const { return words[link_ports_at + index]; }
    // the first hop toward a chip (direction index)
    uint32_t first_hop(uint32_t chip) const { return (words[first_hops_at + chip / 16] >> (2 * (chip % 16))) & 3u; }
    uint32_t instance_x(uint32_t other) const { return words[instance_cores_at + 2 * other]; }
    uint32_t instance_y(uint32_t other) const { return words[instance_cores_at + 2 * other + 1]; }
    uint32_t instance_base(uint32_t other) const { return words[instance_bases_at + other]; }
    // per destination chip: its port core (x, y) and its packet buffer's address there
    uint32_t destination_x(uint32_t chip) const { return words[destinations_at + 3 * chip]; }
    uint32_t destination_y(uint32_t chip) const { return words[destinations_at + 3 * chip + 1]; }
    uint32_t destination_buffer(uint32_t chip) const { return words[destinations_at + 3 * chip + 2]; }
    // the served port cores (x, y) and their semaphore
    uint32_t port_x(uint32_t port) const { return words[ports_at + 3 * port]; }
    uint32_t port_y(uint32_t port) const { return words[ports_at + 3 * port + 1]; }
    uint32_t port_semaphore(uint32_t port) const { return words[ports_at + 3 * port + 2]; }
};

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

struct Step6Block {  // (the BRISC -> NCRISC hand-off, in the instance's staging area: free once every packet is in)
    uint32_t done;   // NCRISC -> BRISC: its range placed, its n_inj below
    uint32_t region_base, first_expert, first_row, range_first, range_end;
    uint32_t split_by_token;
    uint32_t injections[8];
    uint32_t expert_regions[experts_per_chip];
    InstanceArgs args;
};
static_assert(
    sizeof(Step6Block) <= moe_head_routing_words::kStep6BlockBytes, "the hand-off block: in the staging area");
// the experts [range_first, range_end) of the instance's [first_expert, ..): counts per (expert, token), the prefix
// into row cursors, then every entry its row; n_inj into injections_by_port. local_counters: local_counter_words
// uint16 of the calling RISC's local memory
inline void step6_range(
    const InstanceArgs& args,
    uint32_t region_base,
    uint32_t first_expert,
    uint32_t first_row,
    const uint32_t* expert_regions,
    uint32_t range_first,
    uint32_t range_end,
    bool split_by_token,
    bool helper,
    uint32_t* injections_by_port,
    uint16_t* local_counters) {
    if (range_first >= range_end) {
        return;
    }
    uint32_t* token_index = reinterpret_cast<uint32_t*>(region_base + layout.token_index_offset);
    uint32_t* table_rows = reinterpret_cast<uint32_t*>(region_base + layout.table_offset);
    // Rotate each source's link table once. If all lanes repeat after a full
    // set of accumulators, remote traffic needs only the token's link index.
    uint32_t home_port[num_chips][links];
    for (uint32_t source = 0; source < num_chips; ++source) {
        if (source == args.my_chip) {
            continue;
        }
        for (uint32_t lane = 0; lane < links; ++lane) {
            const uint32_t link = (lane + args.my_chip + source) % links;
            home_port[source][lane] = args.link_port(args.first_hop(source) * 2 + link);
        }
    }
    const uint32_t range_experts = range_end - range_first;
    const uint32_t* runs = reinterpret_cast<const uint32_t*>(region_base + layout.runs_offset);
    uint32_t next[experts_per_chip];
    for (uint32_t expert = 0; expert < range_experts; ++expert) {
        next[expert] = expert_regions[range_first + expert] - first_row;
    }
    // Every source partitions tokens identically. Only the cursors for the current
    // token slice are live. Keep the rest of each expert's prefix in next[].
    const bool reverse = helper && split_by_token;
    const uint32_t slices = split_by_token ? (instances + 1) / 2 : instances;
    for (uint32_t part = 0; part < slices; ++part) {
        const uint32_t slice = reverse ? instances - 1 - part : part;
        // With an odd number of slices both RISCs see the middle run. Split
        // its tokens, keeping all sources for each token on the same RISC.
        const bool middle = split_by_token && instances % 2 && slice == instances / 2;
        const uint32_t first_token = middle && reverse ? layout.tokens / 2 : slice * layout.tokens / instances;
        const uint32_t end_token = middle && !reverse ? layout.tokens / 2 : (slice + 1) * layout.tokens / instances;
        const uint32_t width = end_token - first_token;
        const uint32_t cells = range_experts * width;
        uint16_t* rows_cursor =
            cells <= local_counter_words
                ? local_counters
                : reinterpret_cast<uint16_t*>(region_base + layout.expert_token_offset) +
                      (range_first - first_expert) * moe_head_routing_words::cursor_stride(layout.tokens, instances);
        for (uint32_t i = 0; i < (cells + 1) / 2; ++i) {
            reinterpret_cast<uint32_t*>(rows_cursor)[i] = 0;
        }
        auto for_each_entry = [&](auto&& visit) __attribute__((always_inline)) {
            for (uint32_t source = 0; source < num_chips; ++source) {
                const uint32_t base = runs[source * instances + slice];
                if (!base) {
                    continue;
                }
                const uint32_t header = region_base + layout.headers_offset + source * header_bytes;
                const uint16_t* prefix = reinterpret_cast<const uint16_t*>(
                    header + 64 + expert_count_block_bytes + slice * instance_block_bytes);
                const auto* run_entries = reinterpret_cast<const uint32_t*>(base);
                namespace words = moe_head_routing_words;
                const uint32_t first = prefix[range_first], end = prefix[range_end];
                if (range_experts == 1) {
                    // For one busy expert the low (expert, token) bits form a
                    // contiguous interval. Its offset is the cursor index.
                    constexpr uint32_t mask = (1u << words::kEntryWeight.shift) - 1;
                    const uint32_t begin = words::kEntryExpert.pack(range_first) | first_token;
                    for (uint32_t j = first; j < end; ++j) {
                        const uint32_t packed = run_entries[j], i = (packed & mask) - begin;
                        if (i < width) {
                            visit(source, packed, range_first, i);
                        }
                    }
                } else {
                    for (uint32_t j = first; j < end; ++j) {
                        const uint32_t packed = run_entries[j], expert = words::kEntryExpert.get(packed);
                        const uint32_t token = words::kEntryToken.get(packed) - first_token;
                        if (expert - range_first < range_experts && token < width) {
                            visit(source, packed, expert, (expert - range_first) * width + token);
                        }
                    }
                }
            }
        };
        for_each_entry([&](uint32_t, uint32_t, uint32_t, uint32_t i)
                           __attribute__((always_inline)) { ++rows_cursor[i]; });
        for (uint32_t expert = 0; expert < range_experts; ++expert) {
            uint16_t* cursor = rows_cursor + expert * width;
            uint32_t row = next[expert];
            if (reverse) {
                for (uint32_t token = width; token > 0; --token) {
                    row -= cursor[token - 1];
                    cursor[token - 1] = static_cast<uint16_t>(row);
                }
            } else {
                for (uint32_t token = 0; token < width; ++token) {
                    const uint32_t count = cursor[token];
                    cursor[token] = static_cast<uint16_t>(row);
                    row += count;
                }
            }
            next[expert] = row;
        }
        auto emit = [&](uint32_t source, uint32_t packed, uint32_t expert, uint32_t i) __attribute__((always_inline)) {
            namespace words = moe_head_routing_words;
            const uint32_t token = words::kEntryToken.get(packed);
            const uint32_t row = rows_cursor[i]++;
            if (row >= layout.instance_rows || first_row + row >= layout.rows_capacity) {
                return;  // (past the worst case only: never)
            }
            uint32_t destination;
            if (source == args.my_chip) {
                destination = args.chip_ports + token % accumulators;
            } else {
                const uint32_t lane = accumulators % links == 0 ? token : token % accumulators;
                destination = home_port[source][lane % links];
                ++injections_by_port[destination];
            }
            token_index[row] = source * layout.tokens + token;
            table_rows[2 * row] =
                words::kRowDestination.pack(destination) | words::kRowWeight.pack(words::kEntryWeight.get(packed));
            table_rows[2 * row + 1] =
                words::kRowSource.pack(source) | words::kRowToken.pack(token) | words::kRowExpert.pack(expert);
        };
        for_each_entry(emit);
    }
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
            block->split_by_token,
            true,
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

    // Keep the capacity-based slice boundaries used by the receiving planner. Clip both ends to the
    // active prefix so an entirely skipped instance still participates with an empty range.
    constexpr uint32_t active_tokens = planner_tokens * row_block::ACTIVE_BLOCKS / row_block::TOTAL_BLOCKS;
    static_assert(active_tokens % tokens_per_page == 0);
    auto slice_start = [](uint32_t i) {
        const uint32_t first = i * planner_tokens / instances;
        return first < active_tokens ? first : active_tokens;
    };
    const uint32_t first_token = slice_start(instance);
    const uint32_t end_token = slice_start(instance + 1);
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
        for (uint32_t t = 0; t < active_tokens; t += padding.owner_rows, first += padding.block_rows) {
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
    prefetch_pages(end_page, active_tokens / tokens_per_page);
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
            for (uint32_t token = accumulator; token < active_tokens; token += accumulators) {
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
    // Add two 16-bit expert totals per word. RoutingShape::sizes checks the maximum
    // count including repeated picks of the same folded expert, so lanes cannot carry.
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
    const bool split_by_token = args.planner_helper_word && experts > 0 && experts < instances &&
                                experts * layout.slice_tokens <= local_counter_words &&
                                region_end <= layout.rows_capacity && end_row - first_row <= layout.entries_capacity;
    uint32_t split_expert = end_expert;
    Step6Block* block = nullptr;
    if (args.planner_helper_word) {
        block = reinterpret_cast<Step6Block*>(region_base + layout.staging_offset);
        if (!split_by_token && experts >= 2) {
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
        block->range_end = end_expert;
        // For a token split the helper walks back from each unpadded end. Both
        // sides still visit sources in order, preserving ties without a midpoint exchange.
        for (uint32_t expert = 0; expert < experts_per_chip; ++expert) {
            block->expert_regions[expert] = expert_regions[expert] + (split_by_token ? expert_totals[expert] : 0);
        }
        block->args = args;
        asm volatile("fence" ::: "memory");
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.planner_helper_word) = reinterpret_cast<uint32_t>(block);
    }
    step6_range(
        args,
        region_base,
        first_expert,
        first_row,
        expert_regions,
        first_expert,
        split_expert,
        split_by_token,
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
