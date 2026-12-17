// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Row placement shared by the routing planner and its compute helpers.
// Only the dataflow kernels issue NoC requests. This part works on the
// completed packet headers and runs in the planner core's own L1.
#pragma once
#include <cstdint>
#include "api/alignment.h"
#include "api/compile_time_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/owner_down.hpp"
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
// Only the single-iteration output-owner schedule releases both compute
// threads before placement. Other schedules keep the BRISC as sole writer.
constexpr bool compute_helpers = get_named_compile_time_arg_val(moe_head_owner::enabled) != 0;
// Once the joint routing rows are done, the BRISC reuses the MATH
// and PACK completion words. A value of 1 is the original row signal,
// 2 releases an idle helper, and an aligned address publishes a job.
constexpr uint32_t no_job = 2;
constexpr uint32_t helper_offset(uint32_t worker) {
    return worker == 0 ? router_done_words::kMathRowsDone : router_done_words::kPackRowsDone;
}
struct Step6Block {  // (the BRISC -> NCRISC hand-off, in the instance's staging area: free once every packet is in)
    uint32_t done;   // NCRISC -> BRISC: its range placed, its n_inj below
    uint32_t region_base, first_expert, first_row, range_first, range_end;
    uint32_t split_by_token;
    uint32_t injections[8];
    uint32_t expert_regions[experts_per_chip];
    InstanceArgs args;
    uint32_t boundaries[3];  // disjoint ranges for MATH and PACK
    uint32_t helper_injections[2][link_port_words];
};
static_assert(
    sizeof(Step6Block) <= moe_head_routing_words::kStep6BlockBytes, "the hand-off block: in the staging area");
// the experts [range_first, range_end) of the instance's [first_expert, ..): counts per (expert, token), the prefix
// into row cursors, then every entry its row; n_inj into injections_by_port. local_counters: local_counter_words
// uint16 of the calling RISC's local memory
template <uint32_t counter_words = local_counter_words>
inline void step6_range(
    const InstanceArgs& args,
    uint32_t region_base,
    uint32_t first_expert,
    uint32_t first_row,
    const uint32_t* expert_regions,
    uint32_t range_first,
    uint32_t range_end,
    uint32_t slices,
    bool reverse,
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
    for (uint32_t part = 0; part < slices; ++part) {
        const uint32_t slice = reverse ? instances - 1 - part : part;
        const uint32_t first_token = slice * layout.tokens / instances;
        const uint32_t width = (slice + 1) * layout.tokens / instances - first_token;
        const uint32_t cells = range_experts * width;
        uint16_t* rows_cursor =
            cells <= counter_words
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
                const uint32_t end_entry = prefix[range_end];
                for (uint32_t entry = prefix[range_first]; entry < end_entry; ++entry) {
                    visit(source, run_entries[entry]);
                }
            }
        };
        for_each_entry([&](uint32_t, uint32_t packed) __attribute__((always_inline)) {
            const uint32_t expert = moe_head_routing_words::kEntryExpert.get(packed) - range_first;
            const uint32_t local_token = moe_head_routing_words::kEntryToken.get(packed) - first_token;
            if (expert < range_experts && local_token < width) {
                ++rows_cursor[expert * width + local_token];
            }
        });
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
        for_each_entry([&](uint32_t source, uint32_t packed) __attribute__((always_inline)) {
            namespace words = moe_head_routing_words;
            const uint32_t token = words::kEntryToken.get(packed), expert = words::kEntryExpert.get(packed);
            if (expert - range_first >= range_experts || token - first_token >= width) {
                return;  // (as the count above)
            }
            const uint32_t row = rows_cursor[(expert - range_first) * width + token - first_token]++;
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
        });
    }
}

}  // namespace routing_planner
