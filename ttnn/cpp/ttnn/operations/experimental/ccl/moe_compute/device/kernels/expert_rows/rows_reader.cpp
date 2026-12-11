// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader (RISCV_0) of one expert group core.
// 1. Routing: each core turns its share of the tokens into local (expert, token, score, k) entries with moe_compute's
//    mapping rules, one per (token, k), and sends them to the root core (core 0). The root sorts them by local expert
//    into the routing table, splits each expert's rows into jobs dealt to the expert groups, writes the table block to
//    DRAM for the placement program, and signals the other cores to read the table back.
// 2. Streams this core's W0/W1 column groups and W2 output groups of each job into cb_w in compute order, from
//    moe_compute's prepared weight layout. Weight-stationary units are gate/up chunk-major, down group-major, each
//    padded to the same number of CB blocks.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "expert_rows_common.h"
#if MOE_W2_GGUF
#include "experimental/gguf_page.h"
#include "ttnn/operations/matmul/device/kernels/gguf/gguf_record_reader.hpp"
#include "gguf_lookup_split.h"
#endif

namespace {

using expert_rows::GroupRun;
using expert_rows::JobRecord;

constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t block_packets = get_named_compile_time_arg_val("block_packets");
constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
constexpr uint32_t block_slots = get_named_compile_time_arg_val("block_slots");
constexpr uint32_t blocks_in_flight = get_named_compile_time_arg_val("blocks_in_flight");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t global_experts = get_named_compile_time_arg_val("global_experts");
constexpr uint32_t index_page_bytes = get_named_compile_time_arg_val("index_page_bytes");
constexpr uint32_t mapping_page_bytes = get_named_compile_time_arg_val("mapping_page_bytes");
constexpr uint32_t tokens_per_source = get_named_compile_time_arg_val("tokens_per_source");
constexpr uint32_t expert_groups = get_named_compile_time_arg_val("expert_groups");
constexpr uint32_t job_rows = get_named_compile_time_arg_val("job_rows");
constexpr uint32_t grid_w = get_named_compile_time_arg_val("grid_w");
constexpr uint32_t grid_h = get_named_compile_time_arg_val("grid_h");
constexpr uint32_t mask_words = get_named_compile_time_arg_val("mask_words");
constexpr uint32_t sem_entries = get_named_compile_time_arg_val("sem_entries");
constexpr uint32_t sem_table = get_named_compile_time_arg_val("sem_table");
constexpr uint32_t l1_alignment = get_named_compile_time_arg_val("l1_alignment");
constexpr uint32_t dram_alignment = get_named_compile_time_arg_val("dram_alignment");
// cb_routing byte offsets (RoutingLayout, moe_expert_rows_plan.hpp)
constexpr uint32_t routing_own_mapping = get_named_compile_time_arg_val("routing_own_mapping");
constexpr uint32_t routing_source_mappings = get_named_compile_time_arg_val("routing_source_mappings");
constexpr uint32_t routing_token_ids = get_named_compile_time_arg_val("routing_token_ids");
constexpr uint32_t routing_token_scores = get_named_compile_time_arg_val("routing_token_scores");
constexpr uint32_t routing_ctl = get_named_compile_time_arg_val("routing_ctl");
constexpr uint32_t routing_active_experts = get_named_compile_time_arg_val("routing_active_experts");
constexpr uint32_t routing_expert_rows = get_named_compile_time_arg_val("routing_expert_rows");
constexpr uint32_t routing_expert_first_rows = get_named_compile_time_arg_val("routing_expert_first_rows");
constexpr uint32_t routing_table = get_named_compile_time_arg_val("routing_table");  // the table block
constexpr uint32_t routing_jobs = get_named_compile_time_arg_val("routing_jobs");
constexpr uint32_t routing_entry_areas = get_named_compile_time_arg_val("routing_entry_areas");
// prepared weight layout, in tiles (PreparedLayout, moe_expert_rows_plan.hpp)
constexpr uint32_t w0_w1_group_tiles = get_named_compile_time_arg_val("w0_w1_group_tiles");
constexpr uint32_t w0_w1_piece_tiles = get_named_compile_time_arg_val("w0_w1_piece_tiles");
constexpr uint32_t w2_group_tiles = get_named_compile_time_arg_val("w2_group_tiles");
constexpr uint32_t w2_slice_tiles = get_named_compile_time_arg_val("w2_slice_tiles");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t chunk_tiles = get_named_compile_time_arg_val("chunk_tiles");
constexpr uint32_t chunk_blocks = get_named_compile_time_arg_val("chunk_blocks");
constexpr uint32_t w2_chunk_rows = get_named_compile_time_arg_val("w2_chunk_rows");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") == 1;
constexpr uint32_t ctl_words = get_named_compile_time_arg_val("ctl_words");
// Weight-stationary job cost in host-scaled cycles (JobCycles): weight stream, compute per row tile of a held job, and
// compute of a one-row-tile job.
constexpr uint32_t deal_stream = get_named_compile_time_arg_val("deal_stream");
constexpr uint32_t deal_row_tile = get_named_compile_time_arg_val("deal_row_tile");
constexpr uint32_t deal_single = get_named_compile_time_arg_val("deal_single");

constexpr uint32_t bias_rows = has_bias ? 1 : 0;  // the bias K row of the prepared weights
// jobs of several row tiles: held units, padded passes, per-job row tiles
constexpr bool weight_stationary = row_tiles > 1;
constexpr expert_rows::TableLayout table_block =
    expert_rows::table_layout(tokens, top_k, local_experts, dram_alignment);
// what the other cores read of the ctl block (expert_rows::ctl_bytes)
constexpr uint32_t ctl_bytes = weight_stationary
                                   ? expert_rows::align_up(expert_rows::ctl_bytes(expert_groups), l1_alignment)
                                   : expert_rows::ctl_header_bytes;

constexpr uint32_t block_bytes = block_tiles * weight_tile_bytes;
constexpr uint32_t packet_tiles = expert_rows::div_up(block_tiles, block_packets);  // tiles per NoC packet of a block
static_assert(packet_tiles * weight_tile_bytes <= NOC_MAX_BURST_SIZE, "a block's packets fit a NoC burst each");
static_assert(top_k >= 1 && top_k <= 32, "top_k in 1..32 (kMaxTopK, moe_expert_rows_plan.hpp)");
constexpr uint32_t index_page_entries = index_page_bytes / expert_rows::u16_bytes;
constexpr uint16_t not_local = 0xFFFFu;
// Two u16 entries of the routing scratch as one word; may alias their u16 accesses.
using u16_pair = uint32_t __attribute__((may_alias));

constexpr uint32_t single_chunk_tiles = expert_rows::single_chunk_tiles(chunk_tiles, row_tiles, hidden_tiles);
constexpr uint32_t gate_up_chunks = expert_rows::div_up(hidden_tiles, chunk_tiles);
constexpr uint32_t single_chunks = expert_rows::div_up(hidden_tiles, single_chunk_tiles);
constexpr uint32_t down_chunks = expert_rows::div_up(intermediate_tiles, w2_chunk_rows);
constexpr uint32_t unit_blocks = weight_stationary ? chunk_blocks : 1;
// one transaction id per block in flight, ids 1..NOC_MAX_TRANSACTION_ID
constexpr uint32_t transaction_ids = block_slots < NOC_MAX_TRANSACTION_ID ? block_slots : NOC_MAX_TRANSACTION_ID;
static_assert(blocks_in_flight < transaction_ids, "blocks_in_flight < transaction_ids: one id per block in flight");

// common args: source count, mapping row of each source, virtual x / y of the grid, mask of the program's cores, bank
// of each W0/W1 piece (shard); the index of the first arg of each list
struct CommonArgs {
    uint32_t virtual_x_arg, virtual_y_arg, all_cores_mask_arg, piece_banks_arg;
};

FORCE_INLINE CommonArgs common_args() {
    const uint32_t virtual_x_arg = get_common_arg_val<uint32_t>(0) + 1;
    const uint32_t virtual_y_arg = virtual_x_arg + grid_w;
    const uint32_t all_cores_mask_arg = virtual_y_arg + grid_h;
    return {virtual_x_arg, virtual_y_arg, all_cores_mask_arg, all_cores_mask_arg + mask_words};
}

FORCE_INLINE uint32_t source_mapping_row(uint32_t source) { return get_common_arg_val<uint32_t>(1 + source); }

// The tokens this core routes, [first, end), and the sources (mapping rows) they come from.
struct TokenRange {
    uint32_t first, end;
    uint32_t first_source, sources;
};

FORCE_INLINE TokenRange token_range(uint32_t core_index, uint32_t program_cores) {
    const uint32_t first = core_index * tokens / program_cores, end = (core_index + 1) * tokens / program_cores;
    const uint32_t first_source = end > first ? first / tokens_per_source : 0;
    const uint32_t sources = end > first ? (end - 1) / tokens_per_source - first_source + 1 : 0;
    return {first, end, first_source, sources};
}

// Entry area of core i (routing_entry_areas, expert_rows::entry_area_bytes): u32 count, then u16 expert[capacity],
// token[capacity], score[capacity], k_index[capacity].
struct EntryArea {
    uint32_t addr;
    tt_l1_ptr uint16_t* expert;
    tt_l1_ptr uint16_t* token;
    tt_l1_ptr uint16_t* score;
    tt_l1_ptr uint16_t* k_index;
    FORCE_INLINE uint32_t count() const { return *reinterpret_cast<const tt_l1_ptr uint32_t*>(addr); }
};

FORCE_INLINE EntryArea entry_area(uint32_t routing, uint32_t core, uint32_t area_bytes, uint32_t capacity) {
    const uint32_t addr = routing + routing_entry_areas + core * area_bytes;
    tt_l1_ptr uint16_t* expert = reinterpret_cast<tt_l1_ptr uint16_t*>(addr + sizeof(uint32_t));
    return {addr, expert, expert + capacity, expert + 2 * capacity, expert + 3 * capacity};
}

// The device's own mapping row, the mapping rows of this core's other sources, and its tokens' expert ids and scores.
template <typename MappingAccessor, typename IndicesAccessor, typename ScoresAccessor>
FORCE_INLINE void read_routing_inputs(
    const Noc& noc,
    const MappingAccessor& mapping,
    const IndicesAccessor& indices,
    const ScoresAccessor& scores,
    uint32_t routing,
    const TokenRange& range,
    uint32_t device_id) {
    // each row at the mapping's page stride: a DRAM read keeps its source address's alignment in L1
    constexpr uint32_t mapping_bytes = global_experts * expert_rows::u16_bytes;
    noc.async_read(
        mapping, CoreLocalMem<uint32_t>(routing + routing_own_mapping), mapping_bytes, {.page_id = device_id}, {});
    for (uint32_t source = 0; source < range.sources; ++source) {
        if (source_mapping_row(range.first_source + source) == device_id) {
            continue;
        }
        noc.async_read(
            mapping,
            CoreLocalMem<uint32_t>(routing + routing_source_mappings + source * mapping_page_bytes),
            mapping_bytes,
            {.page_id = source_mapping_row(range.first_source + source)},
            {});
    }
    for (uint32_t token = range.first; token < range.end; ++token) {
        noc.async_read(
            indices,
            CoreLocalMem<uint32_t>(routing + routing_token_ids + (token - range.first) * index_page_bytes),
            index_page_bytes,
            {.page_id = token},
            {});
        noc.async_read(
            scores,
            CoreLocalMem<uint32_t>(routing + routing_token_scores + (token - range.first) * index_page_bytes),
            index_page_bytes,
            {.page_id = token},
            {});
    }
    noc.async_read_barrier();
}

// The mapping rows in place: the own row becomes each global expert's local expert (not_local unless the device maps
// it to itself), each other source's row the local expert of the experts that source sends to this device.
FORCE_INLINE void map_to_local_experts(uint32_t routing, const TokenRange& range, uint32_t device_id) {
    // this RISC alone works on the scratch after the reads: plain pointers; the own row two experts per word
    static_assert(routing_own_mapping % sizeof(uint32_t) == 0, "the own mapping row is word aligned");
    tt_l1_ptr u16_pair* local_pair = reinterpret_cast<tt_l1_ptr u16_pair*>(routing + routing_own_mapping);
    uint32_t next_local_expert = 0;
    for (uint32_t pair = 0; pair < global_experts / 2; ++pair) {
        const uint32_t devices = local_pair[pair];
        const uint32_t low = (devices & 0xFFFFu) == device_id ? next_local_expert++ : not_local;
        const uint32_t high = (devices >> 16) == device_id ? next_local_expert++ : not_local;
        local_pair[pair] = low | (high << 16);
    }
    tt_l1_ptr uint16_t* local_expert = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_own_mapping);
    if constexpr (global_experts % 2 == 1) {
        local_expert[global_experts - 1] =
            local_expert[global_experts - 1] == device_id ? next_local_expert : not_local;
    }
    for (uint32_t source = 0; source < range.sources; ++source) {
        if (source_mapping_row(range.first_source + source) == device_id) {
            continue;
        }
        tt_l1_ptr uint16_t* source_expert =
            reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_source_mappings + source * mapping_page_bytes);
        for (uint32_t expert = 0; expert < global_experts; ++expert) {
            source_expert[expert] = source_expert[expert] == device_id ? local_expert[expert] : not_local;
        }
    }
}

// This core's local entries (local expert, token, score, k) in token order, then k order, into its entry area.
FORCE_INLINE void collect_local_entries(
    uint32_t routing, const EntryArea& area, const TokenRange& range, uint32_t device_id) {
    const tt_l1_ptr uint16_t* token_ids = reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_ids);
    const tt_l1_ptr uint16_t* token_scores =
        reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_scores);
    uint32_t entry_count = 0;
    for (uint32_t token = range.first; token < range.end; ++token) {
        // a source whose mapping row is this device's own row maps as the own row
        const uint32_t source = token / tokens_per_source - range.first_source;
        const tt_l1_ptr uint16_t* source_expert = reinterpret_cast<const tt_l1_ptr uint16_t*>(
            source_mapping_row(range.first_source + source) == device_id
                ? routing + routing_own_mapping
                : routing + routing_source_mappings + source * mapping_page_bytes);
        const tt_l1_ptr uint16_t* ids = token_ids + (token - range.first) * index_page_entries;
        for (uint32_t k_index = 0; k_index < top_k; ++k_index) {
            const uint32_t id = ids[k_index];
            const uint32_t expert = id < global_experts ? source_expert[id] : not_local;
            if (expert < local_experts) {
                area.expert[entry_count] = expert;
                area.token[entry_count] = token;
                area.score[entry_count] = token_scores[(token - range.first) * index_page_entries + k_index];
                area.k_index[entry_count] = k_index;
                ++entry_count;
            }
        }
    }
    *reinterpret_cast<tt_l1_ptr uint32_t*>(area.addr) = entry_count;
    asm volatile("" ::: "memory");  // the area's stores are issued before a NoC command reads it
}

FORCE_INLINE void send_entries_to_root(
    const Noc& noc, const EntryArea& area, uint32_t area_bytes, uint32_t root_x, uint32_t root_y) {
    noc.async_write(
        CoreLocalMem<uint32_t>(area.addr),
        UnicastEndpoint{},
        area_bytes,
        {},
        {.noc_x = root_x, .noc_y = root_y, .addr = area.addr});
    noc.async_write_barrier();
    Semaphore<>(sem_entries).up(noc, root_x, root_y, 1);
    noc.async_atomic_barrier();
}

// The root's view of the routing scratch: per local expert its routed rows (count, then fill cursor) and first row,
// the local experts with rows ascending, the routed rows' tokens and the job table.
struct RoutingTable {
    tt_l1_ptr uint16_t* expert_rows;
    tt_l1_ptr uint16_t* expert_first_row;
    tt_l1_ptr uint16_t* active_experts;
    tt_l1_ptr uint16_t* row_tokens;
    tt_l1_ptr uint16_t* row_k;
    tt_l1_ptr JobRecord* jobs;
    uint32_t active = 0;  // local experts with rows
    uint32_t routed_rows = 0;
};

// Zeroes n u16 from a word-aligned address, two per store.
FORCE_INLINE void zero_u16(tt_l1_ptr uint16_t* first, uint32_t n) {
    tt_l1_ptr u16_pair* pairs = reinterpret_cast<tt_l1_ptr u16_pair*>(first);
    for (uint32_t pair = 0; pair < n / 2; ++pair) {
        pairs[pair] = 0;
    }
    if (n % 2 == 1) {
        first[n - 1] = 0;
    }
}

static_assert(
    routing_expert_rows % sizeof(uint32_t) == 0 && (routing_table + table_block.row_counts) % sizeof(uint32_t) == 0,
    "the expert row counts are word aligned");

// Rows per local expert over every core's entries, at most `tokens` each (its e_t page).
FORCE_INLINE void count_expert_rows(
    RoutingTable& table, uint32_t routing, uint32_t program_cores, uint32_t area_bytes, uint32_t capacity) {
    zero_u16(table.expert_rows, local_experts);
    for (uint32_t core = 0; core < program_cores; ++core) {
        const EntryArea area = entry_area(routing, core, area_bytes, capacity);
        const uint32_t entry_count = area.count();
        for (uint32_t entry = 0; entry < entry_count; ++entry) {
            if (table.expert_rows[area.expert[entry]] < tokens) {
                table.expert_rows[area.expert[entry]] = table.expert_rows[area.expert[entry]] + 1;
            }
        }
    }
}

// The local experts with rows ascending and their first rows; each expert's count becomes its fill cursor. The counts
// are read two per word, which skips pairs of experts without rows.
FORCE_INLINE void lay_out_experts(RoutingTable& table) {
    const tt_l1_ptr u16_pair* pairs = reinterpret_cast<const tt_l1_ptr u16_pair*>(table.expert_rows);
    for (uint32_t pair = 0; pair < expert_rows::div_up(local_experts, 2); ++pair) {
        if (pairs[pair] == 0 && 2 * pair + 1 < local_experts) {
            continue;
        }
        for (uint32_t expert = 2 * pair; expert < 2 * pair + 2 && expert < local_experts; ++expert) {
            if (table.expert_rows[expert]) {
                table.active_experts[table.active++] = expert;
                table.expert_first_row[expert] = table.routed_rows;
                table.routed_rows += table.expert_rows[expert];
                table.expert_rows[expert] = 0;
            }
        }
    }
}

// Walks the areas in core (= token) order into each expert's rows and the table's token-ordered entries. Entries past
// an expert's `tokens` rows are dropped, as in count_expert_rows.
FORCE_INLINE void fill_rows_and_entries(
    RoutingTable& table, uint32_t routing, uint32_t program_cores, uint32_t area_bytes, uint32_t capacity) {
    tt_l1_ptr uint16_t* entry_experts =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_experts);
    tt_l1_ptr uint16_t* entry_tokens =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_tokens);
    tt_l1_ptr uint16_t* entry_scores =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_scores);
    tt_l1_ptr uint16_t* entry_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_k);
    uint32_t table_entry = 0;
    for (uint32_t core = 0; core < program_cores; ++core) {
        const EntryArea area = entry_area(routing, core, area_bytes, capacity);
        const uint32_t entry_count = area.count();
        for (uint32_t entry = 0; entry < entry_count; ++entry) {
            const uint32_t expert = area.expert[entry];
            if (table.expert_rows[expert] == tokens) {
                continue;
            }
            const uint32_t row = table.expert_first_row[expert] + table.expert_rows[expert];
            table.row_tokens[row] = area.token[entry];
            table.row_k[row] = area.k_index[entry];
            table.expert_rows[expert] = table.expert_rows[expert] + 1;
            entry_experts[table_entry] = expert;
            entry_tokens[table_entry] = area.token[entry];
            entry_scores[table_entry] = area.score[entry];
            entry_k[table_entry] = area.k_index[entry];
            ++table_entry;
        }
    }
}

// One row tile per job: every expert's rows in jobs of at most job_rows, in expert order. Returns the job count.
FORCE_INLINE uint32_t list_jobs_in_expert_order(const RoutingTable& table) {
    uint32_t count = 0;
    for (uint32_t active_slot = 0; active_slot < table.active; ++active_slot) {
        const uint32_t expert = table.active_experts[active_slot];
        for (uint32_t first = 0; first < table.expert_rows[expert]; first += job_rows) {
            JobRecord& job = table.jobs[count];
            job.expert = expert;
            job.first_row = table.expert_first_row[expert] + first;
            job.rows = table.expert_rows[expert] - first < job_rows ? table.expert_rows[expert] - first : job_rows;
            ++count;
        }
    }
    return count;
}

// A job's group, kept in the (already consumed) entry areas until the jobs are listed group by group.
struct Deal {
    uint16_t first_row;
    uint16_t expert;
    uint16_t rows;
    uint16_t group;
};

// Deals each job to the group with the earliest predicted finish, then the least matmul work, then the lowest index; at
// most ctl_words - 1 jobs per group (cb_ctl's list).
struct JobDealer {
    tt_l1_ptr Deal* deals;
    uint32_t finish[expert_groups], work[expert_groups], group_job_counts[expert_groups];

    explicit JobDealer(tt_l1_ptr Deal* deals) : deals(deals) {
#pragma GCC unroll 32
        for (uint32_t group = 0; group < expert_groups; ++group) {
            finish[group] = 0;
            work[group] = 0;
            group_job_counts[group] = 0;
        }
    }

    void deal(uint32_t job, uint32_t expert, uint32_t first_row, uint32_t rows) {
        const uint32_t job_row_tiles = expert_rows::row_tiles_of(rows);
        const uint32_t job_work = job_row_tiles > 1 ? job_row_tiles * deal_row_tile : deal_single;
        uint32_t best_group = expert_groups, best_finish = 0xFFFFFFFF, best_work = 0xFFFFFFFF;
#pragma GCC unroll 32
        for (uint32_t group = 0; group < expert_groups; ++group) {
            const uint32_t group_finish = finish[group], group_work = work[group];
            if (group_job_counts[group] + 1 < ctl_words &&
                (group_finish < best_finish || (group_finish == best_finish && group_work < best_work))) {
                best_group = group;
                best_finish = group_finish;
                best_work = group_work;
            }
        }
        ASSERT(best_group < expert_groups);  // expert_groups (ctl_words - 1) >= the most jobs of a call (host)
        finish[best_group] += job_work > deal_stream ? job_work : deal_stream;
        work[best_group] += job_work;
        ++group_job_counts[best_group];
        Deal& dealt = deals[job];
        dealt.first_row = first_row;
        dealt.expert = expert;
        dealt.rows = rows;
        dealt.group = best_group;
    }
};

// Weight-stationary: deals every expert's full jobs, then the partial jobs by row tiles descending, and lists the jobs
// group by group in expert order (group g's from group_first_job[g]). Returns the job count.
FORCE_INLINE uint32_t deal_jobs(const RoutingTable& table, uint32_t routing, tt_l1_ptr uint16_t* group_first_job) {
    static_assert(
        expert_groups <= 32, "expert_groups <= 32: the dealer's group loops are unrolled, its state on the stack");
    constexpr uint32_t list_end = 0xFFFF;
    // until the jobs are written: bucket lists of the experts with a partial job, that job's index
    tt_l1_ptr uint16_t* bucket_next = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_jobs);
    tt_l1_ptr uint16_t* partial_job = bucket_next + table.active;
    tt_l1_ptr Deal* deals = reinterpret_cast<tt_l1_ptr Deal*>(routing + routing_entry_areas);
    uint32_t bucket_head[row_tiles + 1];
    for (uint32_t bucket = 0; bucket <= row_tiles; ++bucket) {
        bucket_head[bucket] = list_end;
    }
    JobDealer dealer(deals);
    uint32_t count = 0;
    for (uint32_t active_slot = 0; active_slot < table.active; ++active_slot) {
        const uint32_t expert = table.active_experts[active_slot], rows = table.expert_rows[expert];
        const uint32_t first = table.expert_first_row[expert];
        const uint32_t full = rows / job_rows, remainder = rows - full * job_rows;
        for (uint32_t full_job = 0; full_job < full; ++full_job) {
            dealer.deal(count++, expert, first + full_job * job_rows, job_rows);
        }
        if (remainder) {
            const uint32_t tiles = expert_rows::row_tiles_of(remainder);
            bucket_next[active_slot] = bucket_head[tiles];
            bucket_head[tiles] = active_slot;
            partial_job[active_slot] = count++;
        }
    }
    for (uint32_t tiles = row_tiles; tiles >= 1; --tiles) {
        for (uint32_t active_slot = bucket_head[tiles]; active_slot != list_end;
             active_slot = bucket_next[active_slot]) {
            const uint32_t expert = table.active_experts[active_slot], rows = table.expert_rows[expert];
            const uint32_t remainder = rows % job_rows;
            dealer.deal(partial_job[active_slot], expert, table.expert_first_row[expert] + rows - remainder, remainder);
        }
    }
    group_first_job[0] = 0;
    for (uint32_t group = 0; group < expert_groups; ++group) {
        group_first_job[group + 1] = group_first_job[group] + dealer.group_job_counts[group];
        dealer.group_job_counts[group] = group_first_job[group];  // write cursor
    }
    for (uint32_t job = 0; job < count; ++job) {
        const Deal dealt = deals[job];
        JobRecord& record = table.jobs[dealer.group_job_counts[dealt.group]++];
        record.expert = dealt.expert;
        record.first_row = dealt.first_row;
        record.rows = dealt.rows;
    }
    return count;
}

// The ctl block (job count, active experts, routed rows) and the table head for the placement program: routed rows,
// per-expert counts, and the first rows of the experts with rows (no reader of the table uses the others').
FORCE_INLINE void write_table_head(
    const RoutingTable& table, uint32_t routing, volatile tt_l1_ptr expert_rows::CtlHeader* ctl, uint32_t table_jobs) {
    ctl->table_jobs = table_jobs;
    ctl->active_experts = table.active;
    ctl->routed_rows = table.routed_rows;
    *reinterpret_cast<tt_l1_ptr uint32_t*>(routing + routing_table) = table.routed_rows;
    tt_l1_ptr uint16_t* head_expert_rows =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_counts);
    tt_l1_ptr uint16_t* head_expert_first_row =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.first_rows);
    zero_u16(head_expert_rows, local_experts);
    for (uint32_t active_slot = 0; active_slot < table.active; ++active_slot) {
        const uint32_t expert = table.active_experts[active_slot];
        head_expert_rows[expert] = table.expert_rows[expert];
        head_expert_first_row[expert] = table.expert_first_row[expert];
    }
    asm volatile("" ::: "memory");  // the table's stores are issued before NoC commands send it
}

// Every other core of the program: the table is ready.
FORCE_INLINE void signal_table_ready(const Noc& noc, const CommonArgs& common, uint32_t root_x, uint32_t root_y) {
    Semaphore<> table_ready(sem_table);
    for (uint32_t word = 0; word < mask_words; ++word) {
        uint32_t bits = get_common_arg_val<uint32_t>(common.all_cores_mask_arg + word);
        while (bits) {
            const uint32_t bit = __builtin_ctz(bits);
            bits &= bits - 1;
            const uint32_t core = word * 32 + bit;
            const uint32_t x = get_common_arg_val<uint32_t>(common.virtual_x_arg + core / grid_h);
            const uint32_t y = get_common_arg_val<uint32_t>(common.virtual_y_arg + core % grid_h);
            if (x != root_x || y != root_y) {
                table_ready.up(noc, x, y, 1);
            }
        }
    }
    noc.async_atomic_barrier();
}

// The root core: the routing table from every core's entries, the ready signal, and the table block to DRAM. Returns
// the job count.
template <typename TableAccessor>
FORCE_INLINE uint32_t build_routing_table(
    const Noc& noc,
    const TableAccessor& table_dram,
    uint32_t routing,
    uint32_t program_cores,
    uint32_t area_bytes,
    uint32_t capacity,
    const CommonArgs& common,
    uint32_t root_x,
    uint32_t root_y) {
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    tt_l1_ptr uint16_t* group_first_job =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_ctl + expert_rows::ctl_header_bytes);
    RoutingTable table{
        .expert_rows = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_expert_rows),
        .expert_first_row = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_expert_first_rows),
        .active_experts = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_active_experts),
        .row_tokens = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_tokens),
        .row_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_k),
        .jobs = reinterpret_cast<tt_l1_ptr JobRecord*>(routing + routing_jobs)};
    Semaphore<>(sem_entries).wait_min(program_cores - 1);
    invalidate_l1_cache();
    count_expert_rows(table, routing, program_cores, area_bytes, capacity);
    lay_out_experts(table);
    fill_rows_and_entries(table, routing, program_cores, area_bytes, capacity);
    uint32_t table_jobs;
    if constexpr (weight_stationary) {
        table_jobs = deal_jobs(table, routing, group_first_job);
    } else {
        table_jobs = list_jobs_in_expert_order(table);
    }
    write_table_head(table, routing, ctl, table_jobs);
    signal_table_ready(noc, common, root_x, root_y);
    // drained before this kernel ends
    noc.async_write(CoreLocalMem<uint32_t>(routing + routing_table), table_dram, table_block.bytes, {}, {.page_id = 0});
    return table_jobs;
}

// Every other core: the ctl block, the jobs and the routed rows' tokens from the root. Returns the job count.
FORCE_INLINE uint32_t read_routing_table(const Noc& noc, uint32_t routing, uint32_t root_x, uint32_t root_y) {
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    Semaphore<>(sem_table).wait_min(1);
    noc.async_read(
        UnicastEndpoint{},
        CoreLocalMem<uint32_t>(routing + routing_ctl),
        ctl_bytes,
        {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_ctl},
        {});
    noc.async_read_barrier();
    const uint32_t table_jobs = ctl->table_jobs;
    const uint32_t routed_rows = ctl->routed_rows;
    if (table_jobs) {
        noc.async_read(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(routing + routing_jobs),
            expert_rows::align_up(table_jobs * expert_rows::job_record_bytes, l1_alignment),
            {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_jobs},
            {});
        noc.async_read(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(routing + routing_table + table_block.row_tokens),
            expert_rows::align_up(routed_rows * expert_rows::u16_bytes, l1_alignment),
            {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_table + table_block.row_tokens},
            {});
        noc.async_read_barrier();
    }
    return table_jobs;
}

using GroupJobs = expert_rows::GroupJobs<weight_stationary, expert_groups, const tt_l1_ptr JobRecord*>;

FORCE_INLINE GroupJobs group_jobs(uint32_t routing, uint32_t group, uint32_t table_jobs) {
    return expert_rows::group_jobs<weight_stationary, expert_groups>(
        reinterpret_cast<const tt_l1_ptr JobRecord*>(routing + routing_jobs),
        reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_ctl + expert_rows::ctl_header_bytes),
        group,
        table_jobs);
}

// The compute's ctl tile: this group's job count and (weight_stationary) the row tiles of each of its jobs.
FORCE_INLINE void publish_group_jobs(CircularBuffer& cb_ctl, const GroupJobs& jobs) {
    cb_ctl.reserve_back(1);
    volatile tt_l1_ptr uint32_t* group_ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ctl.get_write_ptr());
    group_ctl[0] = jobs.count;
    if constexpr (weight_stationary) {
        ASSERT(jobs.count < ctl_words);  // the deal keeps every group within its ctl list
        for (uint32_t job = 0; job < jobs.count; ++job) {
            group_ctl[1 + job] = expert_rows::row_tiles_of(jobs.rows(job));
        }
    }
    cb_ctl.push_back(1);
}

// This core's W0/W1 column groups and W2 output groups (runtime args); the last of each may be half wide.
struct CoreGroups {
    uint32_t w0_w1_first_tile;  // of this core's groups in the (layer, expert) stream
    uint32_t column_groups;
    uint32_t first_output_group;
    uint32_t output_groups;
    bool half_column;  // the last column group is a half block-column
    bool half_output;  // the last output group is two tiles wide
    FORCE_INLINE GroupRun columns() const { return {column_groups, half_column}; }
    FORCE_INLINE GroupRun outputs() const { return {output_groups, half_output}; }
};

enum class Projection : bool { GateUp = false, Down = true };

// K rows of chunk `chunk` of `chunks` chunks of chunk_rows of the k_rows rows (the bias row ends the last)
FORCE_INLINE uint32_t chunk_k_rows(uint32_t chunk, uint32_t chunk_rows, uint32_t chunks, uint32_t k_rows) {
    return (chunk + 1 < chunks ? chunk_rows : k_rows - chunk * chunk_rows) + (chunk + 1 == chunks ? bias_rows : 0);
}

FORCE_INLINE uint32_t unit_padding(uint32_t blocks) { return expert_rows::unit_padding(blocks, unit_blocks); }

// CB blocks of a one-row-tile pass before its padding
inline uint32_t single_pass_blocks(const CoreGroups& groups, Projection projection) {
    return projection == Projection::Down
               ? expert_rows::down_pass_blocks(groups.outputs(), intermediate_tiles, bias_rows, block_tiles)
               : expert_rows::gate_up_pass_blocks(
                     groups.columns(), hidden_tiles, single_chunk_tiles, bias_rows, block_tiles);
}

// Pass pass_index of the stream: gate/up(0), gate/up(1), down(0), gate/up(2), down(1), ..., down(jobs - 1)
struct Pass {
    uint32_t job;
    Projection projection;
};

inline Pass pass_at(uint32_t pass_index, uint32_t passes, uint32_t job_count) {
    if (pass_index == 0) {
        return {0, Projection::GateUp};
    }
    if (pass_index == passes - 1) {
        return {job_count - 1, Projection::Down};
    }
    const uint32_t job = (pass_index + 1) >> 1;
    return (pass_index & 1) ? Pass{job, Projection::GateUp} : Pass{job - 1, Projection::Down};
}

// CB blocks of the whole stream: held passes of whole units, one-row-tile passes padded to whole units when held
// units exist.
FORCE_INLINE uint32_t stream_blocks(const GroupJobs& jobs, const CoreGroups& groups, uint32_t passes) {
    uint32_t total = 0;
    for (uint32_t pass_index = 0; pass_index < passes; ++pass_index) {
        const Pass pass = pass_at(pass_index, passes, jobs.count);
        if (jobs.held(pass.job)) {
            total += (pass.projection == Projection::Down ? groups.output_groups * down_chunks
                                                          : groups.column_groups * gate_up_chunks) *
                     chunk_blocks;
        } else {
            const uint32_t blocks = single_pass_blocks(groups, pass.projection);
            total += blocks + (weight_stationary ? unit_padding(blocks) : 0);
        }
    }
    return total;
}

// The weight stream's position: the pass, its unit and the unit's block, and where the unit's next tiles are in DRAM
// (byte address in its bank, that bank, the W0/W1 piece and the tiles to its end; a W2 run never leaves its bank).
struct StreamCursor {
    const GroupJobs& jobs;
    const CoreGroups& groups;
    uint32_t passes;
    uint32_t w0_w1_addr, w2_addr;
    uint32_t bank;             // this ring position's bank (its W2)
    uint32_t piece_banks_arg;  // common arg index of the first W0/W1 piece's bank
    // where the unit's next tiles are
    uint32_t addr = 0, read_bank, piece = 0, piece_left = 0;
    // the pass and its job's expert, its unit of units, the unit's block of blocks and tiles left to read
    uint32_t pass = 0, expert = 0, unit = 0, units = 0, block = 0, blocks = 0, left = 0;
    Projection projection = Projection::GateUp;
    bool held = false;

    StreamCursor(
        const GroupJobs& jobs,
        const CoreGroups& groups,
        uint32_t passes,
        uint32_t w0_w1_addr,
        uint32_t w2_addr,
        uint32_t bank,
        uint32_t piece_banks_arg) :
        jobs(jobs),
        groups(groups),
        passes(passes),
        w0_w1_addr(w0_w1_addr),
        w2_addr(w2_addr),
        bank(bank),
        piece_banks_arg(piece_banks_arg),
        read_bank(bank) {}

    // Unit unit_index of the open pass: read cursor, real tiles, CB blocks.
    void locate_unit(uint32_t unit_index, uint32_t& tiles) {
        if (projection == Projection::GateUp) {
            const uint32_t chunk_rows = held ? chunk_tiles : single_chunk_tiles,
                           chunks = held ? gate_up_chunks : single_chunks;
            const uint32_t column_group = unit_index % groups.column_groups, chunk = unit_index / groups.column_groups;
            const uint32_t width = groups.columns().width(column_group);
            // the unit's first tile in the (layer, expert) stream
            const uint32_t unit_first_tile =
                groups.w0_w1_first_tile + column_group * w0_w1_group_tiles + width * chunk * chunk_rows;
            piece = unit_first_tile / w0_w1_piece_tiles;
            piece_left = (piece + 1) * w0_w1_piece_tiles - unit_first_tile;
            read_bank = get_common_arg_val<uint32_t>(piece_banks_arg + piece);
            addr = w0_w1_addr +
                   (expert * w0_w1_piece_tiles + unit_first_tile - piece * w0_w1_piece_tiles) * weight_tile_bytes;
            tiles = width * chunk_k_rows(chunk, chunk_rows, chunks, hidden_tiles);
        } else {
            const uint32_t chunk_rows = held ? w2_chunk_rows : intermediate_tiles, chunks = held ? down_chunks : 1;
            const uint32_t output_group = unit_index / chunks, chunk = unit_index % chunks;
            const uint32_t width = groups.outputs().width(output_group);
            read_bank = bank;
            piece_left = 0xFFFFFFFF;
            addr = w2_addr + (expert * w2_slice_tiles + (groups.first_output_group + output_group) * w2_group_tiles +
                              width * chunk * chunk_rows) *
                                 weight_tile_bytes;
            tiles = width * chunk_k_rows(chunk, chunk_rows, chunks, intermediate_tiles);
        }
        blocks = held ? chunk_blocks : expert_rows::div_up(tiles, block_tiles);
    }

    // Unit `units` of a padded pass carries no data.
    void open_unit() {
        uint32_t tiles = 0;
        if (unit < units) {
            locate_unit(unit, tiles);
        } else {
            blocks = unit_padding(single_pass_blocks(groups, projection));
        }
        left = tiles;
        block = 0;
    }

    void open_pass() {
        const Pass opened = pass_at(pass, passes, jobs.count);
        projection = opened.projection;
        expert = jobs.expert(opened.job);
        held = jobs.held(opened.job);
        units = projection == Projection::GateUp ? groups.column_groups * (held ? gate_up_chunks : single_chunks)
                                                 : (held ? groups.output_groups * down_chunks : groups.output_groups);
        unit = 0;
        open_unit();
    }

    // units of the open pass, plus the padding unit of a one-row-tile pass when held units exist
    uint32_t last_unit() const { return units + (weight_stationary && !held ? 1 : 0); }

    // On to the next block that is part of the stream.
    void advance() {
        while (block == blocks) {
            if (++unit < last_unit()) {
                open_unit();
            } else if (++pass < passes) {
                open_pass();
            } else {
                return;
            }
        }
    }
};

// The one-packet read state (bank, packet size), reset only when a packet needs another. Uses dataflow_api's stateful
// reads because Noc sets the transaction id only together with the read state.
struct ReadState {
    uint32_t bank = 0, tiles = 0, bank_lo = 0;
    FORCE_INLINE void set(uint32_t new_bank, uint32_t new_tiles) {
        const uint64_t bank_noc = get_noc_addr_from_bank_id<true>(new_bank, 0);
        noc_async_read_one_packet_set_state</*use_vc=*/true>(bank_noc, new_tiles * weight_tile_bytes, /*vc=*/0);
        bank_lo = (uint32_t)bank_noc;
        bank = new_bank;
        tiles = new_tiles;
    }
};

// `tiles` tiles of the cursor's unit to `dst` under one transaction id; a packet ends where the cursor's bank piece
// does.
FORCE_INLINE void read_block(StreamCursor& cursor, ReadState& state, uint32_t dst, uint32_t tiles, uint32_t trid) {
    noc_async_read_set_trid(trid);
    for (uint32_t done = 0; done < tiles;) {
        if (cursor.piece_left == 0) {  // the stream goes on at this (layer, expert)'s start in the next bank
            cursor.read_bank = get_common_arg_val<uint32_t>(cursor.piece_banks_arg + ++cursor.piece);
            cursor.addr -= w0_w1_piece_tiles * weight_tile_bytes;
            cursor.piece_left = w0_w1_piece_tiles;
        }
        uint32_t packet = tiles - done < packet_tiles ? tiles - done : packet_tiles;
        packet = packet < cursor.piece_left ? packet : cursor.piece_left;
        if (cursor.read_bank != state.bank || packet != state.tiles) {
            state.set(cursor.read_bank, packet);
        }
        noc_async_read_one_packet_with_state_with_trid(
            state.bank_lo, cursor.addr, dst + done * weight_tile_bytes, trid);
        done += packet;
        cursor.addr += packet * weight_tile_bytes;
        cursor.piece_left -= packet;
    }
}

// total_blocks of the stream into cb_w, whose block slots start at weight_slots, after first_block blocks streamed
// before: blocks_in_flight blocks in flight at most, one transaction id each; a block is pushed once its reads landed.
FORCE_INLINE void stream_weights(
    const Noc& noc,
    CircularBuffer& cb_w,
    StreamCursor& cursor,
    uint32_t total_blocks,
    uint32_t bank,
    uint32_t weight_slots,
    uint32_t first_block = 0) {
    ReadState state;
    state.set(bank, packet_tiles);
    cursor.open_pass();
    cursor.advance();
    uint32_t issued = 0, pushed = 0;
    while (pushed < total_blocks) {
        invalidate_l1_cache();  // cb_w's acks come from the compute, as in cb_reserve_back
        if (issued < total_blocks && issued - pushed < blocks_in_flight &&
            cb_w.pages_reservable_at_back(block_tiles * (issued - pushed + 1))) {
            const uint32_t tiles = cursor.left < block_tiles ? cursor.left : block_tiles;
            if (tiles) {  // a unit's padding blocks carry no data
                read_block(
                    cursor,
                    state,
                    weight_slots + ((first_block + issued) % block_slots) * block_bytes,
                    tiles,
                    issued % transaction_ids + 1);
            }
            ++issued;
            cursor.left -= tiles;
            ++cursor.block;
            cursor.advance();
        }
        if (pushed < issued && noc.is_read_trid_flushed(pushed % transaction_ids + 1)) {
            cb_w.push_back(block_tiles);
            ++pushed;
        }
    }
    noc_async_read_set_trid(0);
}

#if MOE_W2_GGUF
// Weights as GGUF records: per pass, this core's N tiles of the job's expert (W2: its output tiles; W0/W1: its column
// tiles), each tile's K groups in order, from the slice of that (layer, expert) in this ring position's bank
// (moe_expert_rows_plan.hpp GgufRecordLayout), into the page CB as the decoder's pages, by the GGUF matmul's reader
// loops (gguf_record_reader.hpp): one-page records directly, MXFP4's as two pages, larger ones staged in the stage CB.
// Codebook formats: the reader looks up its parts of each page (gguf_lookup_split.h). With a bias, the pass's bias
// tiles (one bf16 tile per N tile, after the slice's records) first, into the bias CB, one group slot per group.
alignas(4) std::uint16_t gguf_table_copy[1024 / 2];  // local_level_table

// The reader's lookups of a record's pages: one copy per format, shared by the W2 and W0/W1 streams (kernel size).
template <experimental::gguf::Format FMT, uint32_t pages, uint32_t page, uint32_t parts, uint32_t reader_parts>
__attribute__((noinline)) void lookup_record(const uint32_t first, const std::uint16_t* table) {
    gguf_reader::lookup_pages<FMT, pages>(first, page, table, 0, parts, reader_parts);
}

template <
    uint32_t fmt,
    uint32_t pages_cb,
    uint32_t stage_cb,
    uint32_t record_bytes,
    uint32_t record_stride,
    uint32_t k_groups,
    uint32_t slice_bytes,
    uint32_t page,         // bytes per page CB page
    uint32_t ring,         // page CB pages
    uint32_t unit,         // one-page records per unit
    uint32_t in_flight,    // units / records in flight
    uint32_t bias_cb,      // with a bias
    uint32_t bias_offset>  // with a bias: of its tiles in a slice; else 0
struct GgufStream {
    static constexpr auto FMT = static_cast<experimental::gguf::Format>(fmt);
    static constexpr bool expanded = false;
    using R = gguf_reader::Record<FMT, expanded>;
    static constexpr uint32_t P = R::pages;
    // MXFP4's two pages are read whole (moe_expert_rows_plan.hpp)
    static constexpr bool staged = P > 1 && FMT != experimental::gguf::Format::MXFP4;
    static constexpr uint32_t slots = 3;  // expert_rows_host::kGgufRecordSlots
    static constexpr bool lookups = experimental::gguf::is_codebook<FMT>() && !expanded;
    static constexpr expert_rows::GgufLookupSplit split = expert_rows::gguf_lookup_split<fmt>();
    static_assert(record_bytes == R::bytes, "a record is its scale rows then its codes parts");

    // The page CB's write pointer in its ring of `ring` pages: a pass of a one- or two-page format pushes any number of
    // pages, and the next pass's reads wrap from where it left off.
    static inline uint32_t ring_start = 0;

    // Once, before the first pass: the stage CB's slots (never pushed).
    static FORCE_INLINE void reserve_stage() {
        if constexpr (staged) {
            CircularBuffer(stage_cb).reserve_back(1);
        }
    }

    static FORCE_INLINE void stream_pass(
        const Noc& noc,
        uint32_t bank,
        uint32_t addr,
        uint32_t expert,
        uint32_t first_tile,
        uint32_t tiles,
        uint32_t groups) {
        using namespace experimental::gguf;
        if constexpr (has_bias) {
            static_assert(bias_offset != 0, "a bias has its tiles in the slice");
            constexpr uint32_t bias_tile_bytes = 2048;  // a bf16 tile
            // one group slot at a time: the CB is whole slots, so a slot never crosses its end
            CircularBuffer bias(bias_cb);
            const uint32_t from = addr + expert * slice_bytes + bias_offset + first_tile * bias_tile_bytes;
            for (uint32_t group = 0, tile = 0; group < groups; ++group) {
                const uint32_t real = tiles - tile < expert_rows::group_tiles ? tiles - tile : expert_rows::group_tiles;
                bias.reserve_back(expert_rows::group_tiles);
                if (real != 0) {  // a core of a split ring position may have no tiles in a pass
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, from + tile * bias_tile_bytes),
                        bias.get_write_ptr(),
                        real * bias_tile_bytes);
                    noc_async_read_barrier();
                }
                bias.push_back(expert_rows::group_tiles);
                tile += real;
            }
        }
        CircularBuffer pages(pages_cb);
        uint32_t next = first_tile * k_groups;
        const uint32_t total = tiles * k_groups;
        auto record_address = [&]() {
            return get_noc_addr_from_bank_id<true>(bank, addr + expert * slice_bytes + next++ * record_stride);
        };
        if constexpr (P == 1 && page == record_stride) {
            // a unit is a run of records, one read into consecutive pages; it ends at the ring's end
            gguf_reader::single_page_records<ring, unit, in_flight, page>(
                noc,
                pages,
                total,
                [](uint32_t n, uint32_t at) { return n < ring - at % ring ? n : ring - at % ring; },
                [](uint32_t) { return false; },
                [](uint32_t) {},
                []() {},
                [&](uint32_t j, uint32_t n, uint32_t offset, uint32_t trid, bool) {
                    if (j == 0) {
                        noc_async_read_set_trid(trid);
                        noc_async_read(record_address(), pages.get_write_ptr() + offset, n * record_stride);
                        next += n - 1;
                    }
                },
                ring_start);
            ring_start = (ring_start + total) % ring;
        } else if constexpr (P == 1) {
            gguf_reader::single_page_records<ring, unit, in_flight, page>(
                noc,
                pages,
                total,
                [&](uint32_t offset, uint32_t trid) {
                    noc_async_read_set_trid(trid);
                    noc_async_read(record_address(), pages.get_write_ptr() + offset, record_bytes);
                },
                ring_start);
            ring_start = (ring_start + total) % ring;
        } else if constexpr (FMT == Format::MXFP4) {
            gguf_reader::paired_page_records<FMT, ring, in_flight, page>(
                noc,
                pages,
                total,
                [&](uint32_t offset, uint32_t trid) {
                    noc_async_read_set_trid(trid);
                    noc_async_read(record_address(), pages.get_write_ptr() + offset, record_bytes);
                },
                ring_start);
            ring_start = (ring_start + 2 * total) % ring;
        } else {
            // Level tables of at most 1 KiB are copied to local memory; the larger ones (IQ2_S, IQ1_S, IQ1_M) stay in
            // L1, as this kernel's stack has no room for them.
            [[maybe_unused]] const std::uint16_t* table = nullptr;
            CircularBuffer stage(stage_cb);
            gguf_reader::staged_records<FMT, expanded, page, slots, in_flight>(
                noc,
                pages,
                stage.get_write_ptr(),  // reserved once (reserve_stage), never pushed
                record_stride,
                total,
                [&](uint32_t slot, uint32_t trid) {
                    noc_async_read_set_trid(trid);
                    noc_async_read(record_address(), stage.get_write_ptr() + slot * record_stride, record_bytes);
                },
                [&]() {
                    if constexpr (lookups) {
                        if constexpr (table_entries<FMT>() * 2 <= 1024) {
                            table = local_level_table<FMT>(gguf_table_copy);
                        } else {
                            table = level_table<FMT>();
                        }
                    }
                },
                [&](const uint32_t first, auto&& spread_scales) {
                    spread_scales();
                    if constexpr (lookups) {
                        lookup_record<FMT, P, page, split.parts, split.reader>(first, table);
                        asm volatile("fence" ::: "memory");
                    }
                });
        }
        noc_async_read_set_trid(0);
    }
};

using GgufW2 = GgufStream<
    MOE_W2_GGUF_FMT,
    get_named_compile_time_arg_val("cb_gguf_pages"),
    get_named_compile_time_arg_val("cb_gguf_stage"),
    get_named_compile_time_arg_val("gguf_record_bytes"),
    get_named_compile_time_arg_val("gguf_record_stride"),
    get_named_compile_time_arg_val("gguf_k_groups"),
    get_named_compile_time_arg_val("gguf_slice_bytes"),
    get_named_compile_time_arg_val("gguf_page_bytes"),
    get_named_compile_time_arg_val("gguf_ring_pages"),
    get_named_compile_time_arg_val("gguf_unit"),
    get_named_compile_time_arg_val("gguf_in_flight"),
    get_named_compile_time_arg_val("cb_gguf_bias"),
    get_named_compile_time_arg_val("gguf_bias_offset")>;
#if MOE_W0_W1_GGUF
using GgufW0W1 = GgufStream<
    MOE_W0_W1_GGUF_FMT,
    get_named_compile_time_arg_val("cb_gguf_gu_pages"),
    get_named_compile_time_arg_val("cb_gguf_gu_stage"),
    get_named_compile_time_arg_val("gguf_gu_record_bytes"),
    get_named_compile_time_arg_val("gguf_gu_record_stride"),
    get_named_compile_time_arg_val("gguf_gu_k_groups"),
    get_named_compile_time_arg_val("gguf_gu_slice_bytes"),
    get_named_compile_time_arg_val("gguf_gu_page_bytes"),
    get_named_compile_time_arg_val("gguf_gu_ring_pages"),
    get_named_compile_time_arg_val("gguf_gu_unit"),
    get_named_compile_time_arg_val("gguf_gu_in_flight"),
    get_named_compile_time_arg_val("cb_gguf_gu_bias"),
    get_named_compile_time_arg_val("gguf_gu_bias_offset")>;
#endif
#endif

}  // namespace

void kernel_main() {
    CircularBuffer cb_w(get_named_compile_time_arg_val("cb_w"));
    CircularBuffer cb_routing(get_named_compile_time_arg_val("cb_routing"));
    CircularBuffer cb_ctl(get_named_compile_time_arg_val("cb_ctl"));
    constexpr auto indices_args = TensorAccessorArgs<0>();
    constexpr auto scores_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto mapping_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<mapping_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t bank = get_arg_val<uint32_t>(arg++);  // this ring position's bank (its W2)
    const uint32_t indices_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t scores_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mapping_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t table_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w0_w1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w0_w1_first_tile = get_arg_val<uint32_t>(arg++);
    const uint32_t column_groups = get_arg_val<uint32_t>(arg++);
    const uint32_t first_output_group = get_arg_val<uint32_t>(arg++), output_groups = get_arg_val<uint32_t>(arg++);
    const uint32_t group = get_arg_val<uint32_t>(arg++);
    const uint32_t core_index = get_arg_val<uint32_t>(arg++), program_cores = get_arg_val<uint32_t>(arg++);
    const uint32_t root_x = get_arg_val<uint32_t>(arg++), root_y = get_arg_val<uint32_t>(arg++);
    const uint32_t device_id = get_arg_val<uint32_t>(arg++);
    const bool half_column = get_arg_val<uint32_t>(arg++) == 1;
    const bool half_output = get_arg_val<uint32_t>(arg++) == 1;
    [[maybe_unused]] const uint32_t output_tiles = get_arg_val<uint32_t>(arg++);        // real W2 output tiles
    [[maybe_unused]] const uint32_t first_column_group = get_arg_val<uint32_t>(arg++);  // in this ring position
    if (core_index == expert_rows::idle_core) {
        return;
    }
    const CommonArgs common = common_args();
    const bool root = core_index == 0;

    // ---- routing ----
    const TokenRange range = token_range(core_index, program_cores);
    // entries per token at most: one per k
    const uint32_t capacity = expert_rows::entry_capacity(tokens, top_k, program_cores);
    const uint32_t area_bytes = expert_rows::entry_area_bytes(capacity, l1_alignment);
    const Noc noc;
    cb_routing.reserve_back(1);
    const uint32_t routing = cb_routing.get_write_ptr();
    const auto mapping = TensorAccessor(mapping_args, mapping_addr, mapping_page_bytes);
    const auto indices = TensorAccessor(indices_args, indices_addr, index_page_bytes);
    const auto scores = TensorAccessor(scores_args, scores_addr, index_page_bytes);
    read_routing_inputs(noc, mapping, indices, scores, routing, range, device_id);
    map_to_local_experts(routing, range, device_id);
    const EntryArea area = entry_area(routing, core_index, area_bytes, capacity);
    collect_local_entries(routing, area, range, device_id);
    if (!root) {
        send_entries_to_root(noc, area, area_bytes, root_x, root_y);
    }
    const auto table_dram = TensorAccessor(table_args, table_addr, table_block.bytes);
    const uint32_t table_jobs =
        root
            ? build_routing_table(noc, table_dram, routing, program_cores, area_bytes, capacity, common, root_x, root_y)
            : read_routing_table(noc, routing, root_x, root_y);
    asm volatile("" ::: "memory");  // every table store above is issued before the CB is pushed
    cb_routing.push_back(1);
    const GroupJobs jobs = group_jobs(routing, group, table_jobs);
    publish_group_jobs(cb_ctl, jobs);
    if (jobs.count == 0) {
        noc.async_write_barrier();  // the root's table block
        return;
    }

    // ---- weight stream: passes gate/up(0), gate/up(1), down(0), gate/up(2), down(1), ..., down(jobs - 1) ----
    const CoreGroups groups{
        .w0_w1_first_tile = w0_w1_first_tile,
        .column_groups = column_groups,
        .first_output_group = first_output_group,
        .output_groups = output_groups,
        .half_column = half_column,
        .half_output = half_output};
    const uint32_t passes = 2 * jobs.count;
    StreamCursor cursor(jobs, groups, passes, w0_w1_addr, w2_addr, bank, common.piece_banks_arg);
#if MOE_W2_GGUF
    // the gate/up passes stream their BFLOAT4_B blocks into cb_w as without GGUF (W0/W1 as GGUF records: their
    // records), each down pass its records
    static_assert(!weight_stationary, "W2 as GGUF records takes jobs of one row tile");
    GgufW2::reserve_stage();
#if MOE_W0_W1_GGUF
    GgufW0W1::reserve_stage();
#endif
    [[maybe_unused]] const uint32_t weight_slots = cb_w.get_write_ptr();
    [[maybe_unused]] uint32_t streamed = 0;
    for (uint32_t pass_index = 0; pass_index < passes; ++pass_index) {
        const Pass pass = pass_at(pass_index, passes, jobs.count);
        if (pass.projection == Projection::GateUp) {
#if MOE_W0_W1_GGUF
            GgufW0W1::stream_pass(
                noc,
                bank,
                w0_w1_addr,
                jobs.expert(pass.job),
                expert_rows::group_tiles * first_column_group,
                groups.columns().tiles(),
                column_groups);
#else
            cursor.pass = pass_index;
            const uint32_t blocks = single_pass_blocks(groups, Projection::GateUp);
            stream_weights(noc, cb_w, cursor, blocks, bank, weight_slots, streamed);
            streamed += blocks;
#endif
        } else {
            GgufW2::stream_pass(
                noc,
                bank,
                w2_addr,
                jobs.expert(pass.job),
                expert_rows::group_tiles * first_output_group,
                output_tiles,
                output_groups);
        }
    }
#else
    stream_weights(noc, cb_w, cursor, stream_blocks(jobs, groups, passes), bank, cb_w.get_write_ptr());
#endif
    noc.async_write_barrier();  // the root's table block
}
