// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The call's expert schedule: which of the chip's local experts run this call, in which order, in which pieces. Every
// data-movement kernel of the op builds it on device from the routing's token counts; they all read the same inputs
// and run the same code, so every core builds the same schedule and the roles stay in step without a host round trip.
// A data-movement kernel hands it to the compute kernel on its core as the schedule page (schedule_meta.hpp).
//
// ---- Inputs ----
//
// Three uint32 row-major DRAM tensors the routing writes on device each call, one page each:
//
//   tensor             | shape  | word i
//   -------------------+--------+-----------------------------------------------------------------------------------
//   counts             | [1, G] | tokens routed to global expert i this call (G: the model's routed experts)
//   regions            | [1, G] | the first row of global expert i's tokens in the dispatch buffer (a multiple of 32)
//   global_expert_ids  | [1, E] | the global id of this chip's local expert i (E: the chip's experts)
//
// and kScheduleArgs runtime args (from the index the kernel passes to load_schedule; the same on every core):
//
//   arg | contents
//   ----+--------------------------------------------------------------------------------------------------------------
//   0   | counts address
//   1   | regions address
//   2   | bytes of a counts / regions row (4 G)
//   3   | lowest token count served: an expert with fewer tokens is skipped (weights included)
//   4   | highest token count served: an expert with more tokens is skipped
//   5   | global_expert_ids address
//   6   | bytes of global_expert_ids (4 E)
//
// Example: G = 8, E = 4, chip 1 holds global experts 4..7, 128 rows per sub-block:
//
//   global_expert_ids = [  4,   5,   6,   7]
//   counts            = [.., .., .., .., 300,   0,  40,   7]
//   regions           = [.., .., .., ..,   0, 320, 320, 384]
//
// Local expert 0 has 300 tokens in dispatch rows 0..299, local expert 1 none, local expert 2 has 40 tokens in rows
// 320..359 and local expert 3 has 7 tokens in rows 384..390.
//
// ---- The schedule ----
//
// A list of entries; an entry is a run of sub-blocks (rows_per_sub_block token rows each, an expert's last one short)
// of one local expert. An entry's gate/up weights come from a load: one expert's gate/up weights, streamed into one
// region of the gate/up cores' weight ring and freed after the load's last use. The initial order has one entry
// and one load per active expert, sorted by decreasing sub-block count with ties in local expert order.
// The shortest run goes last to minimize compute after the last weight load. For the example above:
//
//   entry | expert | first row | tokens | sub-blocks | load | load's last use
//   ------+--------+-----------+--------+------------+------+----------------
//   0     | 0      | 0         | 300    | 3          | 0    | yes
//   1     | 2      | 320       | 40     | 1          | 1    | yes
//   2     | 3      | 384       | 7      | 1          | 2    | yes
//
// Every role walks the entries in this order: the x path, the gate/up and down compute, the y writes.
//
// ---- Pinning (pin_chunk_sub_blocks != 0) ----
//
// A short run has little compute to hide its own weight reads. Interleave short runs with chunks of a
// long run so the short runs' weights arrive while the long run computes. Here H is one sub-block of
// the hot expert, and c1..c3 are short runs on three other experts.
//
//   plain:   H H H H H H | c1 | c2 | c3      (c1..c3 each wait for their weights, nothing to overlap them with)
//   pinned:  H H | c1 | H H | c2 | H H | c3  (c1's weights stream in while the first H chunk computes, and so on)
//
// Keep the hot expert's gate/up weights in one region across all its chunks. Short runs reuse the other
// region. If down weights also stay resident, a second long run can take over that region after the last
// short load of the first run. Otherwise, down rereads its weights for each chunk.
//
// On eligible layouts, a schedule with no splits can still alternate long and short loads. It keeps
// the shortest run last and needs no pinned weights.
//
// ---- Ring regions ----
//
// Loads land in the gate/up weight ring in load order, one region each. The ring's receivers grant slots by count and
// the compute frees a load's slots after its last use, so load l lands in the region freed by the (l - R)-th load to
// retire (R: gate_up_ring_regions), and that retirement must come before load l's first use, or the schedule would
// deadlock. The plain order always satisfies it (load l in region l % R); a pinned order that does not is dropped.
#pragma once

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "schedule_meta.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

// the schedule's runtime args (the table above)
constexpr uint32_t kScheduleArgs = 7;
// rows in a tile, and row tiles in a full sub-block
constexpr uint32_t kTileRows = tt::constants::TILE_HEIGHT;
constexpr uint32_t kSubBlockRowTiles = flat_options::rows_per_sub_block / kTileRows;

// CB 7 is the schedule's scratch, four buffers of schedule_scratch_bytes: the BRISC's two, then the NCRISC's two
// (a RISC reads the counts and ids rows into its first buffer, the regions row into its second).
enum class ScratchOwner { Brisc, Ncrisc };
inline uint32_t schedule_scratch(ScratchOwner owner) {
    return get_write_ptr(tt::CBIndex::c_7) +
           (owner == ScratchOwner::Ncrisc ? 2 * flat_options::schedule_scratch_bytes : 0);
}

struct ExpertSchedule {
    uint32_t entries = 0;           // schedule entries
    uint32_t total_sub_blocks = 0;  // sub-blocks over all entries
    // per entry
    uint32_t first_row[schedule_page::kMaxEntries];   // its first row in the dispatch buffer (a multiple of 32)
    uint32_t tokens[schedule_page::kMaxEntries];      // its tokens
    uint16_t sub_blocks[schedule_page::kMaxEntries];  // its sub-blocks
    uint8_t expert[schedule_page::kMaxEntries];       // its local expert
    uint8_t load[schedule_page::kMaxEntries];         // its gate/up weight load
    uint8_t last_use[schedule_page::kMaxEntries];     // 1: the load's last use
    // per load, in stream order
    uint32_t loads = 0;
    uint8_t load_expert[flat_options::max_experts];  // its local expert
    uint8_t load_region[flat_options::max_experts];  // its ring region
    uint32_t max_tokens = 0;                         // the most tokens of an entry
    // rows a sub-block in this schedule's unit: the compute's (flat_options::rows_per_sub_block), or the x path's
    // (x_rows_per_sub_block) once to_x_schedule has converted it. The row-tile helpers below use it, so they always
    // count in the schedule's own unit.
    uint32_t rows_per_sub_block = flat_options::rows_per_sub_block;
};

// Row tiles holding tokens in entry `entry`'s last sub-block (of the schedule's rows_per_sub_block).
inline uint32_t last_sub_block_row_tiles(const ExpertSchedule& schedule, uint32_t entry) {
    const uint32_t rows = schedule.tokens[entry] - (schedule.sub_blocks[entry] - 1u) * schedule.rows_per_sub_block;
    return (rows + kTileRows - 1) / kTileRows;
}

// The x path's view of a schedule: every entry's sub-blocks counted at flat_options::x_rows_per_sub_block rows (with
// row passes, a compute sub-block's x arrives as one x sub-block a pass, in pass order).
inline void to_x_schedule(ExpertSchedule& schedule) {
    schedule.rows_per_sub_block = flat_options::x_rows_per_sub_block;
    schedule.total_sub_blocks = 0;
    for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
        schedule.sub_blocks[entry] =
            (schedule.tokens[entry] + flat_options::x_rows_per_sub_block - 1) / flat_options::x_rows_per_sub_block;
        schedule.total_sub_blocks += schedule.sub_blocks[entry];
    }
}

// Row tiles holding tokens in the schedule's sub-block `sub_block` (counted over all entries, in schedule order): a
// full sub-block's for all but an entry's last. The x path ships only those; the compute computes only those.
inline uint32_t sub_block_row_tiles(const ExpertSchedule& schedule, uint32_t sub_block) {
    for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
        if (sub_block < schedule.sub_blocks[entry]) {
            return sub_block + 1u == schedule.sub_blocks[entry] ? last_sub_block_row_tiles(schedule, entry)
                                                                : schedule.rows_per_sub_block / kTileRows;
        }
        sub_block -= schedule.sub_blocks[entry];
    }
    return schedule.rows_per_sub_block / kTileRows;
}

// The loads' ring regions from the order the loads retire in (see Ring regions); false if some load would wait on a
// retirement that comes after its first use.
template <uint32_t regions = flat_options::gate_up_ring_regions>
inline bool assign_ring_regions(ExpertSchedule& schedule) {
    constexpr uint8_t kNone = 0xFF;
    // (8-bit: entries < kMaxEntries < 255; the RISC's local memory holds the stack, the schedule and the pin copy)
    uint8_t retire_entry[flat_options::max_experts], retire_load[flat_options::max_experts];
    uint8_t first_use[flat_options::max_experts];
    uint32_t retired = 0;
    for (uint32_t load = 0; load < schedule.loads; ++load) {
        first_use[load] = kNone;
    }
    for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
        if (first_use[schedule.load[entry]] == kNone) {
            first_use[schedule.load[entry]] = entry;
        }
        if (schedule.last_use[entry]) {
            retire_entry[retired] = entry;
            retire_load[retired++] = schedule.load[entry];
        }
    }
    for (uint32_t load = 0; load < schedule.loads; ++load) {
        if (load < regions) {
            schedule.load_region[load] = load;
            continue;
        }
        if (retire_entry[load - regions] >= first_use[load]) {
            return false;
        }
        schedule.load_region[load] = schedule.load_region[retire_load[load - regions]];
    }
    return true;
}

// Split up to two long runs, one at a time. Each intervening cold expert uses the other
// ring region. Keep the plain order if the ring cannot accommodate this schedule.
inline void pin_hot_expert(ExpertSchedule& schedule) {
    if constexpr (flat_options::pin_chunk_sub_blocks == 0) {
        return;
    }
    // (1 when off: the code below is compiled either way)
    constexpr uint32_t chunk_sub_blocks = flat_options::pin_chunk_sub_blocks ? flat_options::pin_chunk_sub_blocks : 1;
    if (schedule.entries < 2 || schedule.entries > flat_options::max_experts) {
        return;
    }
    // build_schedule already sorted by descending sub-blocks and counted them.
    // Uniform inputs can skip the entire pinning path in constant time.
    constexpr uint32_t hot = 0;
    const uint32_t hot_sub_blocks = schedule.sub_blocks[hot];
    uint32_t cold_limit = 2;
    if constexpr (flat_options::pin_min_ratio > 0) {
        const uint32_t rest = schedule.total_sub_blocks - hot_sub_blocks;
        const uint32_t peers = schedule.entries - 1;
        // A split pays off at lower skew when both projections reuse the weights.
        constexpr uint32_t relaxed = (flat_options::pin_min_ratio + 1) / 2;
        constexpr uint32_t rows = flat_options::rows_per_sub_block;
        const bool reuse = flat_options::down_weights_per_load && hot_sub_blocks * rows >= 512;
        const uint32_t ratio = reuse ? relaxed : flat_options::pin_min_ratio;
        if (hot_sub_blocks * peers < ratio * rest) {
            return;
        }
        // At 64 rows per block, allow three-block loads to cover a long tail.
        if constexpr (rows == 64 && flat_options::down_weights_per_load && chunk_sub_blocks == 1) {
            if (rest >= 5 * peers) {
                cold_limit = 3;
            }
        }
    }
    // the other experts in their new order: the cold ones first (they go between the hot chunks), then the larger ones
    uint8_t others[flat_options::max_experts];
    uint32_t cold = 0, other_count = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
            if (entry != hot && (schedule.sub_blocks[entry] <= cold_limit) == (pass == 0)) {
                others[other_count++] = entry;
                cold += pass == 0;
            }
        }
    }
    uint32_t chunks = hot_sub_blocks / chunk_sub_blocks;
    chunks = chunks < cold + 1 ? chunks : cold + 1;  // one chunk per cold expert, and one more
    if (chunks < 2) {
        return;
    }
    // the plain entries (at most max_experts: a whole ExpertSchedule copy overflows the RISC stack at 64 experts)
    struct {
        uint32_t entries, first_row[flat_options::max_experts], tokens[flat_options::max_experts];
        uint16_t sub_blocks[flat_options::max_experts];
        uint8_t expert[flat_options::max_experts];
    } plain;
    plain.entries = schedule.entries;
    for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
        plain.first_row[entry] = schedule.first_row[entry];
        plain.tokens[entry] = schedule.tokens[entry];
        plain.sub_blocks[entry] = schedule.sub_blocks[entry];
        plain.expert[entry] = schedule.expert[entry];
    }
    constexpr uint32_t rows_per_sub_block = flat_options::rows_per_sub_block;
    uint32_t placed = 0, next_other = 0;
    auto put =
        [&](uint32_t source, uint32_t first_row, uint32_t tokens, uint32_t sub_blocks, uint32_t load, bool last_use) {
            schedule.expert[placed] = plain.expert[source];
            schedule.first_row[placed] = first_row;
            schedule.tokens[placed] = tokens;
            schedule.sub_blocks[placed] = sub_blocks;
            schedule.load[placed] = load;
            schedule.last_use[placed] = last_use;
            ++placed;
        };
    // With two resident slots the hot expert uses one and each cold expert uses the other.
    // If a second long run would be left at the end, give it a share of the cold loads.
    // The second long run can prefetch into the last cold load's region. Its first
    // cold load then reuses the first long run's region after that run retires.
    uint32_t next_load = 0;
    auto emit = [&](uint32_t source) {
        schedule.load_expert[next_load] = plain.expert[source];
        put(source, plain.first_row[source], plain.tokens[source], plain.sub_blocks[source], next_load++, true);
    };
    auto interleave = [&](uint32_t source, uint32_t groups, bool balance) {
        const uint32_t load = next_load++;
        schedule.load_expert[load] = plain.expert[source];
        const uint32_t blocks = plain.sub_blocks[source];
        uint32_t done = 0;
        for (uint32_t group = 0; group < groups; ++group) {
            // Evenly space rounding remainders across a pair of runs. Preserve the old
            // front-loaded order when only one expert is split.
            const uint32_t count = balance ? ((group + 1) * blocks + groups / 2) / groups - done
                                           : blocks / groups + (group < blocks % groups ? 1 : 0);
            const uint32_t left = plain.tokens[source] - done * rows_per_sub_block;
            const uint32_t n = left < count * rows_per_sub_block ? left : count * rows_per_sub_block;
            put(source, plain.first_row[source] + done * rows_per_sub_block, n, count, load, group + 1 == groups);
            done += count;
            if (group + 1 < groups) {
                emit(others[next_other++]);
            }
        }
    };
    uint32_t tail = cold;
    if (chunk_sub_blocks == 1 && flat_options::down_weights_per_load && cold >= 2 && cold < other_count &&
        plain.sub_blocks[others[cold]] >= 4) {
        // Shortest cold runs first. Each intervening load adds at most one entry,
        // so total entries stay below 2 * local_experts.
        for (uint32_t j = 0; j < cold / 2; ++j) {
            const uint8_t t = others[j];
            others[j] = others[cold - 1 - j];
            others[cold - 1 - j] = t;
        }
        const uint32_t second = others[tail++];
        const uint32_t second_blocks = plain.sub_blocks[second];
        const uint32_t total = hot_sub_blocks + second_blocks;
        uint32_t share = (cold * second_blocks + total / 2) / total;
        share = share < second_blocks ? share : second_blocks - 1;
        const uint32_t first = cold - share < hot_sub_blocks ? cold - share : hot_sub_blocks - 1;
        interleave(hot, first + 1, true);
        interleave(second, share + 1, true);
    } else {
        interleave(hot, chunks, false);
    }
    while (next_other < cold) {
        emit(others[next_other++]);
    }
    while (tail < other_count) {
        emit(others[tail++]);
    }
    schedule.entries = placed;
    if (!assign_ring_regions(schedule)) {  // back to the plain order
        schedule.entries = plain.entries;
        for (uint32_t entry = 0; entry < plain.entries; ++entry) {
            schedule.first_row[entry] = plain.first_row[entry];
            schedule.tokens[entry] = plain.tokens[entry];
            schedule.sub_blocks[entry] = plain.sub_blocks[entry];
            schedule.expert[entry] = plain.expert[entry];
            schedule.load[entry] = entry;
            schedule.last_use[entry] = 1;
            schedule.load_expert[entry] = plain.expert[entry];
        }
    }
}

// The plain schedule from the local experts' token counts alone (tokens_of(e) / first_row_of(e): local expert e's
// count and first dispatch row), before pinning.
template <typename TokensOf, typename FirstRowOf>
inline void build_schedule(
    ExpertSchedule& schedule,
    uint32_t local_experts,
    uint32_t lowest_tokens,
    uint32_t highest_tokens,
    TokensOf tokens_of,
    FirstRowOf first_row_of) {
    constexpr uint32_t rows_per_sub_block = flat_options::rows_per_sub_block;
    schedule.entries = 0;
    schedule.total_sub_blocks = 0;
    schedule.max_tokens = 0;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        const uint32_t tokens = tokens_of(expert);
        if (tokens == 0 || tokens < lowest_tokens || tokens > highest_tokens) {
            continue;
        }
        const uint32_t entry = schedule.entries++;
        schedule.expert[entry] = expert;
        schedule.tokens[entry] = tokens;
        schedule.first_row[entry] = first_row_of(expert);
        schedule.sub_blocks[entry] = (tokens + rows_per_sub_block - 1) / rows_per_sub_block;
        schedule.load[entry] = entry;
        schedule.last_use[entry] = 1;
        schedule.load_expert[entry] = expert;
        schedule.total_sub_blocks += schedule.sub_blocks[entry];
        schedule.max_tokens = tokens > schedule.max_tokens ? tokens : schedule.max_tokens;
    }
    schedule.loads = schedule.entries;
    // most sub-blocks first (ties: local expert order; an insertion sort, stable)
    for (uint32_t entry = 1; entry < schedule.entries; ++entry) {
        for (uint32_t at = entry; at > 0 && schedule.sub_blocks[at] > schedule.sub_blocks[at - 1]; --at) {
            const uint32_t first_row = schedule.first_row[at], tokens = schedule.tokens[at];
            const uint16_t sub_blocks = schedule.sub_blocks[at];
            const uint8_t expert = schedule.expert[at];
            schedule.first_row[at] = schedule.first_row[at - 1];
            schedule.tokens[at] = schedule.tokens[at - 1];
            schedule.sub_blocks[at] = schedule.sub_blocks[at - 1];
            schedule.expert[at] = schedule.expert[at - 1];
            schedule.load_expert[at] = schedule.expert[at];
            schedule.first_row[at - 1] = first_row;
            schedule.tokens[at - 1] = tokens;
            schedule.sub_blocks[at - 1] = sub_blocks;
            schedule.expert[at - 1] = expert;
            schedule.load_expert[at - 1] = expert;
        }
    }
}

// LAB (FLAT_ORDER): reorder an unsplit schedule so the work so far tracks the weight loads so far. The entries are
// sorted by decreasing sub-blocks: take the longest left while the work is at or behind its average, else the shortest
// left. 1: work in sub-blocks, 2: in row tiles.
template <uint32_t mode>
inline void balance_unpinned_loads(ExpertSchedule& schedule) {
    const uint32_t n = schedule.entries;
    if (n != schedule.loads || n < 4) {
        return;
    }
    auto work = [&](uint32_t e) -> uint32_t {
        return mode == 2 ? (schedule.tokens[e] + kTileRows - 1) / kTileRows : schedule.sub_blocks[e];
    };
    uint32_t total = 0;
    for (uint32_t e = 0; e < n; ++e) {
        total += work(e);
    }
    uint8_t from[flat_options::max_experts];
    uint32_t a = 0, b = n - 1, taken = 0;
    // (the shortest stays last)
    for (uint32_t at = 0; at + 1 < n; ++at) {
        const bool longest = taken * n <= at * total;
        const uint32_t e = longest ? a++ : --b;
        from[at] = e;
        taken += work(e);
    }
    from[n - 1] = n - 1;
    auto permute = [&](auto& field) {
        std::remove_reference_t<decltype(field[0])> copy[flat_options::max_experts];
        for (uint32_t i = 0; i < n; ++i) {
            copy[i] = field[i];
        }
        for (uint32_t i = 0; i < n; ++i) {
            field[i] = copy[from[i]];
        }
    };
    permute(schedule.tokens);
    permute(schedule.first_row);
    permute(schedule.expert);
    permute(schedule.load_expert);
    permute(schedule.sub_blocks);
}

// Reads the inputs (runtime args from `args`, see Inputs) into `scratch` (this RISC's two buffers of CB 7:
// schedule_scratch) and builds the schedule: the plain order, pinned when it applies, its ring regions.
template <uint32_t local_experts>
inline void load_schedule(ExpertSchedule& schedule, uint32_t args, uint32_t scratch) {
    static_assert(local_experts <= flat_options::max_experts);
    constexpr uint32_t buffer_bytes = flat_options::schedule_scratch_bytes;
    const uint32_t counts_address = moe_block_args::arg(args), regions_address = moe_block_args::arg(args + 1);
    const uint32_t row_bytes = moe_block_args::arg(args + 2);
    const uint32_t lowest_tokens = moe_block_args::arg(args + 3), highest_tokens = moe_block_args::arg(args + 4);
    const uint32_t ids_address = moe_block_args::arg(args + 5), ids_bytes = moe_block_args::arg(args + 6);
    // (DRAM reads land at the DRAM read alignment: the host's flat_schedule_scratch_bytes rounds both the same way)
    auto dram_aligned = [](uint32_t bytes) { return (bytes + DRAM_ALIGNMENT - 1) / DRAM_ALIGNMENT * DRAM_ALIGNMENT; };
    const uint32_t row_read_bytes = dram_aligned(row_bytes);
    // the ids after the counts row (host: schedule_scratch_bytes holds both, each rounded up)
    const uint32_t ids_l1 = scratch + row_read_bytes;
    const uint32_t ids_read_bytes = dram_aligned(ids_bytes);
    if constexpr (flat_options::is_schedule_leader != 0) {
        // Leader (x feeder 0, NCRISC on NOC0): reads schedule from DRAM once, then notifies all worker cores.
        const auto counts_reader = TensorAccessor(flat_acc::counts, counts_address, row_bytes);
        const auto regions_reader = TensorAccessor(flat_acc::regions, regions_address, row_bytes);
        const auto ids_reader = TensorAccessor(flat_acc::ids, ids_address, ids_bytes);
        noc_async_read(counts_reader.get_noc_addr(0), scratch, row_read_bytes);
        noc_async_read(regions_reader.get_noc_addr(0), scratch + buffer_bytes, row_read_bytes);
        noc_async_read(ids_reader.get_noc_addr(0), ids_l1, ids_read_bytes);
        noc_async_read_barrier();
        // Other workers can start weight traffic as soon as they see SCHED_READY.
        // Keep this notification unicast too, so a NoC 0 multicast cannot overlap those reads.
        const uint32_t ready_sem_addr = get_semaphore(flat_options::schedule_ready_sem);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr), 1);
        const uint32_t num_recipients = get_common_arg_val<uint32_t>(0);
        for (uint32_t i = 0; i < num_recipients; ++i) {
            const uint32_t recipient_xy = get_common_arg_val<uint32_t>(i + 1);
            noc_semaphore_inc(get_noc_addr(recipient_xy >> 16, recipient_xy & 0xFFFF, ready_sem_addr), 1);
        }
        noc_async_atomic_barrier();
    } else {
        // Non-leader cores wait for leader signal and pull the schedule from leader L1 (NCRISC scratch in CB 7).
        volatile tt_l1_ptr uint32_t* schedule_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::schedule_ready_sem));
        while (*schedule_ready == 0) {
            invalidate_l1_cache();
        }
        invalidate_l1_cache();
        constexpr uint32_t leader_xy = flat_options::schedule_leader_xy;
        const uint32_t leader_scratch = schedule_scratch(ScratchOwner::Ncrisc);
        noc_async_read(
            get_noc_addr(leader_xy >> 16, leader_xy & 0xFFFF, leader_scratch),
            scratch,
            row_read_bytes + ids_read_bytes);
        noc_async_read(
            get_noc_addr(leader_xy >> 16, leader_xy & 0xFFFF, leader_scratch + buffer_bytes),
            scratch + buffer_bytes,
            row_read_bytes);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + buffer_bytes);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    build_schedule(
        schedule,
        local_experts,
        lowest_tokens,
        highest_tokens,
        [&](uint32_t expert) { return counts[ids[expert]]; },
        [&](uint32_t expert) { return regions[ids[expert]]; });
    pin_hot_expert(schedule);
    if constexpr (get_named_compile_time_arg_val("alternate_unpinned_loads") != 0) {
        // Alternate long and short loads only on long schedules with enough compute per load.
        // These cutoffs separate the measured 4x4 GLM and Kimi 10K calls from the 2.5K and 5K calls.
        // Leave split runs intact. Unsplit loads retire in order, so only their payload moves.
        // Keep the shortest load at the tail.
        constexpr uint32_t kMinSubBlocks = 64;
        constexpr uint32_t kMinSubBlocksPerLoad = 3;
        if (schedule.entries == schedule.loads && schedule.entries > 2 && schedule.total_sub_blocks >= kMinSubBlocks &&
            schedule.total_sub_blocks >= kMinSubBlocksPerLoad * schedule.loads) {
            for (uint32_t a = 1, b = schedule.entries - 2; a < b; a += 2, b -= 2) {
                auto exchange = [&](auto& field) {
                    const auto temp = field[a];
                    field[a] = field[b];
                    field[b] = temp;
                };
                exchange(schedule.tokens);
                exchange(schedule.first_row);
                exchange(schedule.expert);
                exchange(schedule.load_expert);
                exchange(schedule.sub_blocks);
            }
        }
    }
    if constexpr (get_named_compile_time_arg_val("schedule_order") != 0) {
        balance_unpinned_loads<get_named_compile_time_arg_val("schedule_order")>(schedule);
    }
    assign_ring_regions(schedule);  // (the plain order: always assignable)
    // The down ring may hold more loads than the gate/up ring: the order was checked with the gate/up regions, and an
    // order valid with R regions is valid with more. Only the down cores' kernels have a down ring.
    if constexpr (flat_options::down_weights_per_load && flat_options::down_weight_ring_blocks != 0) {
        constexpr uint32_t per = flat_options::down_blocks_per_expert ? flat_options::down_blocks_per_expert : 1;
        constexpr uint32_t down_regions = flat_options::down_weight_ring_blocks / per;
        if constexpr (down_regions > flat_options::gate_up_ring_regions) {
            assign_ring_regions<down_regions>(schedule);
        }
    }
}

// Hands the schedule to this core's compute kernel: one page of `page_cb` (schedule_meta.hpp).
inline void publish_schedule(const ExpertSchedule& schedule, uint32_t page_cb) {
    static_assert(schedule_page::kWords * 4 <= flat_options::schedule_page_bytes, "CB 6 page (schedule_page_bytes)");
    cb_reserve_back(page_cb, 1);
    volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(page_cb));
    page[schedule_page::kEntries] = schedule.entries;
    page[schedule_page::kTotalSubBlocks] = schedule.total_sub_blocks;
    for (uint32_t entry = 0; entry < schedule.entries; ++entry) {
        const uint32_t load = schedule.load[entry];
        page[schedule_page::kSubBlocks + entry] = schedule.sub_blocks[entry];
        page[schedule_page::kLoadWord + entry] =
            schedule_page::load_word(load, schedule.load_region[load], schedule.last_use[entry] != 0);
        page[schedule_page::kLastRowTiles + entry] = last_sub_block_row_tiles(schedule, entry);
    }
    cb_push_back(page_cb, 1);
}
