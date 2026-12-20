// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routing_index: top-k expert ids (moe_router's UINT16 TILE routing [..., T, 3 top_k]: the ids in columns
// [0, top_k) of each row's first tile column) -> the routed experts' counts, region offsets, x_row_index and
// combine_row_index. Runs on both data-movement RISCs of every core: worker v = 2 * core + risc, each with its own
// half of the scratch CB. Phases, with a barrier over all workers after 1 and 2:
//   1. scan: worker v < num_chunks reads token rows [v * chunk_rows, ...) (ids_batch_rows at a time), keeps each
//      pair's local slot (uint16) and counts the pairs per slot (and, with ring balancing, per owner device); then
//      lists each slot's rows (uint16 offsets in the chunk, slot after slot) and keeps each slot's first list entry.
//      Counts, list starts and lists stay in L1 for the other workers.
//   2. column sums: worker v sums count words [4 g, 4 g + 4) (g = v, v + workers, ...) over the chunks, and writes
//      each chunk's worker its exclusive prefix (the pairs of the chunks before it) and every worker the totals.
//   3. every worker makes the same plan from the totals: per slot its rows here (ring balancing:
//      moe_ring_balance.hpp) and its region (offsets 16-aligned, so every x_row_index write is 64-byte aligned).
//      Worker 0 writes the counts and offsets; slot s's rows are gathered from the chunks' lists by worker
//      s % workers into x_row_index; worker c writes chunk c's combine_row_index rows (region offset + rank, or
//      0xFFFFFFFF).
// Rows of a slot stay in token order, and a pair's rank in combine_row_index counts the same order.
// combine_row_index is a UINT32 TILE tensor [..., T, k]: a batch of 32 rows is written as two 1 KB faces (columns
// 0-15), or row by row when T is not a multiple of 32 (the ids are read the same way).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_ring_balance.hpp"

namespace {

constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t RISC = get_named_compile_time_arg_val("risc");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t L = get_named_compile_time_arg_val("num_local");
constexpr uint32_t G = get_named_compile_time_arg_val("num_experts");
constexpr uint32_t R = get_named_compile_time_arg_val("ring_size");  // 1: no ring balancing
constexpr uint32_t D = get_named_compile_time_arg_val("experts_per_device");
constexpr uint32_t NUM_CORES = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t NV = 2 * NUM_CORES;  // workers
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t C = get_named_compile_time_arg_val("chunk_rows");
constexpr uint32_t P = get_named_compile_time_arg_val("num_chunks");
constexpr uint32_t W = get_named_compile_time_arg_val("count_row_words");  // >= L + R, a multiple of 4
constexpr uint32_t IB = get_named_compile_time_arg_val("ids_batch_rows");  // a multiple of 32
constexpr uint32_t ROW_STRIDE = get_named_compile_time_arg_val("row_stride");
constexpr uint32_t XRI_ENTRIES = get_named_compile_time_arg_val("x_row_index_entries");
constexpr uint32_t GATHER_ENTRIES = get_named_compile_time_arg_val("gather_entries");
constexpr uint32_t GATHER_IN_BYTES = get_named_compile_time_arg_val("gather_in_bytes");
constexpr uint32_t SCRATCH_BYTES = get_named_compile_time_arg_val("scratch_bytes");  // per worker
// scratch layout (bytes)
constexpr uint32_t O_COUNTS = get_named_compile_time_arg_val("o_counts");  // the chunk's counts [W] (read by others)
constexpr uint32_t O_STARTS = get_named_compile_time_arg_val("o_starts");  // its slots' first list entries [L] (same)
constexpr uint32_t O_LISTS = get_named_compile_time_arg_val("o_lists");    // its lists (same)
constexpr uint32_t O_BEFORE = get_named_compile_time_arg_val("o_before");  // [W] earlier chunks' pairs (from others)
constexpr uint32_t O_TOTAL = get_named_compile_time_arg_val("o_total");    // [W] all chunks' pairs (from others)
constexpr uint32_t O_PSLOT = get_named_compile_time_arg_val("o_pslot");    // the chunk's pairs on local slots
constexpr uint32_t O_MAP = get_named_compile_time_arg_val("o_map");        // global expert -> local slot (uint16)
constexpr uint32_t O_TABLE = get_named_compile_time_arg_val("o_table");
constexpr uint32_t O_IDS = get_named_compile_time_arg_val("o_ids");            // IB id rows
constexpr uint32_t O_OUT_ROWS = get_named_compile_time_arg_val("o_out_rows");  // 32 combine_row_index rows
constexpr uint32_t O_COLUMN = get_named_compile_time_arg_val("o_column");      // per chunk 32 bytes, then 16
constexpr uint32_t O_SLOTS = get_named_compile_time_arg_val("o_slots");        // 4 x L words
constexpr uint32_t O_GATHER_IN = get_named_compile_time_arg_val("o_gather_in");
constexpr uint32_t O_GATHER_OUT = get_named_compile_time_arg_val("o_gather_out");
constexpr uint32_t O_EXPERTS = get_named_compile_time_arg_val("o_experts");  // counts [G], offsets [G]
constexpr uint32_t SEM_ARRIVE = get_named_compile_time_arg_val("sem_arrive");
constexpr uint32_t SEM_GO = get_named_compile_time_arg_val("sem_go");
constexpr uint32_t COUNTS_STRIDE = get_named_compile_time_arg_val("counts_stride");
constexpr uint32_t IDS_PAGE = get_named_compile_time_arg_val("ids_page_bytes");
constexpr uint32_t IDS_T = get_named_compile_time_arg_val("ids_rows");  // T
constexpr uint32_t IDS_T_TILES = (IDS_T + 31) / 32;
constexpr uint32_t IDS_COLUMN_TILES = (3 * K + 31) / 32;
// whole tiles hold whole batches (the host makes the chunks tile-aligned): a batch's ids are two 512-byte faces
constexpr bool IDS_FACES = IDS_T % 32 == 0;
// the tile holding token row `row`'s ids (its first tile column)
FORCE_INLINE uint32_t ids_page(uint32_t row) {
    return ((row / IDS_T) * IDS_T_TILES + (row % IDS_T) / 32) * IDS_COLUMN_TILES;
}
constexpr uint32_t CRI_PAGE = get_named_compile_time_arg_val("cri_page_bytes");
// Pair lists: each combine_row_index tile also carries, in its face 1 (columns 16-31 of rows 0-15, unused by the
// [..., T, K] tensor), the tile's pairs on this device in row-then-choice order: word 0 their count, then per pair
// expert output row << 8 | row in the tile << 3 | choice (moe_routed_combine's pair_lists input). Whole tiles per T only.
constexpr bool PAIR_LISTS = get_named_compile_time_arg_val("pair_lists") != 0;

constexpr uint32_t NO_SLOT = 0xFFFF;
constexpr uint32_t SKIP = 0xFFFFFFFFu;

FORCE_INLINE uint32_t owner(uint32_t g) { return (g / D) % R; }

// The per-pair loops' lookups and counters in the RISC's local data RAM (2-cycle loads, 1-cycle stores; L1 loads take
// 8 or more cycles and stall the in-order core) when they fit: the expert -> slot map, the chunk's counts (copied to
// L1 after the scan, where the other workers read them) and the running position per slot.
constexpr bool LOCAL_MAPS = G * 2 + W * 4 + L * 4 <= 4096;
uint16_t local_slot_of[LOCAL_MAPS ? G : 1];
uint32_t local_counts[LOCAL_MAPS ? W : 1];
uint32_t local_run[LOCAL_MAPS ? L : 1];
FORCE_INLINE uint32_t round16(uint32_t n) { return (n + 15) & ~15u; }

}  // namespace

void kernel_main() {
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto table_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto xri_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto cri_args = TensorAccessorArgs<xri_args.next_compile_time_args_offset()>();
    const auto ids_acc = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(0), IDS_PAGE);
    const auto table_acc = TensorAccessor(table_args, get_common_arg_val<uint32_t>(1), L * 4);
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(2), G * 4);
    const auto offsets_acc = TensorAccessor(offsets_args, get_common_arg_val<uint32_t>(3), G * 4);
    const auto xri_acc = TensorAccessor(xri_args, get_common_arg_val<uint32_t>(4), XRI_ENTRIES * 4);
    const auto cri_acc = TensorAccessor(cri_args, get_common_arg_val<uint32_t>(5), CRI_PAGE);
    constexpr uint32_t CORE_ARGS = 6;  // then each core's NoC x | y << 16

    Noc noc;
    CircularBuffer scratch(cb_scratch);
    const uint32_t base0 = scratch.get_write_ptr();  // worker 2 c + r: base0 + r * SCRATCH_BYTES on core c
    const uint32_t base = base0 + RISC * SCRATCH_BYTES;
    // address `at` (an offset in a worker's scratch) of worker v
    const auto worker_noc = [&](uint32_t v, uint32_t at) {
        const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + v / 2);
        return get_noc_addr(xy & 0xFFFF, xy >> 16, base0 + (v % 2) * SCRATCH_BYTES + at);
    };
    uint32_t* counts_l1 = reinterpret_cast<uint32_t*>(base + O_COUNTS);
    uint32_t* counts = LOCAL_MAPS ? local_counts : counts_l1;
    uint32_t* starts = reinterpret_cast<uint32_t*>(base + O_STARTS);
    uint16_t* lists = reinterpret_cast<uint16_t*>(base + O_LISTS);
    // the chunk's pairs on a local slot, in row-then-choice order: row offset << 16 | choice << 12 | slot
    uint32_t* plocal = reinterpret_cast<uint32_t*>(base + O_PSLOT);
    uint32_t npl = 0;
    uint16_t* slot_of = LOCAL_MAPS ? local_slot_of : reinterpret_cast<uint16_t*>(base + O_MAP);
    const uint32_t* table = reinterpret_cast<const uint32_t*>(base + O_TABLE);
    const uint32_t* before = reinterpret_cast<const uint32_t*>(base + O_BEFORE);
    const uint32_t* total = reinterpret_cast<const uint32_t*>(base + O_TOTAL);
    uint32_t* col = reinterpret_cast<uint32_t*>(base + O_COLUMN);
    uint32_t* here = reinterpret_cast<uint32_t*>(base + O_SLOTS);  // pairs of the slot computed on this device
    uint32_t* offset = here + L;                                   // the slot's region
    uint32_t* run = LOCAL_MAPS ? local_run : offset + L;           // a running position per slot
    uint32_t* order = run + L;                                     // the ring plan's experts
    uint32_t* gather_out = reinterpret_cast<uint32_t*>(base + O_GATHER_OUT);

    noc.async_read(table_acc, CoreLocalMem<uint32_t>(base + O_TABLE), L * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it
    for (uint32_t g = 0; g < G; ++g) {
        slot_of[g] = NO_SLOT;
    }
    for (uint32_t s = 0; s < L; ++s) {
        if (table[s] < G) {
            slot_of[table[s]] = s;
        }
    }

    const uint32_t me = (get_absolute_logical_x() * GRID_Y + get_absolute_logical_y()) * 2 + RISC;
    const uint32_t row0 = me * C;
    const uint32_t row1 = me < P ? (row0 + C < N ? row0 + C : N) : row0;
    const uint32_t rows = row1 - row0;

    // ---- 1. scan: each pair's slot, the counts
    for (uint32_t w = 0; w < W; ++w) {
        counts[w] = 0;
    }
    for (uint32_t r = row0; r < row1; r += IB) {
        const uint32_t n = row1 - r < IB ? row1 - r : IB;
        if constexpr (IDS_FACES) {
            // columns 0-15 of rows 0-15 (face 0) and 16-31 (face 2) of each tile: the rows at 32 bytes
            static_assert(ROW_STRIDE == 64);
            for (uint32_t b = 0; b < n; b += 32) {
                const uint32_t page = ids_page(r + b);
                for (uint32_t f = 0; f < 2; ++f) {
                    noc.async_read(
                        ids_acc,
                        CoreLocalMem<uint32_t>(base + O_IDS + (b + 16 * f) * 32),
                        512,
                        {.page_id = page, .offset_bytes = f * 1024},
                        {});
                }
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                // row t of a tile: face (t / 16) * 2 (columns 0-15), face row t % 16 (32 bytes), read to the same
                // offset within 64 bytes
                const uint32_t row = r + i, t = row % IDS_T;
                noc.async_read(
                    ids_acc,
                    CoreLocalMem<uint32_t>(base + O_IDS + i * ROW_STRIDE + (t % 2) * 32),
                    32,
                    {.page_id = ids_page(row), .offset_bytes = ((t % 32) / 16) * 1024 + (t % 16) * 32},
                    {});
            }
        }
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");
        for (uint32_t i = 0; i < n; ++i) {
            const uint16_t* ids = reinterpret_cast<const uint16_t*>(
                IDS_FACES ? base + O_IDS + i * 32 : base + O_IDS + i * ROW_STRIDE + ((r + i) % IDS_T % 2) * 32);
            uint32_t gs[K];
            for (uint32_t j = 0; j < K; ++j) {
                gs[j] = ids[j];
            }
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t g = gs[j];
                uint32_t s = NO_SLOT;
                if (g < G) {
                    if constexpr (R > 1) {
                        counts[L + owner(g)]++;
                    }
                    s = slot_of[g];
                    if (s != NO_SLOT) {
                        counts[s]++;
                        plocal[npl++] = ((r - row0 + i) << 16) | (j << 12) | s;
                    }
                }
            }
        }
    }
    if constexpr (LOCAL_MAPS) {  // the counts where the other workers read them
        for (uint32_t w = 0; w < W; ++w) {
            counts_l1[w] = counts[w];
        }
    }
    // the lists: slot after slot, each slot's rows in order
    for (uint32_t s = 0, p = 0; s < L; ++s) {
        starts[s] = p;
        run[s] = p;
        p += counts[s];
    }
    for (uint32_t p = 0; p < npl; ++p) {
        const uint32_t e = plocal[p];
        lists[run[e & 0xFFF]++] = e >> 16;
    }

    // ---- barrier over all workers (round 1, 2, ...): what each wrote before it is in place after it
    const uint32_t arrive_l1 = get_semaphore(SEM_ARRIVE);
    const uint32_t go_l1 = get_semaphore(SEM_GO);
    const auto barrier = [&](uint32_t round) {
        noc.async_write_barrier();
        asm volatile("fence" ::: "memory");
        const uint32_t xy0 = get_common_arg_val<uint32_t>(CORE_ARGS);
        noc_semaphore_inc(get_noc_addr(xy0 & 0xFFFF, xy0 >> 16, arrive_l1), 1);
        if (me == 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_l1), NV * round);
            for (uint32_t c = 0; c < NUM_CORES; ++c) {
                const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + c);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, go_l1), 1);
            }
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_l1), round);
        asm volatile("fence" ::: "memory");
    };
    barrier(1);

    // ---- 2. column sums: words [4 g, 4 g + 4) of the chunks' count rows
    for (uint32_t g = me; g < W / 4; g += NV) {
        for (uint32_t c = 0; c < P; ++c) {
            noc_async_read(worker_noc(c, O_COUNTS + g * 16), base + O_COLUMN + c * 16, 16);
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        uint32_t sum[4] = {0, 0, 0, 0};
        for (uint32_t c = 0; c < P; ++c) {  // each chunk's words -> the sums of the chunks before it
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t v = col[c * 4 + i];
                col[c * 4 + i] = sum[i];
                sum[i] += v;
            }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            col[P * 4 + i] = sum[i];
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t c = 0; c < P; ++c) {
            noc_async_write(base + O_COLUMN + c * 16, worker_noc(c, O_BEFORE + g * 16), 16);
        }
        for (uint32_t v = 0; v < NV; ++v) {
            noc_async_write(base + O_COLUMN + P * 16, worker_noc(v, O_TOTAL + g * 16), 16);
        }
        noc_async_write_barrier();
    }
    barrier(2);

    // ---- 3. plan
    for (uint32_t s = 0; s < L; ++s) {
        here[s] = total[s];
    }
    if constexpr (R > 1) {
        uint32_t load[R], moves[R];
        for (uint32_t q = 0; q < R; ++q) {
            load[q] = total[L + q];
        }
        moe_ring::flow<R>(load, moves);
        const uint32_t own = owner(table[0]);
        const uint32_t prev = (own + R - 1) % R;
        // per group: its experts by decreasing pairs (ties: lower global id), the first that still fit move on
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t group = half == 0 ? own : prev;
            uint32_t m = 0;
            for (uint32_t s = 0; s < L; ++s) {
                if (owner(table[s]) != group || total[s] == 0) {
                    continue;
                }
                uint32_t p = m++;
                while (p > 0 && (total[order[p - 1]] < total[s] ||
                                 (total[order[p - 1]] == total[s] && table[order[p - 1]] > table[s]))) {
                    order[p] = order[p - 1];
                    --p;
                }
                order[p] = s;
            }
            uint32_t used = 0;
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t s = order[i];
                const bool moved = used + total[s] <= moves[group];
                used += moved ? total[s] : 0;
                // the own group's moved experts run on the next device, the previous group's on this one
                here[s] = moved == (half == 1) ? total[s] : 0;
            }
        }
        for (uint32_t s = 0; s < L; ++s) {
            const uint32_t o = owner(table[s]);
            if (o != own && o != prev) {
                here[s] = 0;
            }
        }
    }
    for (uint32_t s = 0, p = 0; s < L; ++s) {
        offset[s] = p;
        p += round16(here[s]);
    }

    if (me == 0) {
        uint32_t* expert_counts = reinterpret_cast<uint32_t*>(base + O_EXPERTS);
        uint32_t* expert_offsets = reinterpret_cast<uint32_t*>(base + O_EXPERTS + COUNTS_STRIDE);
        for (uint32_t g = 0; g < G; ++g) {
            expert_counts[g] = 0;
            expert_offsets[g] = 0;
        }
        for (uint32_t s = 0; s < L; ++s) {
            if (table[s] < G) {
                expert_counts[table[s]] = here[s];
                expert_offsets[table[s]] = offset[s];
            }
        }
        asm volatile("fence" ::: "memory");
        noc.async_write(CoreLocalMem<uint32_t>(base + O_EXPERTS), counts_acc, G * 4, {}, {.page_id = 0});
        noc.async_write(
            CoreLocalMem<uint32_t>(base + O_EXPERTS + COUNTS_STRIDE), offsets_acc, G * 4, {}, {.page_id = 0});
    }

    // ---- x_row_index: slot s's rows, chunk by chunk
    for (uint32_t s = me; s < L; s += NV) {
        if (here[s] == 0) {
            continue;
        }
        // per chunk: the 16 bytes holding its count of slot s, and the 16 holding the slot's first list entry
        for (uint32_t c = 0; c < P; ++c) {
            noc_async_read(worker_noc(c, O_COUNTS + (s / 4) * 16), base + O_COLUMN + c * 32, 16);
            noc_async_read(worker_noc(c, O_STARTS + (s / 4) * 16), base + O_COLUMN + c * 32 + 16, 16);
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        const auto count_of = [&](uint32_t c) { return col[c * 8 + s % 4]; };
        const auto first_of = [&](uint32_t c) { return col[c * 8 + 4 + s % 4]; };

        uint32_t written = 0, buffered = 0;
        const auto flush = [&](uint32_t entries) {
            asm volatile("fence" ::: "memory");
            noc.async_write(
                CoreLocalMem<uint32_t>(base + O_GATHER_OUT),
                xri_acc,
                entries * 4,
                {},
                {.page_id = 0, .offset_bytes = (offset[s] + written) * 4});
            noc.async_write_barrier();
            written += entries;
            buffered = 0;
        };
        // the chunks' lists of slot s, a buffer-full at a time
        for (uint32_t c0 = 0; c0 < P;) {
            uint32_t c1 = c0, used = 0;
            for (; c1 < P; ++c1) {
                const uint32_t n = count_of(c1);
                const uint32_t start = first_of(c1) * 2, aligned = start & ~15u;
                const uint32_t bytes = n == 0 ? 0 : round16(start + n * 2) - aligned;
                if (used + bytes > GATHER_IN_BYTES && c1 > c0) {
                    break;
                }
                if (bytes > 0) {
                    noc_async_read(worker_noc(c1, O_LISTS + aligned), base + O_GATHER_IN + used, bytes);
                }
                used += bytes;
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
            used = 0;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint32_t n = count_of(c);
                if (n == 0) {
                    continue;
                }
                const uint32_t start = first_of(c) * 2, aligned = start & ~15u;
                const uint16_t* src = reinterpret_cast<const uint16_t*>(base + O_GATHER_IN + used + (start - aligned));
                for (uint32_t i = 0; i < n; ++i) {
                    gather_out[buffered++] = c * C + src[i];
                    if (buffered == GATHER_ENTRIES) {
                        flush(GATHER_ENTRIES);
                    }
                }
                used += round16(start + n * 2) - aligned;
            }
            c0 = c1;
        }
        if (buffered > 0) {
            flush(round16(buffered));
        }
    }

    // ---- combine_row_index: this chunk's pairs, in the same order as the lists
    // per slot its next row in the region, or SKIP when the slot's pairs are computed on another device
    for (uint32_t s = 0; s < L; ++s) {
        run[s] = here[s] > 0 ? offset[s] + before[s] : SKIP;
    }
    // The staging rows hold SKIP everywhere but the current batch's local pairs, which are reset after the batch
    // has been sent.
    const uint32_t staging = base + O_OUT_ROWS;
    for (uint32_t o = 0; o < 32; ++o) {
        uint32_t* out = reinterpret_cast<uint32_t*>(staging + o * ROW_STRIDE);
        for (uint32_t j = 0; j < 16; ++j) {
            out[j] = SKIP;
        }
    }
    const auto at = [&](uint32_t e) {
        return reinterpret_cast<uint32_t*>(staging + ((e >> 16) % 32) * ROW_STRIDE) + ((e >> 12) & 15);
    };
    uint32_t p0 = 0, p1 = 0;  // the previous batch's local pairs
    uint32_t* const list = reinterpret_cast<uint32_t*>(staging + 32 * ROW_STRIDE);  // PAIR_LISTS
    for (uint32_t b0 = 0; b0 < rows; b0 += 32) {
        const uint32_t b1 = rows - b0 < 32 ? rows : b0 + 32;
        noc_async_writes_flushed();  // the previous batch's rows have left the staging rows
        for (uint32_t p = p0; p < p1; ++p) {
            *at(plocal[p]) = SKIP;
        }
        p0 = p1;
        uint32_t listed = 0;
        for (; p1 < npl && (plocal[p1] >> 16) < b1; ++p1) {
            const uint32_t e = plocal[p1];
            const uint32_t v = run[e & 0xFFF];
            run[e & 0xFFF] = v == SKIP ? SKIP : v + 1;
            *at(e) = v;
            if constexpr (PAIR_LISTS) {
                if (v != SKIP) {
                    list[++listed] = (v << 8) | (((e >> 16) % 32) << 3) | ((e >> 12) & 15);
                }
            }
        }
        if constexpr (PAIR_LISTS) {
            list[0] = listed;
        }
        asm volatile("fence" ::: "memory");
        if constexpr (IDS_FACES) {
            // whole tile-aligned batches: rows 0-15 to face 0, 16-31 to face 2 (columns K-15: SKIP)
            const uint32_t row = row0 + b0;
            const uint32_t page = (row / IDS_T) * IDS_T_TILES + (row % IDS_T) / 32;
            for (uint32_t f = 0; f < 2; ++f) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(staging + f * 1024),
                    cri_acc,
                    1024,
                    {},
                    {.page_id = page, .offset_bytes = f * 2048});
            }
            if constexpr (PAIR_LISTS) {  // face 1
                noc.async_write(
                    CoreLocalMem<uint32_t>(staging + 32 * ROW_STRIDE),
                    cri_acc,
                    ((listed + 1) * 4 + 63) & ~63u,
                    {},
                    {.page_id = page, .offset_bytes = 1024});
            }
        } else {
            for (uint32_t o = b0; o < b1; ++o) {
                const uint32_t row = row0 + o, t = row % IDS_T;
                noc.async_write(
                    CoreLocalMem<uint32_t>(staging + (o % 32) * ROW_STRIDE),
                    cri_acc,
                    K * 4,
                    {},
                    {.page_id = (row / IDS_T) * IDS_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64});
            }
        }
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}
