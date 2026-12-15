// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routing_index: top-k expert ids [N, top_k] -> the routed experts' counts, region offsets, x_row_index and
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
// Tiled ids are moe_router_packed's UINT16 routing (ids in columns [0, k) of each row's first tile column).
// With tiled ids, combine_row_index is a UINT32 TILE tensor of the ids' shape ([..., T, k]): a batch of 32 rows is
// written as two 1 KB faces (columns 0-15), or row by row when T is not a multiple of 32.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_ring_balance.hpp"
#include "api/debug/kernel_profiler.hpp"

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
constexpr uint32_t O_PSLOT = get_named_compile_time_arg_val("o_pslot");    // per pair of the chunk: its slot (uint16)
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
constexpr uint32_t IDS_PAGE = get_named_compile_time_arg_val("ids_page_bytes");  // aligned row pages, or tiles
// ids_tiled: the ids are moe_router_packed's UINT16 TILE routing ([..., T, 3 K], ids in columns [0, K) <= 16)
constexpr bool IDS_TILED = get_named_compile_time_arg_val("ids_tiled") != 0;
constexpr uint32_t IDS_T = get_named_compile_time_arg_val("ids_rows");  // T
constexpr uint32_t IDS_T_TILES = (IDS_T + 31) / 32;
constexpr uint32_t IDS_COLUMN_TILES = (3 * K + 31) / 32;
// whole tiles hold whole batches (the host makes the chunks tile-aligned): a batch's ids are two 512-byte faces
constexpr bool IDS_FACES = IDS_TILED && IDS_T % 32 == 0;
// the tile holding token row `row`'s ids (its first tile column)
FORCE_INLINE uint32_t ids_page(uint32_t row) {
    return ((row / IDS_T) * IDS_T_TILES + (row % IDS_T) / 32) * IDS_COLUMN_TILES;
}
constexpr uint32_t CRI_PAGE = get_named_compile_time_arg_val("cri_page_bytes");
// combine_pairs (with IDS_FACES): per batch of 32 rows a page of its routed pairs in combine_row_index's order (word 0
// the count, from word 4 (row | token << 24, fp32 weight)); the weights from the batch's routing tile (columns K + j,
// 2 K + j: the upper and lower halves), read one batch ahead
constexpr bool PAIRS = get_named_compile_time_arg_val("pairs") != 0;
constexpr uint32_t O_PAIR_TILES = get_named_compile_time_arg_val("o_pair_tiles");
constexpr uint32_t O_PAIR_PAGE = get_named_compile_time_arg_val("o_pair_page");
constexpr uint32_t PAIRS_PAGE = get_named_compile_time_arg_val("pairs_page_bytes");
static_assert(!PAIRS || (IDS_FACES && IDS_COLUMN_TILES == 1), "combine_pairs: whole routing tiles, 3 k <= 32");

constexpr uint32_t NO_SLOT = 0xFFFF;
constexpr uint32_t SKIP = 0xFFFFFFFFu;

FORCE_INLINE uint32_t owner(uint32_t g) { return (g / D) % R; }
FORCE_INLINE uint32_t round16(uint32_t n) { return (n + 15) & ~15u; }

// fast (MOE_INDEX_OPTS bit 0): the per-pair passes' tables in this RISC's local data RAM (2-cycle loads; L1 loads take
// 8+ cycles with the L0 data cache off, tt-metal's default) -- the slot of each expert as a byte (L < 255), the
// chunk's counts and the slots' running positions -- and the L0 data cache on while the passes read the ids and
// pair slots (L1 that nothing else writes meanwhile; a fence flushes the cache when it goes on and off).
constexpr bool FAST = get_named_compile_time_arg_val("fast") != 0;
constexpr uint8_t NO_SLOT8 = 0xFF;
uint8_t local_slot[FAST ? G : 1];
uint32_t local_counts[FAST ? W : 1];
uint32_t local_run[FAST ? L : 1];

FORCE_INLINE void cache_on() {
    if constexpr (FAST) {
        asm volatile("fence\n\tcsrrc zero, 0x7c0, %0\n\tfence" ::"r"(8u) : "memory");
    }
}
FORCE_INLINE void cache_off() {
    if constexpr (FAST) {
        asm volatile("fence\n\tcsrrs zero, 0x7c0, %0\n\tfence" ::"r"(8u) : "memory");
    }
}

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
    constexpr auto pairs_args = TensorAccessorArgs<cri_args.next_compile_time_args_offset()>();
    constexpr uint32_t CORE_ARGS = 7;  // then each core's NoC x | y << 16

    Noc noc;
    CircularBuffer scratch(cb_scratch);
    const uint32_t base0 = scratch.get_write_ptr();  // worker 2 c + r: base0 + r * SCRATCH_BYTES on core c
    const uint32_t base = base0 + RISC * SCRATCH_BYTES;
    // address `at` (an offset in a worker's scratch) of worker v
    const auto worker_noc = [&](uint32_t v, uint32_t at) {
        const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + v / 2);
        return get_noc_addr(xy & 0xFFFF, xy >> 16, base0 + (v % 2) * SCRATCH_BYTES + at);
    };
    uint32_t* counts = reinterpret_cast<uint32_t*>(base + O_COUNTS);
    uint32_t* starts = reinterpret_cast<uint32_t*>(base + O_STARTS);
    uint16_t* lists = reinterpret_cast<uint16_t*>(base + O_LISTS);
    uint16_t* pslot = reinterpret_cast<uint16_t*>(base + O_PSLOT);
    uint16_t* slot_of = reinterpret_cast<uint16_t*>(base + O_MAP);
    const uint32_t* table = reinterpret_cast<const uint32_t*>(base + O_TABLE);
    const uint32_t* before = reinterpret_cast<const uint32_t*>(base + O_BEFORE);
    const uint32_t* total = reinterpret_cast<const uint32_t*>(base + O_TOTAL);
    uint32_t* col = reinterpret_cast<uint32_t*>(base + O_COLUMN);
    uint32_t* here = reinterpret_cast<uint32_t*>(base + O_SLOTS);  // pairs of the slot computed on this device
    uint32_t* offset = here + L;                                   // the slot's region
    uint32_t* run = offset + L;                                    // a running position per slot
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
    if constexpr (FAST) {
        for (uint32_t g = 0; g < G; ++g) {
            local_slot[g] = NO_SLOT8;
        }
        for (uint32_t s = 0; s < L; ++s) {
            if (table[s] < G) {
                local_slot[table[s]] = static_cast<uint8_t>(s);
            }
        }
    }

    const uint32_t me = (get_absolute_logical_x() * GRID_Y + get_absolute_logical_y()) * 2 + RISC;
    const uint32_t row0 = me * C;
    const uint32_t row1 = me < P ? (row0 + C < N ? row0 + C : N) : row0;
    const uint32_t rows = row1 - row0;

    // ---- 1. scan: each pair's slot, the counts
    for (uint32_t w = 0; w < W; ++w) {
        counts[w] = 0;
        if constexpr (FAST) {
            local_counts[w] = 0;
        }
    }
    {
    DeviceZoneScopedN("IDX-SCAN");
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
                const uint32_t row = r + i;
                if constexpr (IDS_TILED) {
                    // row t of a tile: face (t / 16) * 2 (columns 0-15), face row t % 16 (32 bytes), read to the same
                    // offset within 64 bytes
                    const uint32_t t = row % IDS_T;
                    noc.async_read(
                        ids_acc,
                        CoreLocalMem<uint32_t>(base + O_IDS + i * ROW_STRIDE + (t % 2) * 32),
                        32,
                        {.page_id = ids_page(row), .offset_bytes = ((t % 32) / 16) * 1024 + (t % 16) * 32},
                        {});
                } else {
                    noc.async_read(
                        ids_acc, CoreLocalMem<uint32_t>(base + O_IDS + i * ROW_STRIDE), K * 4, {.page_id = row}, {});
                }
            }
        }
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");
        uint16_t* ps = pslot + (r - row0) * K;
        if constexpr (FAST) {
            cache_on();
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t* ids = reinterpret_cast<const uint32_t*>(base + O_IDS + i * ROW_STRIDE);
                const uint16_t* ids16 = reinterpret_cast<const uint16_t*>(
                    IDS_FACES ? base + O_IDS + i * 32 : base + O_IDS + i * ROW_STRIDE + ((r + i) % IDS_T % 2) * 32);
#pragma GCC unroll 8
                for (uint32_t j = 0; j < K; ++j) {
                    const uint32_t g = IDS_TILED ? ids16[j] : ids[j];
                    uint32_t s = NO_SLOT;
                    if (g < G) {
                        if constexpr (R > 1) {
                            local_counts[L + owner(g)]++;
                        }
                        const uint32_t s8 = local_slot[g];
                        if (s8 != NO_SLOT8) {
                            s = s8;
                            local_counts[s]++;
                        }
                    }
                    ps[i * K + j] = s;
                }
            }
            cache_off();
        } else {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t* ids = reinterpret_cast<const uint32_t*>(base + O_IDS + i * ROW_STRIDE);
            const uint16_t* ids16 = reinterpret_cast<const uint16_t*>(
                IDS_FACES ? base + O_IDS + i * 32 : base + O_IDS + i * ROW_STRIDE + ((r + i) % IDS_T % 2) * 32);
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t g = IDS_TILED ? ids16[j] : ids[j];
                uint32_t s = NO_SLOT;
                if (g < G) {
                    if constexpr (R > 1) {
                        counts[L + owner(g)]++;
                    }
                    s = slot_of[g];
                    if (s != NO_SLOT) {
                        counts[s]++;
                    }
                }
                ps[i * K + j] = s;
            }
        }
        }
    }
    }
    if constexpr (FAST) {  // the counts to L1 for the other workers
        for (uint32_t w = 0; w < W; ++w) {
            counts[w] = local_counts[w];
        }
    }
    // the lists: slot after slot, each slot's rows in order
    for (uint32_t s = 0, p = 0; s < L; ++s) {
        starts[s] = p;
        run[s] = p;
        if constexpr (FAST) {
            local_run[s] = p;
        }
        p += counts[s];
    }
    if constexpr (FAST) {
        cache_on();
        for (uint32_t o = 0; o < rows; ++o) {
#pragma GCC unroll 8
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t s = pslot[o * K + j];
                if (s != NO_SLOT) {
                    lists[local_run[s]++] = o;
                }
            }
        }
        cache_off();
    } else {
    for (uint32_t o = 0; o < rows; ++o) {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t s = pslot[o * K + j];
            if (s != NO_SLOT) {
                lists[run[s]++] = o;
            }
        }
    }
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
    {
        DeviceZoneScopedN("IDX-BARRIER1");
        barrier(1);
    }

    // ---- 2. column sums: words [4 g, 4 g + 4) of the chunks' count rows
    {
    DeviceZoneScopedN("IDX-SUMS");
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
    }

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
    {
    DeviceZoneScopedN("IDX-XRI");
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

    }
    // ---- combine_row_index: this chunk's pairs, in the same order as the lists
    DeviceZoneScopedN("IDX-CRI");
    for (uint32_t s = 0; s < L; ++s) {
        run[s] = offset[s] + before[s];
        if constexpr (FAST) {  // (SKIP: the slot's experts run on the other device)
            local_run[s] = here[s] > 0 ? offset[s] + before[s] : SKIP;
        }
    }
    const uint32_t staging = base + O_OUT_ROWS;
    [[maybe_unused]] const auto pairs_acc =
        TensorAccessor(pairs_args, get_common_arg_val<uint32_t>(6), PAIRS ? PAIRS_PAGE : CRI_PAGE);
    [[maybe_unused]] uint32_t* pair_page = reinterpret_cast<uint32_t*>(base + O_PAIR_PAGE);
    [[maybe_unused]] uint32_t pairs_n = 0;
    // a routing tile row's weight halves of choice j (uint16 offsets)
    [[maybe_unused]] uint32_t col_hi[K], col_lo[K];
    if constexpr (PAIRS) {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t ch = K + j, cl = 2 * K + j;
            col_hi[j] = (ch >> 4) * 256 + (ch & 15);
            col_lo[j] = (cl >> 4) * 256 + (cl & 15);
        }
        if (rows > 0) {
            noc.async_read(
                ids_acc, CoreLocalMem<uint32_t>(base + O_PAIR_TILES), 2048, {.page_id = ids_page(row0)}, {});
        }
    }
    // (fast: the L0 data cache on; the routing tiles read meanwhile are behind a read barrier and a fence, which
    // flushes the cache, before they are loaded)
    cache_on();
    for (uint32_t o = 0; o < rows; ++o) {
        if (o % 32 == 0) {
            noc.async_write_barrier();  // the previous batch's rows (and pairs) have left the staging rows
            if constexpr (PAIRS) {
                noc.async_read_barrier();  // this batch's routing tile
                asm volatile("fence" ::: "memory");
                if (o + 32 < rows) {
                    noc.async_read(
                        ids_acc,
                        CoreLocalMem<uint32_t>(base + O_PAIR_TILES + ((o / 32 + 1) % 2) * 2048),
                        2048,
                        {.page_id = ids_page(row0 + o + 32)},
                        {});
                }
                pairs_n = 0;
            }
        }
        const uint32_t staged = staging + (o % 32) * ROW_STRIDE;
        uint32_t* out = reinterpret_cast<uint32_t*>(staged);
        if constexpr (FAST) {
#pragma GCC unroll 8
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t s = pslot[o * K + j];
                uint32_t v = SKIP;
                if (s != NO_SLOT) {
                    v = local_run[s];
                    if (v != SKIP) {
                        local_run[s] = v + 1;
                    }
                }
                out[j] = v;
                if constexpr (PAIRS) {  // (as below)
                    if (v != SKIP) {
                        const uint32_t i = o % 32;
                        const uint16_t* tile = reinterpret_cast<const uint16_t*>(
                                                   base + O_PAIR_TILES + ((o / 32) % 2) * 2048) +
                                               (i >> 4) * 512 + (i & 15) * 16;
                        pair_page[4 + 2 * pairs_n] = v | (i << 24);
                        pair_page[5 + 2 * pairs_n] =
                            (static_cast<uint32_t>(tile[col_hi[j]]) << 16) | tile[col_lo[j]];
                        ++pairs_n;
                    }
                }
            }
        } else {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t s = pslot[o * K + j];
            const uint32_t v = s != NO_SLOT && here[s] > 0 ? run[s]++ : SKIP;
            out[j] = v;
            if constexpr (PAIRS) {
                if (v != SKIP) {
                    const uint32_t i = o % 32;
                    const uint16_t* tile = reinterpret_cast<const uint16_t*>(
                                               base + O_PAIR_TILES + ((o / 32) % 2) * 2048) +
                                           (i >> 4) * 512 + (i & 15) * 16;
                    pair_page[4 + 2 * pairs_n] = v | (i << 24);
                    pair_page[5 + 2 * pairs_n] = (static_cast<uint32_t>(tile[col_hi[j]]) << 16) | tile[col_lo[j]];
                    ++pairs_n;
                }
            }
        }
        }
        const uint32_t row = row0 + o;
        if constexpr (IDS_FACES) {
            // whole tile-aligned batches: rows 0-15 to face 0, 16-31 to face 2 (columns K-15: SKIP)
            for (uint32_t j = K; j < 16; ++j) {
                out[j] = SKIP;
            }
            if (o % 32 == 31) {
                if constexpr (PAIRS) {
                    pair_page[0] = pairs_n;
                }
                asm volatile("fence" ::: "memory");
                const uint32_t page = (row / IDS_T) * IDS_T_TILES + (row % IDS_T) / 32;
                for (uint32_t f = 0; f < 2; ++f) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(staging + f * 1024),
                        cri_acc,
                        1024,
                        {},
                        {.page_id = page, .offset_bytes = f * 2048});
                }
                if constexpr (PAIRS) {
                    // the used part of the page, 64-byte aligned (the page is a multiple of 64 bytes)
                    const uint32_t bytes = ((4 + 2 * pairs_n) * 4 + 63) & ~63u;
                    noc.async_write(
                        CoreLocalMem<uint32_t>(base + O_PAIR_PAGE), pairs_acc, bytes, {}, {.page_id = row / 32});
                }
            }
        } else if constexpr (IDS_TILED) {
            asm volatile("fence" ::: "memory");
            const uint32_t t = row % IDS_T;
            noc.async_write(
                CoreLocalMem<uint32_t>(staged),
                cri_acc,
                K * 4,
                {},
                {.page_id = (row / IDS_T) * IDS_T_TILES + t / 32,
                 .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64});
        } else {
            asm volatile("fence" ::: "memory");
            noc.async_write(CoreLocalMem<uint32_t>(staged), cri_acc, K * 4, {}, {.page_id = row});
        }
    }
    cache_off();
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}
