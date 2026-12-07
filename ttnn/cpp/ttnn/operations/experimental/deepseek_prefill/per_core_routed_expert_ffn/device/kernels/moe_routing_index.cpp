// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routing_index: top-k expert ids [N, top_k] -> the routed experts' counts, region offsets, x_row_index and
// combine_row_index, on every core of the grid in two phases with a barrier between them.
//   1. scan: core c < num_chunks reads token rows [c * chunk_rows, ...) and counts the pairs per local slot (and,
//      with ring balancing, per owner device), then lists each slot's rows (uint16 offsets in the chunk, slot after
//      slot) in its L1. The counts and lists stay in L1 for the other cores.
//   2. every core reads all chunks' counts and makes the same plan: per slot its rows here (ring balancing:
//      moe_ring_balance.hpp) and its region (offsets 16-aligned, so every x_row_index write is 64-byte aligned).
//      Core 0 writes the counts and offsets; slot s's rows are gathered from the chunks' lists by core s % num_cores
//      into x_row_index; core c writes chunk c's combine_row_index rows (region offset + rank, or 0xFFFFFFFF).
// Rows of a slot stay in token order, and a pair's rank in combine_row_index counts the same order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_ring_balance.hpp"

namespace {

constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t L = get_named_compile_time_arg_val("num_local");
constexpr uint32_t G = get_named_compile_time_arg_val("num_experts");
constexpr uint32_t R = get_named_compile_time_arg_val("ring_size");  // 1: no ring balancing
constexpr uint32_t D = get_named_compile_time_arg_val("experts_per_device");
constexpr uint32_t NUM_CORES = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t C = get_named_compile_time_arg_val("chunk_rows");
constexpr uint32_t P = get_named_compile_time_arg_val("num_chunks");
constexpr uint32_t W = get_named_compile_time_arg_val("count_row_words");  // >= L + R, a multiple of 4
constexpr uint32_t B = get_named_compile_time_arg_val("batch_rows");
constexpr uint32_t ROW_STRIDE = get_named_compile_time_arg_val("row_stride");
constexpr uint32_t XRI_ENTRIES = get_named_compile_time_arg_val("x_row_index_entries");
constexpr uint32_t GATHER_ENTRIES = get_named_compile_time_arg_val("gather_entries");
// scratch layout (bytes)
constexpr uint32_t O_COUNTS = get_named_compile_time_arg_val("o_counts");  // this chunk's counts (read by others)
constexpr uint32_t O_LISTS = get_named_compile_time_arg_val("o_lists");    // this chunk's lists (read by others)
constexpr uint32_t O_MAP = get_named_compile_time_arg_val("o_map");        // global expert -> local slot (uint16)
constexpr uint32_t O_TABLE = get_named_compile_time_arg_val("o_table");
constexpr uint32_t O_ROWS = get_named_compile_time_arg_val("o_rows");          // B id rows
constexpr uint32_t O_OUT_ROWS = get_named_compile_time_arg_val("o_out_rows");  // B combine_row_index rows
constexpr uint32_t O_ALL = get_named_compile_time_arg_val("o_all");            // P count rows
constexpr uint32_t O_SLOTS = get_named_compile_time_arg_val("o_slots");        // 4 x L words
constexpr uint32_t O_GATHER_IN = get_named_compile_time_arg_val("o_gather_in");
constexpr uint32_t O_GATHER_OUT = get_named_compile_time_arg_val("o_gather_out");
constexpr uint32_t O_EXPERTS = get_named_compile_time_arg_val("o_experts");  // counts [G], offsets [G]
constexpr uint32_t SEM_ARRIVE = get_named_compile_time_arg_val("sem_arrive");
constexpr uint32_t SEM_GO = get_named_compile_time_arg_val("sem_go");
constexpr uint32_t COUNTS_STRIDE = get_named_compile_time_arg_val("counts_stride");
constexpr uint32_t IDS_PAGE = get_named_compile_time_arg_val("ids_page_bytes");  // aligned row pages, or tiles
// ids_tiled: the ids are moe_router_packed's UINT32 TILE routing ([..., T, 2 K], ids in columns [0, K))
constexpr bool IDS_TILED = get_named_compile_time_arg_val("ids_tiled") != 0;
constexpr uint32_t IDS_T = get_named_compile_time_arg_val("ids_rows");  // T
constexpr uint32_t IDS_T_TILES = (IDS_T + 31) / 32;
// whole tiles hold whole batches (the host makes the chunks tile-aligned): a batch's ids are two 1 KB faces
constexpr bool IDS_FACES = IDS_TILED && IDS_T % 32 == 0;
constexpr uint32_t CRI_PAGE = get_named_compile_time_arg_val("cri_page_bytes");

constexpr uint32_t NO_SLOT = 0xFFFF;
constexpr uint32_t SKIP = 0xFFFFFFFFu;

FORCE_INLINE uint32_t owner(uint32_t g) { return (g / D) % R; }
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
    const auto core_noc = [](uint32_t c, uint32_t addr) {
        const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + c);
        return get_noc_addr(xy & 0xFFFF, xy >> 16, addr);
    };

    Noc noc;
    CircularBuffer scratch(cb_scratch);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    uint32_t* counts = reinterpret_cast<uint32_t*>(base + O_COUNTS);
    uint16_t* lists = reinterpret_cast<uint16_t*>(base + O_LISTS);
    uint16_t* slot_of = reinterpret_cast<uint16_t*>(base + O_MAP);
    const uint32_t* table = reinterpret_cast<const uint32_t*>(base + O_TABLE);
    const uint32_t* all = reinterpret_cast<const uint32_t*>(base + O_ALL);
    uint32_t* total = reinterpret_cast<uint32_t*>(base + O_SLOTS);  // pairs of the slot, all chunks
    uint32_t* here = total + L;                                     // ... of them computed on this device
    uint32_t* offset = here + L;                                    // the slot's region
    uint32_t* run = offset + L;                                     // a running position per slot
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

    const uint32_t me = get_absolute_logical_x() * GRID_Y + get_absolute_logical_y();
    const uint32_t row0 = me * C;
    const uint32_t row1 = me < P ? (row0 + C < N ? row0 + C : N) : row0;

    // calls fn(row offset in the chunk, row's ids) for every row of this core's chunk
    const auto for_rows = [&](auto&& fn) {
        for (uint32_t r = row0; r < row1; r += B) {
            const uint32_t n = row1 - r < B ? row1 - r : B;
            if constexpr (IDS_FACES) {
                // columns 0-15 of rows 0-15 (face 0) and 16-31 (face 2): the rows at ROW_STRIDE = 64 bytes
                static_assert(B == 32 && ROW_STRIDE == 64);
                const uint32_t page = (r / IDS_T) * IDS_T_TILES + (r % IDS_T) / 32;
                for (uint32_t f = 0; f < (n + 15) / 16; ++f) {
                    noc.async_read(
                        ids_acc,
                        CoreLocalMem<uint32_t>(base + O_ROWS + f * 1024),
                        1024,
                        {.page_id = page, .offset_bytes = f * 2048},
                        {});
                }
            }
            for (uint32_t i = 0; i < n && !IDS_FACES; ++i) {
                if constexpr (IDS_TILED) {
                    // row t of a tile: face (t / 16) * 2 (columns 0-15), face row t % 16 (64 bytes)
                    const uint32_t row = r + i, t = row % IDS_T;
                    noc.async_read(
                        ids_acc,
                        CoreLocalMem<uint32_t>(base + O_ROWS + i * ROW_STRIDE),
                        64,
                        {.page_id = (row / IDS_T) * IDS_T_TILES + t / 32,
                         .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                        {});
                } else {
                    noc.async_read(
                        ids_acc, CoreLocalMem<uint32_t>(base + O_ROWS + i * ROW_STRIDE), K * 4, {.page_id = r + i}, {});
                }
            }
            noc.async_read_barrier();
            asm volatile("fence" ::: "memory");
            for (uint32_t i = 0; i < n; ++i) {
                fn(r - row0 + i, reinterpret_cast<const uint32_t*>(base + O_ROWS + i * ROW_STRIDE));
            }
        }
    };

    // ---- 1. scan
    for (uint32_t w = 0; w < W; ++w) {
        counts[w] = 0;
    }
    for_rows([&](uint32_t, const uint32_t* ids) {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t g = ids[j];
            if (g >= G) {
                continue;
            }
            if constexpr (R > 1) {
                counts[L + owner(g)]++;
            }
            if (slot_of[g] != NO_SLOT) {
                counts[slot_of[g]]++;
            }
        }
    });
    for (uint32_t s = 0, p = 0; s < L; ++s) {
        run[s] = p;
        p += counts[s];
    }
    for_rows([&](uint32_t o, const uint32_t* ids) {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t g = ids[j];
            if (g < G && slot_of[g] != NO_SLOT) {
                lists[run[slot_of[g]]++] = o;
            }
        }
    });

    // ---- barrier: every core's counts and lists are in its L1
    asm volatile("fence" ::: "memory");
    const uint32_t arrive_l1 = get_semaphore(SEM_ARRIVE);
    const uint32_t go_l1 = get_semaphore(SEM_GO);
    noc_semaphore_inc(core_noc(0, arrive_l1), 1);
    if (me == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_l1), NUM_CORES);
        for (uint32_t c = 0; c < NUM_CORES; ++c) {
            noc_semaphore_inc(core_noc(c, go_l1), 1);
        }
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_l1), 1);

    // ---- 2. plan
    for (uint32_t c = 0; c < P; ++c) {
        noc_async_read(core_noc(c, base + O_COUNTS), base + O_ALL + c * W * 4, W * 4);
    }
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    for (uint32_t s = 0; s < L; ++s) {
        uint32_t t = 0;
        for (uint32_t c = 0; c < P; ++c) {
            t += all[c * W + s];
        }
        total[s] = t;
        here[s] = t;
    }
    if constexpr (R > 1) {
        uint32_t load[R], moves[R];
        for (uint32_t q = 0; q < R; ++q) {
            uint32_t t = 0;
            for (uint32_t c = 0; c < P; ++c) {
                t += all[c * W + L + q];
            }
            load[q] = t;
        }
        moe_ring::flow<R>(load, moves);
        const uint32_t own = owner(table[0]);
        const uint32_t prev = (own + R - 1) % R;
        // per group: its experts by decreasing pairs (ties: lower global id), the first that still fit move on
        uint32_t* order = run;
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
    for (uint32_t s = me; s < L; s += NUM_CORES) {
        if (here[s] == 0) {
            continue;
        }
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
        for (uint32_t c = 0; c < P; ++c) {
            const uint32_t n = all[c * W + s];
            if (n == 0) {
                continue;
            }
            uint32_t first = 0;
            for (uint32_t q = 0; q < s; ++q) {
                first += all[c * W + q];
            }
            const uint32_t start = first * 2, aligned = start & ~15u;
            noc_async_read(core_noc(c, base + O_LISTS + aligned), base + O_GATHER_IN, round16(start + n * 2) - aligned);
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
            const uint16_t* src = reinterpret_cast<const uint16_t*>(base + O_GATHER_IN + (start - aligned));
            for (uint32_t i = 0; i < n; ++i) {
                gather_out[buffered++] = c * C + src[i];
                if (buffered == GATHER_ENTRIES) {
                    flush(GATHER_ENTRIES);
                }
            }
        }
        if (buffered > 0) {
            flush(round16(buffered));
        }
    }

    // ---- combine_row_index: this chunk's pairs, in the same order as the lists
    if (me < P) {
        for (uint32_t s = 0; s < L; ++s) {
            uint32_t before = 0;
            for (uint32_t c = 0; c < me; ++c) {
                before += all[c * W + s];
            }
            run[s] = offset[s] + before;
        }
        for_rows([&](uint32_t o, const uint32_t* ids) {
            if (o % B == 0) {
                noc.async_write_barrier();  // the previous batch's rows have left the staging rows
            }
            const uint32_t staged = base + O_OUT_ROWS + (o % B) * ROW_STRIDE;
            uint32_t* out = reinterpret_cast<uint32_t*>(staged);
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t g = ids[j];
                const uint32_t s = g < G ? slot_of[g] : NO_SLOT;
                out[j] = s != NO_SLOT && here[s] > 0 ? run[s]++ : SKIP;
            }
            asm volatile("fence" ::: "memory");
            noc.async_write(CoreLocalMem<uint32_t>(staged), cri_acc, K * 4, {}, {.page_id = row0 + o});
        });
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}
