// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routing_index from the senders' ranks (moe_router_packed_all_gather with index_ranks): the same outputs as
// moe_routing_index.cpp (counts, offsets, x_row_index, combine_row_index; bit for bit) without its scan, column sums
// and list gathers. Inputs: the gathered routing, whose column 3 k + j holds pair j's rank among its device's pairs of
// its expert (token order), and every device's pairs per expert (counts_all: device d's words in pages
// [d * counts_pages, (d + 1) * counts_pages)). Runs on both data-movement RISCs of every core (worker v = 2 core + risc):
//   1. every worker: the totals, each device's prefix per local slot, the ring plan (moe_ring_balance.hpp) and the
//      regions, the same everywhere (no exchange);
//   2. per worker a chunk of tile-aligned token rows: each pair's output row offset[s] + prefix[device][s] + rank is
//      its combine_row_index; its token row goes to that x_row_index position, held in the L1 of the worker that owns
//      the position's block (32-bit NoC inline writes);
//   3. after a barrier, each worker writes its block of x_row_index.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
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
constexpr uint32_t S = get_named_compile_time_arg_val("num_devices");  // devices whose rows were gathered
constexpr uint32_t NUM_CORES = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t NV = 2 * NUM_CORES;
constexpr uint32_t GRID_Y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t C = get_named_compile_time_arg_val("chunk_rows");  // a multiple of 32
constexpr uint32_t XRI_ENTRIES = get_named_compile_time_arg_val("x_row_index_entries");
constexpr uint32_t BLOCK_MAX = get_named_compile_time_arg_val("block_entries");  // per worker, a multiple of 16
constexpr uint32_t SCRATCH_BYTES = get_named_compile_time_arg_val("scratch_bytes");  // per worker
constexpr uint32_t CP = get_named_compile_time_arg_val("counts_pages");  // per device, 2 KB each
constexpr uint32_t O_TABLE = get_named_compile_time_arg_val("o_table");
constexpr uint32_t O_MAP = get_named_compile_time_arg_val("o_map");      // global expert -> local slot (uint16)
constexpr uint32_t O_TOTAL = get_named_compile_time_arg_val("o_total");  // per global expert, then per owner
constexpr uint32_t O_PREFIX = get_named_compile_time_arg_val("o_prefix");  // [S][L]
constexpr uint32_t O_SLOTS = get_named_compile_time_arg_val("o_slots");    // 4 x L words
constexpr uint32_t O_PAGE = get_named_compile_time_arg_val("o_page");      // a counts page, or a routing tile
constexpr uint32_t O_OUT_ROWS = get_named_compile_time_arg_val("o_out_rows");  // 32 combine_row_index rows
constexpr uint32_t O_EXPERTS = get_named_compile_time_arg_val("o_experts");
constexpr uint32_t O_BLOCK = get_named_compile_time_arg_val("o_block");
constexpr uint32_t SEM_ARRIVE = get_named_compile_time_arg_val("sem_arrive");
constexpr uint32_t SEM_GO = get_named_compile_time_arg_val("sem_go");
constexpr uint32_t COUNTS_STRIDE = get_named_compile_time_arg_val("counts_stride");
constexpr uint32_t IDS_T = get_named_compile_time_arg_val("ids_rows");  // T: rows per head (all devices)
constexpr uint32_t IDS_T_TILES = IDS_T / 32;
constexpr uint32_t IDS_COLUMN_TILES = (3 * K + 31) / 32;
constexpr uint32_t T_DEV = IDS_T / S;  // rows per head of one device
static_assert(IDS_T % 32 == 0 && IDS_T % S == 0 && T_DEV % 32 == 0 && C % 32 == 0 && 4 * K <= 32 && BLOCK_MAX % 16 == 0);
constexpr uint32_t ROW_STRIDE = 64;
constexpr uint32_t NO_SLOT = 0xFFFF;
constexpr uint32_t SKIP = 0xFFFFFFFFu;
constexpr uint32_t COUNTS_PAGE_WORDS = 512;

FORCE_INLINE uint32_t owner(uint32_t g) { return (g / D) % R; }
FORCE_INLINE uint32_t round16(uint32_t n) { return (n + 15) & ~15u; }
// (row i, column c) of a 32 x 32 UINT16 tile, in half-words
FORCE_INLINE uint32_t at16(uint32_t i, uint32_t c) { return ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15); }

}  // namespace

void kernel_main() {
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto table_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto xri_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto cri_args = TensorAccessorArgs<xri_args.next_compile_time_args_offset()>();
    constexpr auto all_args = TensorAccessorArgs<cri_args.next_compile_time_args_offset()>();
    const auto ids_acc = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto table_acc = TensorAccessor(table_args, get_common_arg_val<uint32_t>(1), L * 4);
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(2), G * 4);
    const auto offsets_acc = TensorAccessor(offsets_args, get_common_arg_val<uint32_t>(3), G * 4);
    const auto xri_acc = TensorAccessor(xri_args, get_common_arg_val<uint32_t>(4), XRI_ENTRIES * 4);
    const auto cri_acc = TensorAccessor(cri_args, get_common_arg_val<uint32_t>(5), 4096);
    const auto all_acc = TensorAccessor(all_args, get_common_arg_val<uint32_t>(6), 2048);
    constexpr uint32_t CORE_ARGS = 7;  // then each core's NoC x | y << 16

    Noc noc;
    CircularBuffer scratch(cb_scratch);
    const uint32_t base0 = scratch.get_write_ptr();
    const uint32_t base = base0 + RISC * SCRATCH_BYTES;
    const uint32_t me = (get_absolute_logical_x() * GRID_Y + get_absolute_logical_y()) * 2 + RISC;
    uint32_t* table = reinterpret_cast<uint32_t*>(base + O_TABLE);
    uint16_t* slot_of = reinterpret_cast<uint16_t*>(base + O_MAP);
    uint32_t* tot = reinterpret_cast<uint32_t*>(base + O_TOTAL);  // [G] then the owners' loads [R]
    uint32_t* prefix = reinterpret_cast<uint32_t*>(base + O_PREFIX);
    uint32_t* here = reinterpret_cast<uint32_t*>(base + O_SLOTS);
    uint32_t* offset = here + L;
    uint32_t* total = offset + L;  // per slot
    uint32_t* order = total + L;
    const uint32_t* page = reinterpret_cast<const uint32_t*>(base + O_PAGE);

    // ---- 1. totals, prefixes, plan
    {
        DeviceZoneScopedN("IDXM-PLAN");
        noc.async_read(table_acc, CoreLocalMem<uint32_t>(base + O_TABLE), L * 4, {.page_id = 0}, {});
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");
        for (uint32_t g = 0; g < G; ++g) {
            slot_of[g] = NO_SLOT;
            tot[g] = 0;
        }
        for (uint32_t s = 0; s < L; ++s) {
            if (table[s] < G) {
                slot_of[table[s]] = s;
            }
        }
        for (uint32_t d = 0; d < S; ++d) {
            for (uint32_t s = 0; s < L; ++s) {
                prefix[d * L + s] = table[s] < G ? tot[table[s]] : 0;
            }
            for (uint32_t p = 0; p < CP; ++p) {
                noc.async_read(all_acc, CoreLocalMem<uint32_t>(base + O_PAGE), 2048, {.page_id = d * CP + p}, {});
                noc.async_read_barrier();
                asm volatile("fence" ::: "memory");
                const uint32_t g0 = p * COUNTS_PAGE_WORDS;
                const uint32_t n = G - g0 < COUNTS_PAGE_WORDS ? G - g0 : COUNTS_PAGE_WORDS;
                for (uint32_t i = 0; i < n; ++i) {
                    tot[g0 + i] += page[i];
                }
            }
        }
        for (uint32_t s = 0; s < L; ++s) {
            total[s] = table[s] < G ? tot[table[s]] : 0;
            here[s] = total[s];
        }
        if constexpr (R > 1) {
            uint32_t load[R], moves[R];
            for (uint32_t q = 0; q < R; ++q) {
                load[q] = 0;
            }
            for (uint32_t g = 0; g < G; ++g) {
                load[owner(g)] += tot[g];
            }
            moe_ring::flow<R>(load, moves);
            const uint32_t own = owner(table[0]);
            const uint32_t prev = (own + R - 1) % R;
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
    }
    uint32_t used = 0;
    for (uint32_t s = 0; s < L; ++s) {
        offset[s] = used;
        used += round16(here[s]);
    }
    // x_row_index's used entries, in equal blocks over the workers (16-entry multiples: 64-byte writes)
    const uint32_t block = round16((used + NV - 1) / NV);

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

    // ---- 2. the chunk's pairs: combine_row_index, and each routed token row to its x_row_index position
    const uint32_t row0 = me * C;
    const uint32_t row1 = row0 < N ? (row0 + C < N ? row0 + C : N) : row0;
    const uint32_t staging = base + O_OUT_ROWS;
    {
        DeviceZoneScopedN("IDXM-SCAN");
        for (uint32_t r = row0; r < row1; r += 32) {
            const uint32_t page_id = ((r / IDS_T) * IDS_T_TILES + (r % IDS_T) / 32) * IDS_COLUMN_TILES;
            noc.async_read(ids_acc, CoreLocalMem<uint32_t>(base + O_PAGE), 2048, {.page_id = page_id}, {});
            noc.async_read_barrier();
            noc.async_write_barrier();  // the previous batch's combine_row_index rows have left the staging
            asm volatile("fence" ::: "memory");
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(base + O_PAGE);
            const uint32_t dev = (r % IDS_T) / T_DEV;  // a batch of 32 rows is within one device (T_DEV % 32 == 0)
            const uint32_t* pre = prefix + dev * L;
            for (uint32_t i = 0; i < 32; ++i) {
                uint32_t* out = reinterpret_cast<uint32_t*>(staging + i * ROW_STRIDE);
                const uint32_t row = r + i;
                for (uint32_t j = 0; j < K; ++j) {
                    const uint32_t g = tile[at16(i, j)];
                    const uint32_t s = g < G ? slot_of[g] : NO_SLOT;
                    uint32_t pos = SKIP;
                    if (s != NO_SLOT && here[s] > 0) {
                        pos = offset[s] + pre[s] + tile[at16(i, 3 * K + j)];
                        const uint32_t w = pos / block;
                        const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + w / 2);
                        noc_inline_dw_write(
                            get_noc_addr(xy & 0xFFFF, xy >> 16, base0 + (w % 2) * SCRATCH_BYTES + O_BLOCK) +
                                (pos - w * block) * 4,
                            row);
                    }
                    out[j] = pos;
                }
                for (uint32_t j = K; j < 16; ++j) {
                    out[j] = SKIP;
                }
            }
            asm volatile("fence" ::: "memory");
            const uint32_t cri_page = (r / IDS_T) * IDS_T_TILES + (r % IDS_T) / 32;
            for (uint32_t f = 0; f < 2; ++f) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(staging + f * 1024), cri_acc, 1024, {}, {.page_id = cri_page, .offset_bytes = f * 2048});
            }
        }
    }

    // ---- 3. barrier: every position's token row has landed in its block; then the blocks out
    {
        DeviceZoneScopedN("IDXM-FLUSH");
        noc.async_write_barrier();
        asm volatile("fence" ::: "memory");
        const uint32_t xy0 = get_common_arg_val<uint32_t>(CORE_ARGS);
        noc_semaphore_inc(get_noc_addr(xy0 & 0xFFFF, xy0 >> 16, get_semaphore(SEM_ARRIVE)), 1);
        if (me == 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARRIVE)), NV);
            for (uint32_t c = 0; c < NUM_CORES; ++c) {
                const uint32_t xy = get_common_arg_val<uint32_t>(CORE_ARGS + c);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(SEM_GO)), 1);
            }
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO)), 1);
        const uint32_t first = me * block;
        if (first < used) {
            const uint32_t n = used - first < block ? used - first : block;
            noc.async_write(
                CoreLocalMem<uint32_t>(base + O_BLOCK), xri_acc, n * 4, {}, {.page_id = 0, .offset_bytes = first * 4});
        }
        noc.async_write_barrier();
        noc_async_atomic_barrier();
    }
}
