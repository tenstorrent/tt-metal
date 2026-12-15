// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router with the top-k fused, writer. Per unit (head, row tile; reader_moe_router_scores.cpp's deal with the whole
// head as the group): from the compute kernel's scores and biased scores of all the head's experts (cb_scores /
// cb_biased, fp32 tiles in L1) each row's top_k experts by biased score (ties: the lower expert; the same rule and
// result as ttnn.topk + moe_router_topk's fix-up), their unbiased scores to cb_selected (choice j of row i: tile j,
// row i, column 0) for the compute kernel's weights, the ids kept here; then, one unit behind, the unit's packed
// routing (moe_router_topk's packed layout: ids, weights' upper and lower fp32 halves; rows past T: id 0xFFFF,
// weight 0) as whole UINT16 tiles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
constexpr uint32_t cb_biased = get_named_compile_time_arg_val("cb_biased");
constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_staging = get_named_compile_time_arg_val("cb_staging");
constexpr uint32_t ET = get_named_compile_time_arg_val("expert_tiles");
constexpr uint32_t RT = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t rows_per_head = get_named_compile_time_arg_val("rows_per_head");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
constexpr uint32_t routing_tiles = get_named_compile_time_arg_val("routing_tiles");
constexpr bool ag_signal = get_named_compile_time_arg_val("ag_signal") != 0;
constexpr uint32_t ag_signal_sem = get_named_compile_time_arg_val("ag_signal_sem");
// ranks: each pair's rank among this device's pairs of its expert (token order) in routing columns [3 k, 4 k), and
// the device's pairs per expert in a counts tensor (the receivers' index merges these instead of scanning). The
// units' tiles stay in L1 until the cross-core prefix is known.
constexpr bool ranks = get_named_compile_time_arg_val("ranks") != 0;
constexpr uint32_t max_units = get_named_compile_time_arg_val("max_units");  // per core
constexpr uint32_t G = get_named_compile_time_arg_val("num_groups");         // heads x experts (global ids)
constexpr uint32_t QW = 16;                                                    // words per column block (64 B)
constexpr uint32_t GW = (G + QW - 1) / QW * QW;
constexpr uint32_t sem_arrive = get_named_compile_time_arg_val("sem_arrive");
constexpr uint32_t sem_go = get_named_compile_time_arg_val("sem_go");
constexpr uint32_t ag_args_at = get_named_compile_time_arg_val("ag_args_at");  // common args: the AG's readers
constexpr uint32_t CORES_AT = 2;  // common args: [routing, counts, the cores' NoC x | y << 16 ...]

constexpr uint32_t TILE_WORDS = 1024;  // fp32 tile
constexpr uint32_t ROUTING_TILE_BYTES = 2048;  // UINT16 tile
constexpr uint32_t IDS_ROW_WORDS = 16;
constexpr uint32_t IDS_BYTES = 32 * IDS_ROW_WORDS * 4;

// fp32 bits -> a key whose unsigned order is the float order
FORCE_INLINE uint32_t order_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// word offset of (row, column) within a 32 x 32 tile of 32-bit words (faces of 16 x 16)
FORCE_INLINE uint32_t at32(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// Row `row`'s top_k experts (ids in descending order of biased score, ties: the lower expert first). Experts are
// scanned in increasing order and a later expert only displaces an earlier one with a strictly larger key.
// The scan's common case is one load and one compare: while the k-th key is a non-negative float, a value passes
// only if its bits, as a signed integer, exceed the k-th value's (negative floats are negative integers; the same
// order as the keys, -0 below +0 included); otherwise (a negative k-th value, rare) the keys are compared.
FORCE_INLINE void select_row(const uint32_t* biased, uint32_t row, uint32_t* id) {
    uint32_t key[top_k];
    uint32_t n = 0, threshold = 0;
    int32_t bound = 0;     // the k-th value's bits, while it is non-negative
    bool fast = false;     // the k-th value is non-negative
    const uint32_t face_row = (row >> 4) * 512 + (row & 15) * 16;
    const auto insert = [&](uint32_t bits, uint32_t e) {
        const uint32_t k = order_key(bits);
        uint32_t p = n < top_k ? n++ : top_k - 1;
        while (p > 0 && key[p - 1] < k) {
            key[p] = key[p - 1];
            id[p] = id[p - 1];
            --p;
        }
        key[p] = k;
        id[p] = e;
        threshold = key[top_k - 1];
        fast = n == top_k && threshold >= 0x80000000u;
        bound = static_cast<int32_t>(threshold & 0x7FFFFFFFu);
    };
    for (uint32_t s = 0; s < 2 * ET; ++s) {  // 16 experts at a time, in expert order
        const uint32_t* v = biased + (s >> 1) * TILE_WORDS + face_row + (s & 1) * 256;
        const uint32_t e0 = s * 16;
#pragma GCC unroll 16
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t b = v[c];
            if (fast) {
                if (static_cast<int32_t>(b) <= bound) {
                    continue;
                }
            } else if (n == top_k && order_key(b) <= threshold) {
                continue;
            }
            insert(b, e0 + c);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr auto routing_args = TensorAccessorArgs<0>();
    const auto routing_acc = TensorAccessor(routing_args, get_common_arg_val<uint32_t>(0), ROUTING_TILE_BYTES);

    Noc noc;
    CircularBuffer cbo(cb_scores), cbo2(cb_biased), cbsel(cb_selected), cbw(cb_weights), cbst(cb_staging);
    // staging: the routing tiles of one unit (ranks: of every unit of this core), two units' ids, then (ranks) the
    // core's pairs per expert, their prefix over the earlier cores, and a column scratch
    constexpr uint32_t SLOTS = ranks ? max_units : 1;
    constexpr uint32_t SLOT_BYTES = routing_tiles * ROUTING_TILE_BYTES;
    const uint32_t staging_l1 = cbst.get_write_ptr();
    const uint32_t ids_l1 = staging_l1 + SLOTS * SLOT_BYTES;  // two units' ids
    const uint32_t counts_l1 = ids_l1 + 2 * IDS_BYTES;
    const uint32_t prefix_l1 = counts_l1 + GW * 4;
    const uint32_t column_l1 = prefix_l1 + GW * 4;
    for (uint32_t i = 0; i < SLOTS * SLOT_BYTES / 2; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1)[i] = 0;  // the unused columns
    }
    uint32_t* counts = reinterpret_cast<uint32_t*>(counts_l1);
    if constexpr (ranks) {
        for (uint32_t g = 0; g < GW; ++g) {
            counts[g] = 0;
        }
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    const auto valid_rows = [](uint32_t u) {
        const uint32_t t0 = (u % RT) * 32;
        return rows_per_head <= t0 ? 0u : (rows_per_head - t0 < 32 ? rows_per_head - t0 : 32u);
    };

    // column c of row i: tile c / 32, face (i / 16, (c / 16) % 2), half-word (i % 16) * 16 + c % 16
    const auto at16 = [](uint32_t i, uint32_t c) {
        return (c >> 5) * 1024 + ((i >> 4) * 2 + ((c >> 4) & 1)) * 256 + (i & 15) * 16 + (c & 15);
    };
    const auto write_tiles = [&](uint32_t u, uint32_t slot_l1) {
        for (uint32_t c = 0; c < routing_tiles; ++c) {
            noc.async_write(
                CoreLocalMem<uint32_t>(slot_l1 + c * ROUTING_TILE_BYTES),
                routing_acc,
                ROUTING_TILE_BYTES,
                {},
                {.page_id = u * routing_tiles + c});
        }
    };

    // unit u's routing tiles (slot n) from its ids (buffer b) and the compute kernel's weights; ranks: also each
    // pair's rank among this core's pairs of its expert (columns 3 k + j), the tiles kept for the prefix
    const auto write_unit = [&](uint32_t u, uint32_t b, uint32_t n) {
        const uint32_t slot_l1 = staging_l1 + (ranks ? n : 0) * SLOT_BYTES;
        volatile tt_l1_ptr uint16_t* rows16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_l1);
        const uint32_t valid = valid_rows(u);
        const volatile tt_l1_ptr uint32_t* ids =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1 + b * IDS_BYTES);
        {
            DeviceZoneScopedN("RT-WAIT-W");
            cbw.wait_front(top_k);
        }
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the pages
        const volatile tt_l1_ptr uint32_t* w = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbw.get_read_ptr());
        for (uint32_t i = 0; i < 32; ++i) {
            for (uint32_t j = 0; j < top_k; ++j) {
                const uint32_t wb = i < valid ? w[j * TILE_WORDS + at32(i, 0)] : 0;
                const uint32_t id = ids[i * IDS_ROW_WORDS + j];
                rows16[at16(i, j)] = i < valid ? id : 0xFFFFu;
                rows16[at16(i, top_k + j)] = wb >> 16;
                rows16[at16(i, 2 * top_k + j)] = wb & 0xFFFFu;
                if constexpr (ranks) {
                    if (i < valid) {
                        rows16[at16(i, 3 * top_k + j)] = counts[id]++;
                    }
                }
            }
        }
        asm volatile("fence" ::: "memory");
        if constexpr (!ranks) {
            write_tiles(u, slot_l1);
            noc.async_write_barrier();
        }
        cbw.pop_front(top_k);
    };

    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t u = start + n;
        const uint32_t head = u / RT;
        const uint32_t valid = valid_rows(u);
        {
            DeviceZoneScopedN("RT-WAIT-SCORES");
            cbo.wait_front(ET);
            cbo2.wait_front(ET);
        }
        {
            DeviceZoneScopedN("RT-WAIT-SEL");
            cbsel.reserve_back(top_k);
        }
        DeviceZoneScopedN("RT-SELECT");
        asm volatile("fence" ::: "memory");
        // plain loads after the fence (the pages are not written while this unit holds them)
        const uint32_t* scores = reinterpret_cast<const uint32_t*>(cbo.get_read_ptr());
        const uint32_t* biased = reinterpret_cast<const uint32_t*>(cbo2.get_read_ptr());
        volatile tt_l1_ptr uint32_t* selected = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsel.get_write_ptr());
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1 + (n % 2) * IDS_BYTES);
        for (uint32_t i = 0; i < 32; ++i) {
            if (i >= valid) {
                for (uint32_t j = 0; j < top_k; ++j) {
                    selected[j * TILE_WORDS + at32(i, 0)] = 0;
                }
                continue;
            }
            uint32_t id[top_k];
            select_row(biased, i, id);
            for (uint32_t j = 0; j < top_k; ++j) {
                const uint32_t e = id[j];
                ids[i * IDS_ROW_WORDS + j] = head * num_experts + e;
                selected[j * TILE_WORDS + at32(i, 0)] = scores[(e >> 5) * TILE_WORDS + at32(i, e & 31)];
            }
        }
        asm volatile("fence" ::: "memory");  // the stores reach L1 before the pages are handed on
        cbsel.push_back(top_k);
        cbo.pop_front(ET);
        cbo2.pop_front(ET);
        if (n > 0) {
            write_unit(u - 1, (n - 1) % 2, n - 1);
        }
    }
    if (count > 0) {
        write_unit(start + count - 1, (count - 1) % 2, count - 1);
    }

    if constexpr (ranks) {
        // the cores' units are consecutive in token order (core-major): a pair's rank on the device is its rank on
        // its core plus the pairs of its expert on the earlier cores. Column phase: core c owns the 16-expert blocks
        // q = c, c + num_cores, ... (64 B, DRAM-aligned): the earlier cores' pairs to each core, the device's totals
        // to the counts tensor.
        const auto core_noc = [&](uint32_t c, uint32_t l1) {
            const uint32_t xy = get_common_arg_val<uint32_t>(CORES_AT + c);
            return get_noc_addr(xy & 0xFFFF, xy >> 16, l1);
        };
        const uint32_t arrive = get_semaphore(sem_arrive), go = get_semaphore(sem_go);
        const auto barrier = [&](uint32_t round) {
            noc.async_write_barrier();
            asm volatile("fence" ::: "memory");
            noc_semaphore_inc(core_noc(0, arrive), 1);
            if (me == 0) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive), num_cores * round);
                for (uint32_t c = 0; c < num_cores; ++c) {
                    noc_semaphore_inc(core_noc(c, go), 1);
                }
            }
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), round);
            asm volatile("fence" ::: "memory");
        };
        barrier(1);
        constexpr auto counts_args = TensorAccessorArgs<routing_args.next_compile_time_args_offset()>();
        const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(1), ROUTING_TILE_BYTES);
        uint32_t* col = reinterpret_cast<uint32_t*>(column_l1);  // per core QW words, then the QW totals
        constexpr uint32_t QB = QW * 4;
        for (uint32_t q = me; q < GW / QW; q += num_cores) {
            for (uint32_t c = 0; c < num_cores; ++c) {
                noc_async_read(core_noc(c, counts_l1 + q * QB), column_l1 + c * QB, QB);
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
            uint32_t sum[QW] = {};
            for (uint32_t c = 0; c < num_cores; ++c) {
                for (uint32_t i = 0; i < QW; ++i) {
                    const uint32_t v = col[c * QW + i];
                    col[c * QW + i] = sum[i];
                    sum[i] += v;
                }
            }
            for (uint32_t i = 0; i < QW; ++i) {
                col[num_cores * QW + i] = sum[i];
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t c = 0; c < num_cores; ++c) {
                noc_async_write(column_l1 + c * QB, core_noc(c, prefix_l1 + q * QB), QB);
            }
            // the totals: words QW q ... of the counts tensor (its 2 KB pages read as plain words)
            noc.async_write(
                CoreLocalMem<uint32_t>(column_l1 + num_cores * QB),
                counts_acc,
                QB,
                {},
                {.page_id = (q * QB) / ROUTING_TILE_BYTES, .offset_bytes = (q * QB) % ROUTING_TILE_BYTES});
            noc.async_write_barrier();
        }
        barrier(2);
        // ranks on the device, then the tiles out
        const uint32_t* prefix = reinterpret_cast<const uint32_t*>(prefix_l1);
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t u = start + n;
            const uint32_t valid = valid_rows(u);
            volatile tt_l1_ptr uint16_t* rows16 =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1 + n * SLOT_BYTES);
            for (uint32_t i = 0; i < valid; ++i) {
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t id = rows16[at16(i, j)];
                    rows16[at16(i, 3 * top_k + j)] = rows16[at16(i, 3 * top_k + j)] + prefix[id];
                }
            }
            asm volatile("fence" ::: "memory");
            write_tiles(u, staging_l1 + n * SLOT_BYTES);
        }
        noc.async_write_barrier();
    }

    if constexpr (ag_signal) {
        // this core's routing is in DRAM (write_unit's barrier): one increment on each all-gather reader
        const uint32_t sem = get_semaphore(ag_signal_sem);
        const uint32_t targets = get_common_arg_val<uint32_t>(ag_args_at);
        for (uint32_t c = 0; c < targets; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(ag_args_at + 1 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
        }
        noc_async_atomic_barrier();
    }
}
