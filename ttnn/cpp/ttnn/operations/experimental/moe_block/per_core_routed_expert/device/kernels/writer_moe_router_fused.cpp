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
    const uint32_t staging_l1 = cbst.get_write_ptr();
    const uint32_t ids_l1 = staging_l1 + routing_tiles * ROUTING_TILE_BYTES;  // two units' ids
    volatile tt_l1_ptr uint16_t* rows16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1);
    for (uint32_t i = 0; i < routing_tiles * ROUTING_TILE_BYTES / 2; ++i) {
        rows16[i] = 0;  // the unused columns
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    const auto valid_rows = [](uint32_t u) {
        const uint32_t t0 = (u % RT) * 32;
        return rows_per_head <= t0 ? 0u : (rows_per_head - t0 < 32 ? rows_per_head - t0 : 32u);
    };

    // unit u's routing tiles from its ids (buffer b) and the compute kernel's weights
    const auto write_unit = [&](uint32_t u, uint32_t b) {
        const uint32_t valid = valid_rows(u);
        const volatile tt_l1_ptr uint32_t* ids =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1 + b * IDS_BYTES);
        cbw.wait_front(top_k);
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the pages
        const volatile tt_l1_ptr uint32_t* w = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbw.get_read_ptr());
        // column c of row i: tile c / 32, face (i / 16, (c / 16) % 2), half-word (i % 16) * 16 + c % 16
        const auto at16 = [](uint32_t i, uint32_t c) {
            return (c >> 5) * 1024 + ((i >> 4) * 2 + ((c >> 4) & 1)) * 256 + (i & 15) * 16 + (c & 15);
        };
        for (uint32_t i = 0; i < 32; ++i) {
            for (uint32_t j = 0; j < top_k; ++j) {
                const uint32_t wb = i < valid ? w[j * TILE_WORDS + at32(i, 0)] : 0;
                rows16[at16(i, j)] = i < valid ? ids[i * IDS_ROW_WORDS + j] : 0xFFFFu;
                rows16[at16(i, top_k + j)] = wb >> 16;
                rows16[at16(i, 2 * top_k + j)] = wb & 0xFFFFu;
            }
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t c = 0; c < routing_tiles; ++c) {
            noc.async_write(
                CoreLocalMem<uint32_t>(staging_l1 + c * ROUTING_TILE_BYTES),
                routing_acc,
                ROUTING_TILE_BYTES,
                {},
                {.page_id = u * routing_tiles + c});
        }
        noc.async_write_barrier();
        cbw.pop_front(top_k);
    };

    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t u = start + n;
        const uint32_t head = u / RT;
        const uint32_t valid = valid_rows(u);
        cbo.wait_front(ET);
        cbo2.wait_front(ET);
        cbsel.reserve_back(top_k);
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
            write_unit(u - 1, (n - 1) % 2);
        }
    }
    if (count > 0) {
        write_unit(start + count - 1, (count - 1) % 2);
    }
    if constexpr (ag_signal) {
        // this core's routing is in DRAM (write_unit's barrier): one increment on each all-gather reader
        const uint32_t sem = get_semaphore(ag_signal_sem);
        const uint32_t targets = get_common_arg_val<uint32_t>(1);
        for (uint32_t c = 0; c < targets; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(2 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
        }
        noc_async_atomic_barrier();
    }
}
