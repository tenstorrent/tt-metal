// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, reader (compute_moe_routed_combine.cpp). Per token tile (32 rows of combine_row_index /
// weights): the tile's routed pairs (row index inside the expert outputs) in token-then-choice order, packed densely
// 32 per K tile; hands on the number of pair tiles kq, the weight matrices (per pair tile an fp32 tile: row i =
// token, column c = the pair's place) and, per output column block and per expert output s (hidden slices:
// each pair's partial rows get its weight), the kq K tiles' 32 rows each (row-major, zeros after the last pair).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t cb_units = get_named_compile_time_arg_val("cb_units");  // to the writer: each tile's unit
constexpr uint32_t sem_units = get_named_compile_time_arg_val("sem_units");  // the master's tile counter
constexpr uint32_t END_UNIT = 0xFFFFFFFF;
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t S = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t Y_ROWS = get_named_compile_time_arg_val("expert_rows");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t ROUTE_PAGE = get_named_compile_time_arg_val("route_page_bytes");
constexpr uint32_t ROW_STRIDE = get_named_compile_time_arg_val("row_stride");
// weights_tiled: the weights are moe_router_packed's UINT16 TILE routing ([..., T, 3 K]: the weights' upper fp32
// halves in columns [K, 2 K), lower halves in [2 K, 3 K))
constexpr bool W_TILED = get_named_compile_time_arg_val("weights_tiled") != 0;
constexpr uint32_t W_PAGE = get_named_compile_time_arg_val("weights_page_bytes");
constexpr uint32_t W_T = get_named_compile_time_arg_val("weights_rows");
constexpr uint32_t W_T_TILES = (W_T + 31) / 32;
constexpr uint32_t W_COLUMN_TILES = (3 * K + 31) / 32;
constexpr uint32_t W_STRIDE = 2 * ROW_STRIDE;  // per token: up to 32 fp32 weights (row-major weights)
// index_tiled: combine_row_index is a UINT32 TILE [..., T, K] (moe_routing_index's output for tiled ids); with whole
// tiles per T a token tile's rows are faces 0 and 2, read as 32 rows of 64 bytes
constexpr bool I_TILED = get_named_compile_time_arg_val("index_tiled") != 0;
constexpr uint32_t I_T = get_named_compile_time_arg_val("index_rows");
constexpr uint32_t I_T_TILES = (I_T + 31) / 32;
constexpr bool I_FACES = I_TILED && I_T % 32 == 0;
// scratch layout (bytes)
constexpr uint32_t O_INDEX = get_named_compile_time_arg_val("o_index");    // 32 combine_row_index rows
constexpr uint32_t O_WEIGHT = get_named_compile_time_arg_val("o_weight");  // 32 weight rows, or 2 routing tile rows
// two routing slots each (token tile n in slot n % 2: the next tile's routing is read under this tile's rows)
constexpr uint32_t INDEX_SLOT = get_named_compile_time_arg_val("index_slot_bytes");
constexpr uint32_t WEIGHT_SLOT = get_named_compile_time_arg_val("weight_slot_bytes");
constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");    // the pairs' rows, W positions
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t O_RET = get_named_compile_time_arg_val("o_ret");  // the counter's old value
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)

}  // namespace

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), ROUTE_PAGE);
    const auto weight_acc = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(1), W_PAGE);

    Noc noc;
    CircularBuffer cbrows(cb_rows), cbw(cb_weights), cbmeta(cb_meta), cbs(cb_scratch), cbunit(cb_units);
    cbs.reserve_back(1);
    const uint32_t base = cbs.get_write_ptr();
    uint32_t* zero = reinterpret_cast<uint32_t*>(base + O_ZERO);
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        zero[i] = 0;
    }
    // the weight matrices, double-buffered: zero once; afterwards only the entries of the tile two before are
    // cleared (the halves alternate: every token tile reserves and pops a whole half)
    constexpr uint32_t W_PAGES = K;
    cbw.reserve_back(2 * W_PAGES);
    {
        volatile tt_l1_ptr uint32_t* w_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t i = 0; i < 2 * W_PAGES * 1024; ++i) {
            w_all[i] = 0;
        }
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);

    // The token tiles go to the cores on demand: each takes the next one from a counter on the master core (a NoC
    // atomic increment that returns the old value), so the tiles are taken in order (batch after batch) and a core
    // whose reads are slow (NoC / DRAM position) takes fewer. The old value lands in this core's L1 (o_ret); the
    // command buffer's return address is put back at the end.
    const uint32_t master = get_common_arg_val<uint32_t>(2 + S);
    const uint64_t counter = get_noc_addr(master & 0xFFFF, master >> 16, get_semaphore(sem_units));
    volatile tt_l1_ptr uint32_t* ret = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + O_RET);
    // the atomic's acknowledgement may count before its return value is in L1: the slot holds NO_VALUE until then
    constexpr uint32_t NO_VALUE = 0xFFFFFFFE;
    const auto take_issue = [&]() {
        *ret = NO_VALUE;
        asm volatile("fence" ::: "memory");
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index, write_at_cmd_buf, counter, NOC_UNICAST_WRITE_VC, 1, 31, false, false, base + O_RET);
    };
    const auto take_wait = [&]() -> uint32_t {
        noc_async_atomic_barrier();
        uint32_t value;
        while ((value = *ret) == NO_VALUE) {
            invalidate_l1_cache();
        }
        return value;
    };

    uint32_t* pair_row = reinterpret_cast<uint32_t*>(base + O_PAIRS);  // [32 K]
    uint32_t* pair_at_all = pair_row + 32 * K;                         // [2][32 K]: per W half, its pairs' words
    uint32_t last_pairs[2] = {0, 0};
    // token tile u's routing (index rows, weights) into routing slot `slot` (no barrier)
    const auto issue_routing = [&](uint32_t u, uint32_t slot) {
        const uint32_t t0 = u * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        const uint32_t o_index = base + O_INDEX + slot * INDEX_SLOT, o_weight = base + O_WEIGHT + slot * WEIGHT_SLOT;
        // routing tiles: the (at most two) tiles of the token rows, whole column tiles each
        if constexpr (W_TILED) {
            const auto w_page = [](uint32_t row) {
                return ((row / W_T) * W_T_TILES + (row % W_T) / 32) * W_COLUMN_TILES;
            };
            const uint32_t w_page0 = w_page(t0);
            const uint32_t w_page1 = w_page(t0 + tokens - 1);
            for (uint32_t c = 0; c < W_COLUMN_TILES; ++c) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(o_weight + c * 2048), 2048, {.page_id = w_page0 + c}, {});
                if (w_page1 != w_page0) {
                    noc.async_read(
                        weight_acc,
                        CoreLocalMem<uint32_t>(o_weight + (W_COLUMN_TILES + c) * 2048),
                        2048,
                        {.page_id = w_page1 + c},
                        {});
                }
            }
        }
        if constexpr (I_FACES) {
            static_assert(ROW_STRIDE == 64);
            const uint32_t page = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32;
            for (uint32_t h = 0; h < 2; ++h) {
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(o_index + h * 1024),
                    1024,
                    {.page_id = page, .offset_bytes = h * 2048},
                    {});
            }
        }
        for (uint32_t i = 0; i < tokens; ++i) {
            if constexpr (I_TILED && !I_FACES) {
                const uint32_t row = t0 + i, t = row % I_T;
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(o_index + i * ROW_STRIDE),
                    K * 4,
                    {.page_id = (row / I_T) * I_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                    {});
            } else if constexpr (!I_TILED) {
                noc.async_read(
                    index_acc, CoreLocalMem<uint32_t>(o_index + i * ROW_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
            if constexpr (!W_TILED) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(o_weight + i * W_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
        }
    };
    take_issue();
    uint32_t u = take_wait();
    if (u < num_units) {
        issue_routing(u, 0);
    }
    for (uint32_t n = 0; u < num_units; ++n) {
        const uint32_t t0 = u * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        const uint32_t o_index = base + O_INDEX + (n % 2) * INDEX_SLOT;
        const uint32_t o_weight = base + O_WEIGHT + (n % 2) * WEIGHT_SLOT;
        take_issue();  // the next tile (lands while this one's routing is read and parsed)
        noc.async_read_barrier();  // this tile's routing (read under the previous tile's rows)
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it

        // this W half is free again once the compute kernel popped the tile two before
        const uint32_t half_w = n % 2;
        uint32_t* pair_at = pair_at_all + half_w * 32 * K;
        cbw.reserve_back(W_PAGES);
        volatile tt_l1_ptr uint32_t* w_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t p = 0; p < last_pairs[half_w]; ++p) {
            w_tiles[pair_at[p]] = 0;
        }
        // the tile's routed pairs, token after token (the index and weights of a token read once; the routing tile of
        // each token and its row in it followed incrementally: the token rows span at most two routing tiles)
        uint32_t npairs = 0;
        uint32_t rh = W_TILED ? t0 % W_T : 0;  // the token's row in its head's routing rows
        uint32_t w_slot = 0;                    // 0: routing tile w_page0, else the second one
        for (uint32_t i = 0; i < tokens; ++i) {
            if constexpr (W_TILED) {
                if (i > 0) {
                    if (++rh == W_T) {
                        rh = 0;
                        w_slot = W_COLUMN_TILES;
                    } else if ((rh & 31) == 0) {
                        w_slot = W_COLUMN_TILES;
                    }
                }
            }
            const uint32_t* index_row = reinterpret_cast<const uint32_t*>(o_index + i * ROW_STRIDE);
            uint32_t index[K];
#pragma GCC unroll 32
            for (uint32_t j = 0; j < K; ++j) {
                index[j] = index_row[j];
            }
            const uint32_t r = rh & 31;
            const uint16_t* w_row = reinterpret_cast<const uint16_t*>(o_weight + w_slot * 2048) +
                                    (r >> 4) * 512 + (r & 15) * 16;  // row r of the routing tile (faces 0 / 2)
            const uint32_t* w_flat = reinterpret_cast<const uint32_t*>(o_weight + i * W_STRIDE);
            const uint32_t token_at = (i >> 4) * 512 + (i & 15) * 16;
#pragma GCC unroll 32
            for (uint32_t j = 0; j < K; ++j) {
                if (index[j] < Y_ROWS) {  // else not routed to an expert here
                    uint32_t weight;
                    if constexpr (W_TILED) {
                        // column c of the token's routing row: the fp32 weight's upper half at K + j, lower at 2 K + j
                        const auto at_column = [](uint32_t c) {
                            return (c / 32) * 1024 + ((c % 32) >> 4) * 256 + (c & 15);
                        };
                        weight = (static_cast<uint32_t>(w_row[at_column(K + j)]) << 16) | w_row[at_column(2 * K + j)];
                    } else {
                        weight = w_flat[j];
                    }
                    const uint32_t c = npairs % 32;
                    const uint32_t at = (npairs / 32) * 1024 + token_at + (c >> 4) * 256 + (c & 15);
                    w_tiles[at] = weight;
                    pair_row[npairs] = index[j];
                    pair_at[npairs] = at;
                    ++npairs;
                }
            }
        }
        last_pairs[half_w] = npairs;
        const uint32_t kq = npairs == 0 ? 1 : (npairs + 31) / 32;

        cbmeta.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = kq;
        asm volatile("fence" ::: "memory");
        cbmeta.push_back(1);
        cbw.push_back(W_PAGES);
        cbunit.reserve_back(1);  // the writer's output pages
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbunit.get_write_ptr()) = u;
        asm volatile("fence" ::: "memory");
        cbunit.push_back(1);
        // the next token tile's routing, under this tile's row reads (the row barriers below cover it)
        const uint32_t next = take_wait();
        if (next < num_units) {
            issue_routing(next, (n + 1) % 2);
        }

        for (uint32_t b = 0; b < DT / DB; ++b) {
            for (uint32_t s = 0; s < S; ++s) {
                const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2 + s), DT * 32 * 2);
                for (uint32_t tq = 0; tq < kq; ++tq) {
                    cbrows.reserve_back(DB);
                    const uint32_t dst = cbrows.get_write_ptr();
                    for (uint32_t i = 0; i < 32; ++i) {
                        const uint32_t p = tq * 32 + i;
                        if (p < npairs) {
                            noc.async_read(
                                y_acc,
                                CoreLocalMem<uint32_t>(dst + i * BLOCK_BYTES),
                                BLOCK_BYTES,
                                {.page_id = pair_row[p], .offset_bytes = b * BLOCK_BYTES},
                                {});
                        } else {
                            noc_async_read(zero_noc, dst + i * BLOCK_BYTES, BLOCK_BYTES);
                        }
                    }
                    noc.async_read_barrier();
                    cbrows.push_back(DB);
                }
            }
        }
        u = next;
    }
    // the end: kq 0 for the compute kernel, no unit for the writer
    cbmeta.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = 0;
    asm volatile("fence" ::: "memory");
    cbmeta.push_back(1);
    cbunit.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbunit.get_write_ptr()) = END_UNIT;
    asm volatile("fence" ::: "memory");
    cbunit.push_back(1);
    // the command buffer's atomic return address as the firmware set it
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
}
