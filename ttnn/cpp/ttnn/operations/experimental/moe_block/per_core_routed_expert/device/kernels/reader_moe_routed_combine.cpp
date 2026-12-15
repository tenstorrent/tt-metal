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
#include "api/debug/kernel_profiler.hpp"
#include "combine_order.hpp"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t S = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t Y_ROWS = get_named_compile_time_arg_val("expert_rows");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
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
constexpr uint32_t O_WEIGHT = get_named_compile_time_arg_val("o_weight");  // 32 weight rows, or the routing tiles
constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");    // the pairs' rows, W positions
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)
constexpr bool STEP_ORDER = get_named_compile_time_arg_val("step_order") != 0;
constexpr uint32_t RING = get_named_compile_time_arg_val("ring_size");
constexpr uint32_t RING_INDEX = get_named_compile_time_arg_val("ring_index");
constexpr bool SKIP = get_named_compile_time_arg_val("skip_combine") != 0;  // diagnostic: no rows
constexpr uint32_t WHOLE = get_named_compile_time_arg_val("whole_batches");  // combine_order.hpp
// pipelined: the next token tile's routing is read while this one's rows are; two sets of the index / weight regions
constexpr bool PIPE = get_named_compile_time_arg_val("pipelined") != 0;
constexpr uint32_t INDEX_SET_BYTES = get_named_compile_time_arg_val("index_set_bytes");
constexpr uint32_t WEIGHT_SET_BYTES = get_named_compile_time_arg_val("weight_set_bytes");
// expert_wait (the expert outputs produced in the same program, semaphore expert_sem on this core): 1 = wait for
// expert_target increments before the first rows (every producer core once, at its end); 2 = before a tile of group k,
// for k + 1 (the producer increments once per finished group, in group order)
constexpr uint32_t EXPERT_WAIT = get_named_compile_time_arg_val("expert_wait");
constexpr uint32_t EXPERT_SEM = get_named_compile_time_arg_val("expert_sem");
constexpr uint32_t EXPERT_TARGET = get_named_compile_time_arg_val("expert_target");
// combine_pairs: per token tile its page of routed pairs (moe_routing_index: word 0 the count n, from word 4 n
// entries (row | token << 24, fp32 weight) in the order of the sum), read one tile ahead into two sets of the index
// region (INDEX_SET_BYTES each); writer_w: the writer builds the weight matrices from the page (cb_hand hands each set
// over and back), the reader only reads rows
constexpr bool PAIRS = get_named_compile_time_arg_val("pairs") != 0;
constexpr bool WRITER_W = get_named_compile_time_arg_val("writer_w") != 0;
constexpr uint32_t cb_hand = get_named_compile_time_arg_val("cb_hand");
constexpr uint32_t PAIRS_PAGE = get_named_compile_time_arg_val("pairs_page_bytes");
// rows_pipe (with pairs): a tile's rows are read (transaction id 1 + n % 2) while the previous tile's land, which are
// pushed only then; the blocks' cb_rows slots addressed here (row_slots blocks, the whole CB), and a slot's rows that
// are zero already (no routed row since its last zero read) are not read again
constexpr bool ROWS_PIPE = get_named_compile_time_arg_val("rows_pipe") != 0;
constexpr uint32_t ROW_SLOTS = get_named_compile_time_arg_val("row_slots");
constexpr uint32_t TRID_PAIRS = 3;

}  // namespace

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto pairs_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), ROUTE_PAGE);
    const auto weight_acc = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(1), W_PAGE);

    Noc noc;
    CircularBuffer cbrows(cb_rows), cbw(cb_weights), cbmeta(cb_meta), cbs(cb_scratch);
    cbs.reserve_back(1);
    const uint32_t base = cbs.get_write_ptr();
    uint32_t* zero = reinterpret_cast<uint32_t*>(base + O_ZERO);
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        zero[i] = 0;
    }
    // the weight matrices, double-buffered: zero once; afterwards only the entries of the tile two before are
    // cleared (the halves alternate: every token tile reserves and pops a whole half)
    constexpr uint32_t W_PAGES = K;
    if constexpr (!WRITER_W) {  // else the writer builds them
        cbw.reserve_back(2 * W_PAGES);
        volatile tt_l1_ptr uint32_t* w_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t i = 0; i < 2 * W_PAGES * 1024; ++i) {
            w_all[i] = 0;
        }
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);

    // the combine's cores: logical rows [grid_y0, grid_y0 + grid_y)
    const uint32_t me =
        get_absolute_logical_x() * grid_y + get_absolute_logical_y() - get_named_compile_time_arg_val("grid_y0");
    // the token tiles of each batch (num_units / num_batches; one batch unless fused with a consumer) dealt over the
    // cores, batch after batch
    constexpr uint32_t UB = num_units / num_batches;
    constexpr uint32_t BASE = UB / num_cores, REM = UB % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    uint32_t* pair_row = reinterpret_cast<uint32_t*>(base + O_PAIRS);  // [32 K]
    uint32_t* pair_at_all = pair_row + 32 * K;                         // [2][32 K]: per W half, its pairs' words
    uint32_t last_pairs[2] = {0, 0};
    // step_order: the token tiles in the groups of combine_order.hpp
    using Order = moe_combine_order::StepOrder<RING, num_batches, UB, num_cores, WHOLE>;
    const uint32_t total = SKIP ? 0 : STEP_ORDER ? Order::total(me) : num_batches * count;
    uint32_t group = 0, g_start = 0, g_count = 0, g_j = 0;
    if constexpr (STEP_ORDER) {
        Order::share(me, 0, g_start, g_count);
        g_j = g_start;
    }
    uint32_t issued = 0;  // token tiles whose routing reads were issued
    const auto next_unit = [&]() -> uint32_t {
        const uint32_t n = issued++;
        if constexpr (STEP_ORDER) {
            while (g_j == g_start + g_count) {
                ++group;
                Order::share(me, group, g_start, g_count);
                g_j = g_start;
            }
            return Order::unit(RING_INDEX, group, g_j++);
        } else {
            return (n / count) * UB + start + n % count;
        }
    };
    // Per token tile: its routing, read into one of two sets of the index / weight regions (pipelined: the next
    // tile's reads are in flight while this tile's rows are read).
    struct Tile {
        uint32_t t0;
        uint32_t tokens;
        uint32_t group;
        uint8_t w_slot[32];
    };
    Tile tiles[2];
    const auto issue_routing = [&](uint32_t set) {
        Tile& tl = tiles[set];
        tl.t0 = next_unit() * 32;
        tl.group = group;
        const uint32_t t0 = tl.t0;
        const uint32_t tokens = tl.tokens = N - t0 < 32 ? N - t0 : 32;
        const uint32_t o_index = O_INDEX + set * INDEX_SET_BYTES, o_weight = O_WEIGHT + set * WEIGHT_SET_BYTES;
        // routing tiles: every tile the token rows touch (heads of T rows each), whole column tiles each
        if constexpr (W_TILED) {
            uint32_t slots = 0, last = 0xFFFFFFFF;
            for (uint32_t i = 0; i < tokens; ++i) {
                const uint32_t row = t0 + i;
                const uint32_t page = ((row / W_T) * W_T_TILES + (row % W_T) / 32) * W_COLUMN_TILES;
                if (page != last) {
                    for (uint32_t c = 0; c < W_COLUMN_TILES; ++c) {
                        noc.async_read(
                            weight_acc,
                            CoreLocalMem<uint32_t>(base + o_weight + (slots * W_COLUMN_TILES + c) * 2048),
                            2048,
                            {.page_id = page + c},
                            {});
                    }
                    last = page;
                    ++slots;
                }
                tl.w_slot[i] = slots - 1;
            }
        }
        if constexpr (I_FACES) {
            static_assert(ROW_STRIDE == 64);
            const uint32_t page = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32;
            for (uint32_t h = 0; h < 2; ++h) {
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(base + o_index + h * 1024),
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
                    CoreLocalMem<uint32_t>(base + o_index + i * ROW_STRIDE),
                    K * 4,
                    {.page_id = (row / I_T) * I_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                    {});
            } else if constexpr (!I_TILED) {
                noc.async_read(
                    index_acc, CoreLocalMem<uint32_t>(base + o_index + i * ROW_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
            if constexpr (!W_TILED) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(base + o_weight + i * W_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
        }
    };
    // pipelined: the routing tile's 16-bit word offsets of each choice's weight halves (columns K + j, 2 K + j)
    uint32_t col_hi[K], col_lo[K];
    for (uint32_t j = 0; j < K; ++j) {
        const uint32_t ch = K + j, cl = 2 * K + j;
        col_hi[j] = (ch / 32) * 1024 + ((ch % 32) >> 4) * 256 + (ch & 15);
        col_lo[j] = (cl / 32) * 1024 + ((cl % 32) >> 4) * 256 + (cl & 15);
    }
    if constexpr (PAIRS) {
        const auto pairs_acc = TensorAccessor(pairs_args, get_common_arg_val<uint32_t>(2 + S), PAIRS_PAGE);
        CircularBuffer cbhand(cb_hand);
        uint32_t set_group[2] = {0, 0};
        const auto issue_pairs = [&](uint32_t set) {
            const uint32_t u = next_unit();
            set_group[set] = group;
            if constexpr (ROWS_PIPE) {
                noc.async_read<NocOptions::TXN_ID>(
                    pairs_acc,
                    CoreLocalMem<uint32_t>(base + O_INDEX + set * INDEX_SET_BYTES),
                    PAIRS_PAGE,
                    {.page_id = u},
                    {},
                    {.trid = TRID_PAIRS});
            } else {
                noc.async_read(
                    pairs_acc,
                    CoreLocalMem<uint32_t>(base + O_INDEX + set * INDEX_SET_BYTES),
                    PAIRS_PAGE,
                    {.page_id = u},
                    {});
            }
        };
        // rows_pipe: the blocks issued (pushed + pending: the previous tile's, not pushed yet), each slot's zero rows
        [[maybe_unused]] const uint32_t rows_base = cbrows.get_write_ptr();
        uint32_t pushed = 0, pending = 0, pending_trid = 0;
        [[maybe_unused]] uint8_t filled[ROW_SLOTS];  // rows >= filled[slot] of the slot are zero
        for (uint32_t q = 0; q < ROW_SLOTS; ++q) {
            filled[q] = 32;
        }
        const auto flush_pending = [&]() {
            if (pending > 0) {
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = pending_trid});
                cbrows.push_back(pending * DB);
                pushed += pending;
                pending = 0;
            }
        };
        if (total > 0) {
            issue_pairs(0);
            noc.async_read_barrier();
            asm volatile("fence" ::: "memory");
        }
        for (uint32_t n = 0; n < total; ++n) {
            DeviceZoneScopedN("CR-TILE");
            if constexpr (ROWS_PIPE) {
                if (n > 0) {  // this tile's pairs (read with the previous tile's rows)
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = TRID_PAIRS});
                    asm volatile("fence" ::: "memory");
                }
            }
            const uint32_t set = n % 2;
            const uint32_t* page = reinterpret_cast<const uint32_t*>(base + O_INDEX + set * INDEX_SET_BYTES);
            const uint32_t npairs = page[0];
            const uint32_t tile_group = set_group[set];
            if constexpr (WRITER_W) {
                // the writer is done with the previous tile's set (the next tile's): hand this one over
                cbhand.reserve_back(1);
                cbhand.push_back(1);
            } else {
                DeviceZoneScopedN("CR-WBUILD");
                const uint32_t half_w = n % 2;
                uint32_t* pair_at = pair_at_all + half_w * 32 * K;
                cbw.reserve_back(W_PAGES);
                volatile tt_l1_ptr uint32_t* w_tiles =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
                for (uint32_t p = 0; p < last_pairs[half_w]; ++p) {
                    w_tiles[pair_at[p]] = 0;
                }
                for (uint32_t p = 0; p < npairs; ++p) {
                    const uint32_t i = page[4 + 2 * p] >> 24, c = p % 32;
                    const uint32_t at = (p / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
                    w_tiles[at] = page[5 + 2 * p];
                    pair_at[p] = at;
                }
                last_pairs[half_w] = npairs;
            }
            if (n + 1 < total) {
                issue_pairs(set ^ 1);  // lands with this tile's row reads (their barriers)
            }
            const uint32_t kq = npairs == 0 ? 1 : (npairs + 31) / 32;
            cbmeta.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = kq;
            asm volatile("fence" ::: "memory");
            cbmeta.push_back(1);
            if constexpr (!WRITER_W) {
                cbw.push_back(W_PAGES);
            }
            if constexpr (EXPERT_WAIT == 1) {
                if (n == 0) {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EXPERT_SEM)), EXPERT_TARGET);
                }
            } else if constexpr (EXPERT_WAIT == 2) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EXPERT_SEM)), tile_group + 1);
            }
            if constexpr (EXPERT_WAIT != 0) {
                invalidate_l1_cache();
            }
            if constexpr (ROWS_PIPE) {
                DeviceZoneScopedN("CR-ROWS");
                const uint32_t nb = (DT / DB) * S * kq;
                if (pending + nb > ROW_SLOTS) {
                    flush_pending();
                }
                cbrows.reserve_back((pending + nb) * DB);
                const uint32_t trid = 1 + n % 2;
                noc_async_read_set_trid(trid, noc_index);
                uint32_t q = pushed + pending;
                for (uint32_t b = 0; b < DT / DB; ++b) {
                    for (uint32_t s = 0; s < S; ++s) {
                        const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2 + s), DT * 32 * 2);
                        for (uint32_t tq = 0; tq < kq; ++tq, ++q) {
                            const uint32_t slot = q % ROW_SLOTS;
                            const uint32_t dst = rows_base + slot * (DB * 2048);
                            const uint32_t real = npairs > tq * 32 ? (npairs - tq * 32 < 32 ? npairs - tq * 32 : 32) : 0;
                            for (uint32_t i = 0; i < real; ++i) {
                                noc.async_read<NocOptions::TXN_ID>(
                                    y_acc,
                                    CoreLocalMem<uint32_t>(dst + i * BLOCK_BYTES),
                                    BLOCK_BYTES,
                                    {.page_id = page[4 + 2 * (tq * 32 + i)] & 0xFFFFFF, .offset_bytes = b * BLOCK_BYTES},
                                    {},
                                    {.trid = trid});
                            }
                            for (uint32_t i = real; i < filled[slot]; ++i) {
                                noc_async_read(zero_noc, dst + i * BLOCK_BYTES, BLOCK_BYTES);  // trid set above
                            }
                            filled[slot] = real;
                        }
                    }
                }
                flush_pending();  // the previous tile's rows (they landed while this tile's were issued)
                pending = nb;
                pending_trid = trid;
                continue;
            }
            {
                DeviceZoneScopedN("CR-ROWS");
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
                                        {.page_id = page[4 + 2 * p] & 0xFFFFFF, .offset_bytes = b * BLOCK_BYTES},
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
            }
            asm volatile("fence" ::: "memory");  // the next tile's pairs landed with the barriers above
        }
        flush_pending();
        return;
    }
    if (PIPE && total > 0) {
        issue_routing(0);
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");
    }

    for (uint32_t n = 0; n < total; ++n) {
        DeviceZoneScopedN("CR-TILE");
        const uint32_t set = PIPE ? n % 2 : 0;
        if constexpr (PIPE) {
            if (n + 1 < total) {
                issue_routing(set ^ 1);  // lands with this tile's row reads (their barriers)
            }
        } else {
            DeviceZoneScopedN("CR-ROUTE");
            issue_routing(0);
            noc.async_read_barrier();
            asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it
        }
        const Tile& tl = tiles[set];
        const uint32_t t0 = tl.t0, tokens = tl.tokens;
        const uint32_t o_index = O_INDEX + set * INDEX_SET_BYTES, o_weight = O_WEIGHT + set * WEIGHT_SET_BYTES;

        // this W half is free again once the compute kernel popped the tile two before
        const uint32_t half_w = n % 2;
        uint32_t* pair_at = pair_at_all + half_w * 32 * K;
        {
            DeviceZoneScopedN("CR-WRES");
            cbw.reserve_back(W_PAGES);
        }
        volatile tt_l1_ptr uint32_t* w_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        uint32_t npairs = 0;
        {
        DeviceZoneScopedN("CR-WBUILD");
        for (uint32_t p = 0; p < last_pairs[half_w]; ++p) {
            w_tiles[pair_at[p]] = 0;
        }
        for (uint32_t i = 0; i < tokens; ++i) {
            const uint32_t* index = reinterpret_cast<const uint32_t*>(base + o_index + i * ROW_STRIDE);
            if constexpr (PIPE && W_TILED) {
                const uint32_t r = (t0 + i) % W_T % 32;
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(base + o_weight) +
                                       tl.w_slot[i] * W_COLUMN_TILES * 1024 + (r >> 4) * 512 + (r & 15) * 16;
                const uint32_t row_at = (i >> 4) * 512 + (i & 15) * 16;
                for (uint32_t j = 0; j < K; ++j) {
                    const uint32_t y_row = index[j];
                    if (y_row < Y_ROWS) {  // else not routed to an expert here
                        const uint32_t c = npairs % 32;
                        const uint32_t at = (npairs / 32) * 1024 + row_at + (c >> 4) * 256 + (c & 15);
                        w_tiles[at] = (static_cast<uint32_t>(tile[col_hi[j]]) << 16) | tile[col_lo[j]];
                        pair_row[npairs] = y_row;
                        pair_at[npairs] = at;
                        ++npairs;
                    }
                }
                continue;
            }
            const auto weight = [&](uint32_t j) -> uint32_t {
                if constexpr (W_TILED) {
                    const uint32_t r = (t0 + i) % W_T % 32;
                    const uint32_t slot = tl.w_slot[i] * W_COLUMN_TILES;
                    const auto half = [&](uint32_t c) -> uint32_t {
                        const uint16_t* tile =
                            reinterpret_cast<const uint16_t*>(base + o_weight + (slot + c / 32) * 2048);
                        return tile[((r >> 4) * 2 + ((c % 32) >> 4)) * 256 + (r & 15) * 16 + (c & 15)];
                    };
                    return (half(K + j) << 16) | half(2 * K + j);
                }
                return reinterpret_cast<const uint32_t*>(base + o_weight + i * W_STRIDE)[j];
            };
            for (uint32_t j = 0; j < K; ++j) {
                if (index[j] < Y_ROWS) {  // else not routed to an expert here
                    const uint32_t c = npairs % 32;
                    const uint32_t at =
                        (npairs / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
                    w_tiles[at] = weight(j);
                    pair_row[npairs] = index[j];
                    pair_at[npairs] = at;
                    ++npairs;
                }
            }
        }
        }
        last_pairs[half_w] = npairs;
        const uint32_t kq = npairs == 0 ? 1 : (npairs + 31) / 32;

        {
            DeviceZoneScopedN("CR-MRES");
            cbmeta.reserve_back(1);
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = kq;
        asm volatile("fence" ::: "memory");
        cbmeta.push_back(1);
        cbw.push_back(W_PAGES);

        // beside a producer of the expert outputs (same program): its rows of this tile's group have landed
        if constexpr (EXPERT_WAIT == 1) {
            if (n == 0) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EXPERT_SEM)), EXPERT_TARGET);
            }
        } else if constexpr (EXPERT_WAIT == 2) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EXPERT_SEM)), tl.group + 1);
        }
        if constexpr (EXPERT_WAIT != 0) {
            invalidate_l1_cache();
        }

        {
        DeviceZoneScopedN("CR-ROWS");  // the tile's rows (with CR-ROUTE and the W build: CR-TILE)
        for (uint32_t b = 0; b < DT / DB; ++b) {
            for (uint32_t s = 0; s < S; ++s) {
                const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2 + s), DT * 32 * 2);
                for (uint32_t tq = 0; tq < kq; ++tq) {
                    {
                        DeviceZoneScopedN("CR-RESERVE");
                        cbrows.reserve_back(DB);
                    }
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
        }
        if constexpr (PIPE) {
            asm volatile("fence" ::: "memory");  // the next tile's routing landed with the barriers above
        }
    }
}
