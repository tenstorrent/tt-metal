// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, reader (compute_moe_routed_combine.cpp). Per token tile (32 rows of combine_row_index /
// weights): the tile's routed pairs (row index inside the expert outputs) in token-then-choice order, packed densely
// 32 per K tile; hands on the number of pair tiles kq, the weight matrices (per pair tile two fp32 tiles W_hi, W_lo:
// row i = token, column c = the pair's place; the weight split so that the matrix unit's 19-bit source register
// holds W_hi exactly and W_lo to 10 more bits) and, per output column block and per expert output s (hidden slices:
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
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t S = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t Y_ROWS = get_named_compile_time_arg_val("expert_rows");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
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
constexpr uint32_t O_WEIGHT = get_named_compile_time_arg_val("o_weight");  // 32 weight rows, or 2 routing tile rows
constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");    // the pairs' rows, W positions
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)

}  // namespace

// fp32 bits -> (W_hi, W_lo): W_hi the upper 19 bits (sign, exponent, 10 mantissa bits), W_lo = w - W_hi exactly
// (0 when it is not a normal fp32)
FORCE_INLINE void split_weight(uint32_t w, uint32_t& hi, uint32_t& lo) {
    hi = w & 0xFFFFE000u;
    lo = 0;
    const uint32_t m = w & 0x1FFFu, e = (w >> 23) & 0xFFu;
    if (m == 0 || e == 0 || e == 0xFFu) {
        hi = (e == 0 || e == 0xFFu) ? w : hi;
        return;
    }
    const uint32_t p = 31 - __builtin_clz(m);  // m's leading bit: value 2^(e - 150 + p)
    if (e + p <= 23) {
        return;  // below the normal range
    }
    lo = (w & 0x80000000u) | ((e + p - 23) << 23) | ((m << (23 - p)) & 0x7FFFFFu);
}

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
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
    constexpr uint32_t W_PAGES = 2 * K;
    cbw.reserve_back(2 * W_PAGES);
    {
        volatile tt_l1_ptr uint32_t* w_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t i = 0; i < 2 * W_PAGES * 1024; ++i) {
            w_all[i] = 0;
        }
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    // the token tiles dealt over the cores
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    uint32_t* pair_row = reinterpret_cast<uint32_t*>(base + O_PAIRS);  // [32 K]
    uint32_t* pair_at_all = pair_row + 32 * K;  // [2][32 K]: per W half, its pairs' words of W_hi
    uint32_t last_pairs[2] = {0, 0};
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t t0 = u * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        // routing tiles: the (at most two) tiles of the token rows, whole column tiles each
        uint32_t w_page0 = 0;
        if constexpr (W_TILED) {
            const auto w_page = [](uint32_t row) {
                return ((row / W_T) * W_T_TILES + (row % W_T) / 32) * W_COLUMN_TILES;
            };
            w_page0 = w_page(t0);
            const uint32_t w_page1 = w_page(t0 + tokens - 1);
            for (uint32_t c = 0; c < W_COLUMN_TILES; ++c) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(base + O_WEIGHT + c * 2048), 2048, {.page_id = w_page0 + c}, {});
                if (w_page1 != w_page0) {
                    noc.async_read(
                        weight_acc,
                        CoreLocalMem<uint32_t>(base + O_WEIGHT + (W_COLUMN_TILES + c) * 2048),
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
                    CoreLocalMem<uint32_t>(base + O_INDEX + h * 1024),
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
                    CoreLocalMem<uint32_t>(base + O_INDEX + i * ROW_STRIDE),
                    K * 4,
                    {.page_id = (row / I_T) * I_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                    {});
            } else if constexpr (!I_TILED) {
                noc.async_read(
                    index_acc, CoreLocalMem<uint32_t>(base + O_INDEX + i * ROW_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
            if constexpr (!W_TILED) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(base + O_WEIGHT + i * W_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
        }
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it

        // this W half is free again once the compute kernel popped the tile two before
        const uint32_t half_w = (u - start) % 2;
        uint32_t* pair_at = pair_at_all + half_w * 32 * K;
        cbw.reserve_back(W_PAGES);
        volatile tt_l1_ptr uint32_t* w_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t p = 0; p < last_pairs[half_w]; ++p) {
            w_tiles[pair_at[p]] = 0;
            w_tiles[pair_at[p] + 1024] = 0;
        }
        uint32_t npairs = 0;
        for (uint32_t i = 0; i < tokens; ++i) {
            const uint32_t* index = reinterpret_cast<const uint32_t*>(base + O_INDEX + i * ROW_STRIDE);
            const auto weight = [&](uint32_t j) -> uint32_t {
                if constexpr (W_TILED) {
                    const uint32_t row = t0 + i, r = row % W_T % 32;
                    const uint32_t slot =
                        (((row / W_T) * W_T_TILES + (row % W_T) / 32) * W_COLUMN_TILES == w_page0) ? 0 : W_COLUMN_TILES;
                    const auto half = [&](uint32_t c) -> uint32_t {
                        const uint16_t* tile =
                            reinterpret_cast<const uint16_t*>(base + O_WEIGHT + (slot + c / 32) * 2048);
                        return tile[((r >> 4) * 2 + ((c % 32) >> 4)) * 256 + (r & 15) * 16 + (c & 15)];
                    };
                    return (half(K + j) << 16) | half(2 * K + j);
                }
                return reinterpret_cast<const uint32_t*>(base + O_WEIGHT + i * W_STRIDE)[j];
            };
            for (uint32_t j = 0; j < K; ++j) {
                if (index[j] < Y_ROWS) {  // else not routed to an expert here
                    const uint32_t c = npairs % 32;
                    const uint32_t at =
                        (npairs / 32) * 2048 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
                    uint32_t hi, lo;
                    split_weight(weight(j), hi, lo);
                    w_tiles[at] = hi;
                    w_tiles[at + 1024] = lo;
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
    }
}
