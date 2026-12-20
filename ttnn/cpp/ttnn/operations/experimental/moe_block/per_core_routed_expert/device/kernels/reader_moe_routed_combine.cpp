// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, reader (compute_moe_routed_combine.cpp). Per token tile (32 rows of combine_row_index /
// weights): the tile's routed pairs (row index inside the expert output) in token-then-choice order, packed densely
// 32 per K tile; hands on the number of pair tiles kq, the weight matrices (per pair tile an fp32 tile: row i =
// token, column c = the pair's place) and, per output column block, the kq K tiles' 32 rows each (row-major, zeros
// after the last pair). combine_row_index is moe_routing_index's UINT32 TILE [..., T, K] (with whole tiles per T a
// token tile's rows are faces 0 and 2, read as 32 rows of 64 bytes); the weights are moe_router's UINT16 TILE routing
// ([..., T, 3 K]: the weights' upper fp32 halves in columns [K, 2 K), lower halves in [2 K, 3 K)).
//
// Pipelined over the token tiles: tile n's rows travel while tile n + 1's pairs and weight matrices are built and
// tile n + 2's routing is read (two routing buffers), so the NoC latency hides behind the scalar work. A tile's pairs
// come from a branch-free pass over its tokens' index words into lists in the RISC's local data RAM; a K-tile slot of
// the row CB only gets the zero rows its previous use left non-zero.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "combine_order.hpp"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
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
constexpr uint32_t W_PAGE = get_named_compile_time_arg_val("weights_page_bytes");
constexpr uint32_t W_T = get_named_compile_time_arg_val("weights_rows");
constexpr uint32_t W_T_TILES = (W_T + 31) / 32;
constexpr uint32_t W_COLUMN_TILES = (3 * K + 31) / 32;
constexpr uint32_t I_T = get_named_compile_time_arg_val("index_rows");
constexpr uint32_t I_T_TILES = (I_T + 31) / 32;
constexpr bool I_FACES = I_T % 32 == 0;
// combine_row_index carries each tile's pair list in its face 1 (moe_routing_index.cpp, PAIR_LISTS): read that instead
// of the index rows
constexpr bool PAIR_LISTS = get_named_compile_time_arg_val("pair_lists") != 0;
// scratch layout (bytes)
constexpr uint32_t O_INDEX = get_named_compile_time_arg_val("o_index");          // 32 index rows (routing buffer 0)
constexpr uint32_t O_WEIGHT = get_named_compile_time_arg_val("o_weight");        // the routing tiles (buffer 0)
constexpr uint32_t ROUTE_BYTES = get_named_compile_time_arg_val("route_bytes");  // buffer 1 = buffer 0 + this
constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");  // W positions (and the lists if large)
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");  // >= 32 rows of a column block
constexpr uint32_t ROW_SLOTS = get_named_compile_time_arg_val("row_slots");    // K tiles in the row CB

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)
constexpr uint32_t K_TILE_BYTES = 32 * BLOCK_BYTES;
constexpr uint32_t NB = DT / DB;  // column blocks
constexpr bool STEP_ORDER = get_named_compile_time_arg_val("step_order") != 0;
constexpr uint32_t RING = get_named_compile_time_arg_val("ring_size");
constexpr uint32_t RING_INDEX = get_named_compile_time_arg_val("ring_index");
constexpr uint32_t W_PAGES = K;  // per pair tile its weight matrix
constexpr uint32_t MAX_PAIRS = 32 * K;
static_assert(ZERO_BYTES >= K_TILE_BYTES);
static_assert(ROW_STRIDE == 64 && K <= 16);
static_assert(!PAIR_LISTS || (I_FACES && K <= 8));

// the pair lists in the local data RAM (2-cycle loads, 1-cycle stores) when they fit, else in the scratch CB
constexpr bool LOCAL_PAIRS = MAX_PAIRS * 6 <= 2048;
uint32_t local_pair_row[LOCAL_PAIRS ? MAX_PAIRS : 1];  // the pair's expert output row
uint16_t local_pair_tk[LOCAL_PAIRS ? MAX_PAIRS : 1];   // its token << 4 | choice
uint32_t route_row[2][32];       // per routing buffer and token: the address of its routing tile row (column 0)
uint32_t rows_dirty[ROW_SLOTS];  // per K-tile slot of the row CB: its leading rows that may be non-zero

// byte offset of routing column c in a token's routing tile row (column tiles of 32, faces of 16 columns)
constexpr uint32_t column_offset(uint32_t c) { return (c / 32) * 2048 + ((c % 32) / 16) * 512 + (c % 16) * 2; }

}  // namespace

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), ROUTE_PAGE);
    const auto weight_acc = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(1), W_PAGE);
    const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2), DT * 32 * 2);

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
    // the weight matrices, W_BUFS sets of W_PAGES (tile n's in set n % W_BUFS)
    constexpr uint32_t W_BUFS = 3;
    cbw.reserve_back(W_BUFS * W_PAGES);
    {
        volatile tt_l1_ptr uint32_t* w_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t i = 0; i < W_BUFS * W_PAGES * 1024; ++i) {
            w_all[i] = 0;
        }
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);
    for (uint32_t s = 0; s < ROW_SLOTS; ++s) {
        rows_dirty[s] = 32;  // unknown contents
    }
    uint32_t off_hi[K], off_lo[K];  // a choice's weight halves in its token's routing tile row
    for (uint32_t j = 0; j < K; ++j) {
        off_hi[j] = column_offset(K + j);
        off_lo[j] = column_offset(2 * K + j);
    }

    uint32_t* const pair_row = LOCAL_PAIRS ? local_pair_row : reinterpret_cast<uint32_t*>(base + O_PAIRS);
    uint16_t* const pair_tk =
        LOCAL_PAIRS ? local_pair_tk : reinterpret_cast<uint16_t*>(base + O_PAIRS + (1 + W_BUFS) * MAX_PAIRS * 4);
    // per W half: its pairs' entries, cleared when the half comes round again
    uint32_t* const pair_at_all = reinterpret_cast<uint32_t*>(base + O_PAIRS + MAX_PAIRS * 4);
    uint32_t last_pairs[W_BUFS] = {};

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    // the token tiles of each batch (num_units / num_batches; one batch unless fused with a consumer) dealt over the
    // cores, batch after batch; step_order: in the groups of combine_order.hpp
    constexpr uint32_t UB = num_units / num_batches;
    constexpr uint32_t BASE = UB / num_cores, REM = UB % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);
    using Order = moe_combine_order::StepOrder<RING, num_batches, UB, num_cores>;
    const uint32_t total = STEP_ORDER ? Order::total(me) : num_batches * count;
    uint32_t group = 0, g_start = 0, g_count = 0, g_j = 0, issued = 0;
    if constexpr (STEP_ORDER) {
        Order::share(me, 0, g_start, g_count);
        g_j = g_start;
    }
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

    // routing buffer h <- the next token tile's index rows and routing tiles (no barrier)
    uint32_t tokens_of[2] = {0, 0};
    const auto read_routing = [&](uint32_t h) {
        const uint32_t t0 = next_unit() * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        tokens_of[h] = tokens;
        const uint32_t o_index = O_INDEX + h * ROUTE_BYTES, o_weight = O_WEIGHT + h * ROUTE_BYTES;
        // routing tiles: every tile the token rows touch (heads of T rows each), whole column tiles each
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
            const uint32_t r = row % W_T % 32;
            route_row[h][i] = base + o_weight + (slots - 1) * W_COLUMN_TILES * 2048 + (r / 16) * 1024 + (r % 16) * 32;
        }
        if constexpr (PAIR_LISTS) {
            const uint32_t page = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32;
            noc.async_read(
                index_acc, CoreLocalMem<uint32_t>(base + o_index), 1024, {.page_id = page, .offset_bytes = 1024}, {});
        } else if constexpr (I_FACES) {
            const uint32_t page = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32;
            for (uint32_t f = 0; f < 2; ++f) {
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(base + o_index + f * 1024),
                    1024,
                    {.page_id = page, .offset_bytes = f * 2048},
                    {});
            }
        } else {
            for (uint32_t i = 0; i < tokens; ++i) {
                const uint32_t row = t0 + i, t = row % I_T;
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(base + o_index + i * ROW_STRIDE),
                    K * 4,
                    {.page_id = (row / I_T) * I_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                    {});
            }
        }
    };

    // token tile n (its routing landed in buffer n % 2): its pairs -> pair_row / pair_tk, its weight matrices -> the
    // W CB (half n % 2), its pair tiles kq -> the meta CB. Returns the pairs.
    const auto build = [&](uint32_t n) -> uint32_t {
        const uint32_t h = n % 2;
        const uint32_t tokens = tokens_of[h];
        const uint32_t* index = reinterpret_cast<const uint32_t*>(base + O_INDEX + h * ROUTE_BYTES);
        uint32_t npairs = 0;
        uint32_t* pair_at = pair_at_all + (n % W_BUFS) * MAX_PAIRS;
        cbw.reserve_back(W_PAGES);
        volatile tt_l1_ptr uint32_t* w_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t p = 0; p < last_pairs[n % W_BUFS]; ++p) {
            w_tiles[pair_at[p]] = 0;
        }
        if constexpr (PAIR_LISTS) {  // count, then row << 8 | token << 3 | choice: one pass
            npairs = index[0];
            for (uint32_t p = 0; p < npairs; ++p) {
                const uint32_t e = index[1 + p];
                const uint32_t i = (e >> 3) & 31, j = e & 7;
                const uint32_t row = route_row[h][i];
                const uint32_t hi = *reinterpret_cast<const uint16_t*>(row + off_hi[j]);
                const uint32_t lo = *reinterpret_cast<const uint16_t*>(row + off_lo[j]);
                const uint32_t c = p % 32;
                const uint32_t at = (p / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
                pair_row[p] = e >> 8;
                w_tiles[at] = (hi << 16) | lo;
                pair_at[p] = at;
            }
        }
        for (uint32_t i = 0; i < (PAIR_LISTS ? 0 : tokens); ++i, index += ROW_STRIDE / 4) {
            uint32_t v[K];
            for (uint32_t j = 0; j < K; ++j) {
                v[j] = index[j];
            }
            for (uint32_t j = 0; j < K; ++j) {  // a slot past the expert output: not routed to an expert here
                pair_row[npairs] = v[j];
                pair_tk[npairs] = (i << 4) | j;
                npairs += v[j] < Y_ROWS ? 1 : 0;
            }
        }

        for (uint32_t p = 0; p < (PAIR_LISTS ? 0 : npairs); ++p) {
            const uint32_t tk = pair_tk[p];
            const uint32_t i = tk >> 4, j = tk & 15;
            const uint32_t row = route_row[h][i];
            const uint32_t hi = *reinterpret_cast<const uint16_t*>(row + off_hi[j]);
            const uint32_t lo = *reinterpret_cast<const uint16_t*>(row + off_lo[j]);
            const uint32_t c = p % 32;
            const uint32_t at = (p / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
            w_tiles[at] = (hi << 16) | lo;
            pair_at[p] = at;
        }
        last_pairs[n % W_BUFS] = npairs;

        cbmeta.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = npairs == 0 ? 1 : (npairs + 31) / 32;
        asm volatile("fence" ::: "memory");
        cbmeta.push_back(1);
        cbw.push_back(W_PAGES);
        return npairs;
    };

    // K tile q of column block b (32 rows from pair 32 q) into the row CB slot at dst (slots in CB order)
    uint32_t slot = 0;
    const auto read_rows = [&](uint32_t dst, uint32_t npairs, uint32_t b, uint32_t q) {
        const uint32_t p0 = q * 32;
        const uint32_t m = npairs - p0 < 32 ? npairs - p0 : 32;
        for (uint32_t i = 0; i < m; ++i) {
            noc.async_read(
                y_acc,
                CoreLocalMem<uint32_t>(dst + i * BLOCK_BYTES),
                BLOCK_BYTES,
                {.page_id = pair_row[p0 + i], .offset_bytes = b * BLOCK_BYTES},
                {});
        }
        if (rows_dirty[slot] > m) {
            noc_async_read(zero_noc, dst + m * BLOCK_BYTES, (rows_dirty[slot] - m) * BLOCK_BYTES);
        }
        rows_dirty[slot] = m;
        slot = slot + 1 == ROW_SLOTS ? 0 : slot + 1;
    };

    if (total == 0) {
        return;
    }
    read_routing(0);
    if (total > 1) {
        read_routing(1);
    }
    noc.async_read_barrier();
    asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it
    uint32_t npairs = build(0);
    for (uint32_t n = 0; n < total; ++n) {
        const uint32_t kq = npairs == 0 ? 1 : (npairs + 31) / 32;
        const bool ahead = kq * NB <= ROW_SLOTS;  // all of tile n's K tiles fit in the row CB at once
        if (ahead) {
            cbrows.reserve_back(kq * NB * DB);
            const auto& cb = get_local_cb_interface(cb_rows);
            uint32_t dst = cbrows.get_write_ptr();
            for (uint32_t b = 0; b < NB; ++b) {
                for (uint32_t q = 0; q < kq; ++q) {
                    read_rows(dst, npairs, b, q);
                    dst += K_TILE_BYTES;
                    if (dst >= cb.fifo_limit) {
                        dst -= cb.fifo_size;
                    }
                }
            }
        } else {
            for (uint32_t b = 0; b < NB; ++b) {
                for (uint32_t q = 0; q < kq; ++q) {
                    cbrows.reserve_back(DB);
                    read_rows(cbrows.get_write_ptr(), npairs, b, q);
                    noc.async_read_barrier();
                    cbrows.push_back(DB);
                }
            }
        }
        // the routing of tile n + 2 into the buffer tile n used, then tile n + 1's pairs and weights (its routing
        // landed before the last barrier), while tile n's rows travel
        if (n + 2 < total) {
            read_routing(n % 2);
        }
        if (n + 1 < total) {
            npairs = build(n + 1);
        }
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");
        if (ahead) {
            for (uint32_t k = 0; k < kq * NB; ++k) {  // a push wraps only when it ends at the CB's end
                cbrows.push_back(DB);
            }
        }
    }
}
