// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Split output (`chunks`): the logical output (..., M, N_out) is written as GM_OUT_CHUNKS separate interleaved
// tensors of equal width `row_tiles` = N_out / GM_OUT_CHUNKS tiles; output tile column gc lands in chunk
// gc / row_tiles at local column gc % row_tiles. Every chunk shares one memory config, dtype and shape, so one
// TensorAccessorArgs serves all of them -- only the base address differs (the chunk table: chunk 0's address is the
// kernel's existing output-address arg, chunks 1.. follow in the RT args).
//
// The tiles a core computes are unchanged; only the store address changes. A row segment of a block that straddles a
// chunk boundary is written as one run per chunk (the chunk is located once per row, then advanced, never divided per
// tile). With a column stride (the R1b bank-local stream: block column n is output column gc0 + n * stride) the chunk
// is advanced tile by tile as the strided column crosses chunk boundaries -- any chunk width, odd or one tile.
// GM_OUT_CHUNKS absent / 1: one chunk of width N_out -- byte-identical page arithmetic to an unsplit output.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef GM_OUT_CHUNKS
#define GM_OUT_CHUNKS 1
#endif

namespace out_chunks {
constexpr uint32_t num = GM_OUT_CHUNKS;
// Perf tooling (/perf-measure ablation, host ABLATE_DEFINES "GM_ABLATE_OUT"): the output tile writes are stubbed;
// every flush / barrier / CB handshake / trip count around them stays. Production never defines it.
#ifdef GM_ABLATE_OUT
constexpr bool ablate_out = true;
#else
constexpr bool ablate_out = false;
#endif
static_assert(num >= 1);
// drain_noc_balance (b): GM_DRAIN_ROT selects the per-core rotation of the row walk (0 off: the in-order walk).
#ifndef GM_DRAIN_ROT
#define GM_DRAIN_ROT 0
#endif
#ifndef GM_DRAIN_ROT_MIN
#define GM_DRAIN_ROT_MIN 0
#endif
FORCE_INLINE uint32_t rotation() {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    if constexpr (GM_DRAIN_ROT == 1) {
        return (lx + 3 * ly) & 15;  // spreads over 8 banks within +-1 core on the 11 x 10 grid
    } else if constexpr (GM_DRAIN_ROT == 2) {
        return (3 * lx + 5 * ly) & 15;
    } else {
        return 0;
    }
}

struct Table {
    uint32_t row_tiles;  // output tiles per tile row of ONE chunk (N_out tiles when num == 1)
    uint32_t addr[num];  // per-chunk buffer base address
};

// Chunk 0's address is `addr0`; chunks 1 .. num-1 are read from RT args starting at `arg` (advanced).
FORCE_INLINE Table read_table(uint32_t addr0, uint32_t row_tiles, uint32_t& arg) {
    Table t{};
    t.row_tiles = row_tiles;
    t.addr[0] = addr0;
    for (uint32_t i = 1; i < num; ++i) {
        t.addr[i] = get_arg_val<uint32_t>(arg++);
    }
    return t;
}

// Write `cols` output tiles of tile row `trow` (row * row_tiles is the row's first page in every chunk), block column
// n landing at global output column gc0 + n * stride, from L1 tiles packed `tile_bytes` apart at `l1`. `owns(n)`
// selects the tiles this RISC writes (n = 0 .. cols-1, the block-relative column / position; page = the tile's page in
// its chunk, for bank-aware ownership); the others are skipped.
template <typename Args, typename Owns>
FORCE_INLINE void write_row(
    const Args& args,
    const Table& t,
    uint32_t page_bytes,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t gc0,
    uint32_t cols,
    Owns owns,
    uint32_t stride = 1) {
    if (cols == 0) {
        return;
    }
    uint32_t c = 0;
    uint32_t lc = gc0;
    if constexpr (num > 1) {
        c = gc0 / t.row_tiles;
        lc = gc0 - c * t.row_tiles;
    }
    const uint32_t row_page = trow * t.row_tiles;
    if (stride == 1) {
#if GM_DRAIN_ROT
        // drain_noc_balance (b): bank-staggered issue order. Position p of the row (the ownership index: the
        // tail split cuts positions, so each RISC keeps a contiguous run) writes block column (p + rot) % cols,
        // rot a per-core offset, so the grid's cores start their rows on different DRAM banks instead of every
        // core walking banks 0, 1, ... in lockstep. Division-free: rot < 16, the chunk cursor is advanced.
        // GM_DRAIN_ROT_MIN (the DRAM bank count): only a row covering every bank is rotated (a narrower row's
        // start bank is already set by its column offset; measured +4 us on the 3-tile VAE rows).
        uint32_t rot = cols >= GM_DRAIN_ROT_MIN ? rotation() : 0;
        while (rot >= cols) {
            rot -= cols;
        }
        auto run = [&](uint32_t cc, uint32_t lcc, uint32_t n0, uint32_t cnt, uint32_t p0) {
            uint32_t k = 0;
            uint32_t la = l1 + n0 * tile_bytes;
            while (k < cnt) {
                const auto acc = TensorAccessor(args, t.addr[cc], page_bytes);
                uint32_t seg = cnt - k;
                if constexpr (num > 1) {
                    if (seg > t.row_tiles - lcc) {
                        seg = t.row_tiles - lcc;
                    }
                }
                const uint32_t page = row_page + lcc;
                for (uint32_t j = 0; j < seg; ++j) {
                    if (!ablate_out && owns(p0 + k + j, page + j)) {
                        noc_async_write(la, acc.get_noc_addr(page + j), tile_bytes);
                    }
                    la += tile_bytes;
                }
                k += seg;
                ++cc;
                lcc = 0;
            }
        };
        // Columns [rot, cols) at positions [0, cols - rot), then columns [0, rot) at [cols - rot, cols).
        uint32_t c1 = c, lc1 = lc + rot;
        if constexpr (num > 1) {
            while (lc1 >= t.row_tiles) {
                lc1 -= t.row_tiles;
                ++c1;
            }
        }
        run(c1, lc1, rot, cols - rot, 0);
        run(c, lc, 0, rot, cols - rot);
        return;
#endif
        // Contiguous columns: one run per chunk.
        uint32_t n = 0;
        while (n < cols) {
            const auto acc = TensorAccessor(args, t.addr[c], page_bytes);
            uint32_t seg = cols - n;
            if constexpr (num > 1) {
                if (seg > t.row_tiles - lc) {
                    seg = t.row_tiles - lc;
                }
            }
            const uint32_t page = row_page + lc;
            for (uint32_t j = 0; j < seg; ++j) {
                if (!ablate_out && owns(n + j, page + j)) {
                    noc_async_write(l1, acc.get_noc_addr(page + j), tile_bytes);
                }
                l1 += tile_bytes;
            }
            n += seg;
            ++c;
            lc = 0;
        }
    } else {
        // Strided columns: the chunk advances whenever the column passes a chunk's width.
        for (uint32_t n = 0; n < cols; ++n) {
            if (!ablate_out && owns(n, row_page + lc)) {
                const auto acc = TensorAccessor(args, t.addr[c], page_bytes);
                noc_async_write(l1, acc.get_noc_addr(row_page + lc), tile_bytes);
            }
            l1 += tile_bytes;
            lc += stride;
            if constexpr (num > 1) {
                while (lc >= t.row_tiles) {
                    lc -= t.row_tiles;
                    ++c;
                }
            }
        }
    }
}
}  // namespace out_chunks
