// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The block decomposition of the `row_bcast_strips` regime: the single source of truth that the reader, the
// compute kernel and the writer all walk, so the three agree on every block.
//
// Units are column strips (n, g, c): `rows(g)` tiles of output column c in row group g of output image n,
// numbered u = (n * G + g) * Wt + c (c fastest). A core owns the run [start_unit, start_unit + num_units).
// The walker cuts that run into blocks at every (n, g) boundary and every `block_cols` columns; one block is
// `rows x cols` output tiles, inside one image and one row group, with `cols <= block_cols`.
//
// Row group g of G spans tile rows [g * Ht / G, (g + 1) * Ht / G), both bounds rounded down.

#pragma once

#include <cstdint>

namespace multiply {

struct Block {
    uint32_t n;          // output image (folded leading dims)
    uint32_t row_begin;  // first tile row of the block in the image
    uint32_t rows;       // tile rows in the block (the row group's height)
    uint32_t col_begin;  // first tile column of the block
    uint32_t cols;       // tile columns in the block, <= block_cols
};

class BlockWalker {
public:
    BlockWalker(uint32_t start_unit, uint32_t num_units, uint32_t G, uint32_t Ht, uint32_t Wt, uint32_t block_cols) :
        u_(start_unit), end_(start_unit + num_units), G_(G), Ht_(Ht), Wt_(Wt), block_cols_(block_cols) {}

    // Writes the next block into `b`; false when the run is exhausted.
    bool next(Block& b) {
        if (u_ >= end_) {
            return false;
        }
        const uint32_t ng = u_ / Wt_;
        const uint32_t c = u_ - ng * Wt_;
        const uint32_t g = ng % G_;
        uint32_t cols = Wt_ - c;
        if (cols > block_cols_) {
            cols = block_cols_;
        }
        if (cols > end_ - u_) {
            cols = end_ - u_;
        }
        b.n = ng / G_;
        b.row_begin = g * Ht_ / G_;
        b.rows = (g + 1) * Ht_ / G_ - b.row_begin;
        b.col_begin = c;
        b.cols = cols;
        u_ += cols;
        return true;
    }

private:
    uint32_t u_;
    uint32_t end_;
    uint32_t G_;
    uint32_t Ht_;
    uint32_t Wt_;
    uint32_t block_cols_;
};

// NEO t of C takes a contiguous sub-run of its cluster's unit run [start, start + count): the first count % C
// NEOs one unit more, so a lower NEO never has fewer units than a higher one. Reader hart t (R == C), NEO t and
// the writer hart serving NEO t all walk that sub-run with the walker above.
struct Share {
    uint32_t start;
    uint32_t count;
};

inline Share neo_share(uint32_t start, uint32_t count, uint32_t C, uint32_t t) {
    const uint32_t q = count / C;
    const uint32_t rem = count - q * C;
    return {start + t * q + (t < rem ? t : rem), q + (t < rem ? 1u : 0u)};
}

// The output tiles of a sub-run in the order the compute kernel packs them: block by block, each block's
// rows x cols tiles row-major. `next` gives the page id of the next tile and whether it lies in its image's last
// tile row; false once the sub-run is done.
class TileCursor {
public:
    TileCursor() : walker_(0, 0, 1, 1, 1, 1), live_(false), r_(0), j_(0), row_page_(0), Ht_(1), Wt_(1) {}
    TileCursor(Share s, uint32_t G, uint32_t Ht, uint32_t Wt, uint32_t block_cols) :
        walker_(s.start, s.count, G, Ht, Wt, block_cols), r_(0), j_(0), row_page_(0), Ht_(Ht), Wt_(Wt) {
        live_ = walker_.next(blk_);
        if (live_) {
            row_page_ = (blk_.n * Ht_ + blk_.row_begin) * Wt_ + blk_.col_begin;
        }
    }

    bool next(uint32_t& page, bool& last_row) {
        if (!live_) {
            return false;
        }
        page = row_page_ + j_;
        last_row = blk_.row_begin + r_ == Ht_ - 1;
        if (++j_ == blk_.cols) {
            j_ = 0;
            if (++r_ == blk_.rows) {
                r_ = 0;
                live_ = walker_.next(blk_);
                if (live_) {
                    row_page_ = (blk_.n * Ht_ + blk_.row_begin) * Wt_ + blk_.col_begin;
                }
            } else {
                row_page_ += Wt_;
            }
        }
        return true;
    }

private:
    BlockWalker walker_;
    Block blk_;
    bool live_;
    uint32_t r_;
    uint32_t j_;
    uint32_t row_page_;
    uint32_t Ht_;
    uint32_t Wt_;
};

}  // namespace multiply
