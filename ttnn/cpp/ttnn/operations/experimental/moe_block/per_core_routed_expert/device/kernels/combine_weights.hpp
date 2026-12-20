// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine with pair lists: the weight matrices, built on the writer RISC (idle while the compute runs) a
// few token tiles ahead of the compute. Per token tile: its pair list (face 1 of its combine_row_index tile: count,
// then row << 8 | token << 3 | choice, moe_routing_index.cpp) and its routing tiles are read (two buffers: tile m + 1's
// travel while tile m's matrices are built), then per pair tile q an fp32 tile W_q (row = token, column = the pair's
// place in the list, value = its routing weight) goes to cb_weights and the pair tiles kq to cb_meta. A W set's
// entries are cleared when the set comes round again (the sets are zeroed once at the start).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace moe_combine_weights {

// K: top-k; N: token rows; W_T: the routing's rows per head; I_T: combine_row_index's rows per head (a multiple of 32);
// W_BUFS: W sets in cb_weights (K pages each)
template <uint32_t K, uint32_t N, uint32_t W_T, uint32_t I_T, uint32_t W_BUFS>
class Builder {
public:
    static constexpr uint32_t W_T_TILES = (W_T + 31) / 32;
    static constexpr uint32_t W_COLUMN_TILES = (3 * K + 31) / 32;
    static constexpr uint32_t I_T_TILES = I_T / 32;
    static constexpr uint32_t MAX_PAIRS = 32 * K;
    static constexpr uint32_t W_PAGES = K;
    static constexpr bool fits = I_T % 32 == 0 && K <= 8;  // the pair lists' format (checked where used)

    // route: two buffers of route_bytes (a 1 KB pair list, then the routing tiles); pair_at: W_BUFS * MAX_PAIRS words
    Builder(
        uint32_t cb_weights, uint32_t cb_meta, uint32_t route, uint32_t route_bytes, uint32_t pair_at) :
        cbw_(cb_weights), cbmeta_(cb_meta), route_(route), route_bytes_(route_bytes), pair_at_(pair_at) {
        for (uint32_t j = 0; j < K; ++j) {
            off_hi_[j] = column_offset(K + j);
            off_lo_[j] = column_offset(2 * K + j);
        }
    }

    // zero the W sets (before any is handed on)
    void zero_sets() {
        cbw_.reserve_back(W_BUFS * W_PAGES);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw_.get_write_ptr());
        for (uint32_t i = 0; i < W_BUFS * W_PAGES * 1024; ++i) {
            w[i] = 0;
        }
        asm volatile("fence" ::: "memory");
    }

    // token tile u's pair list and routing tiles into buffer h (no barrier)
    template <typename Noc, typename IndexAcc, typename WeightAcc>
    void read(Noc& noc, const IndexAcc& index_acc, const WeightAcc& weight_acc, uint32_t h, uint32_t u) {
        const uint32_t t0 = u * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        const uint32_t buf = route_ + h * route_bytes_;
        noc.async_read(
            index_acc,
            CoreLocalMem<uint32_t>(buf),
            1024,
            {.page_id = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32, .offset_bytes = 1024},
            {});
        // routing tiles: every tile the token rows touch (heads of W_T rows each), whole column tiles each
        uint32_t slots = 0, last = 0xFFFFFFFF;
        for (uint32_t i = 0; i < tokens; ++i) {
            const uint32_t row = t0 + i;
            const uint32_t page = ((row / W_T) * W_T_TILES + (row % W_T) / 32) * W_COLUMN_TILES;
            if (page != last) {
                for (uint32_t c = 0; c < W_COLUMN_TILES; ++c) {
                    noc.async_read(
                        weight_acc,
                        CoreLocalMem<uint32_t>(buf + 1024 + (slots * W_COLUMN_TILES + c) * 2048),
                        2048,
                        {.page_id = page + c},
                        {});
                }
                last = page;
                ++slots;
            }
            const uint32_t r = row % W_T % 32;
            route_row_[h][i] = buf + 1024 + (slots - 1) * W_COLUMN_TILES * 2048 + (r / 16) * 1024 + (r % 16) * 32;
        }
    }

    // token tile n's matrices from buffer h (landed) into W set n % W_BUFS; its kq into cb_meta
    void build(uint32_t n, uint32_t h) {
        const volatile tt_l1_ptr uint32_t* list =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(route_ + h * route_bytes_);
        uint32_t* pair_at = reinterpret_cast<uint32_t*>(pair_at_) + (n % W_BUFS) * MAX_PAIRS;
        cbw_.reserve_back(W_PAGES);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw_.get_write_ptr());
        for (uint32_t p = 0; p < last_pairs_[n % W_BUFS]; ++p) {
            w[pair_at[p]] = 0;
        }
        const uint32_t npairs = list[0];
        for (uint32_t p = 0; p < npairs; ++p) {
            const uint32_t e = list[1 + p];
            const uint32_t i = (e >> 3) & 31, j = e & 7;
            const uint32_t row = route_row_[h][i];
            const uint32_t hi = *reinterpret_cast<const volatile uint16_t*>(row + off_hi_[j]);
            const uint32_t lo = *reinterpret_cast<const volatile uint16_t*>(row + off_lo_[j]);
            const uint32_t c = p % 32;
            const uint32_t at = (p / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
            w[at] = (hi << 16) | lo;
            pair_at[p] = at;
        }
        last_pairs_[n % W_BUFS] = npairs;
        cbmeta_.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta_.get_write_ptr()) = npairs == 0 ? 1 : (npairs + 31) / 32;
        asm volatile("fence" ::: "memory");
        cbmeta_.push_back(1);
        cbw_.push_back(W_PAGES);
    }

private:
    // byte offset of routing column c in a token's routing tile row (column tiles of 32, faces of 16 columns)
    static constexpr uint32_t column_offset(uint32_t c) {
        return (c / 32) * 2048 + ((c % 32) / 16) * 512 + (c % 16) * 2;
    }

    CircularBuffer cbw_, cbmeta_;
    uint32_t route_, route_bytes_, pair_at_;
    uint32_t off_hi_[K], off_lo_[K];
    uint32_t route_row_[2][32];
    uint32_t last_pairs_[W_BUFS] = {};
};

// Builds the matrices of a core's token tiles (in its walk order) up to `lead` tiles past the one the writer waits on.
template <typename Builder, typename Walk, typename Noc, typename IndexAcc, typename WeightAcc>
class Ahead {
public:
    // (enabled false: does nothing)
    Ahead(Builder& b, Walk& walk, Noc& noc, const IndexAcc& index_acc, const WeightAcc& weight_acc, bool enabled) :
        b_(b), walk_(walk), noc_(noc), index_acc_(index_acc), weight_acc_(weight_acc), total_(enabled ? walk.total() : 0) {
        if (total_ > 0) {
            b_.read(noc_, index_acc_, weight_acc_, 0, walk_.next());
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
    }

    // tile n's matrices (and those of the tiles up to n + lead) handed on
    void upto(uint32_t n, uint32_t lead) {
        const uint32_t end = n + lead + 1 < total_ ? n + lead + 1 : total_;
        while (built_ < end) {
            const uint32_t m = built_++;
            if (m + 1 < total_) {  // tile m + 1's list and routing travel while tile m's matrices are built
                b_.read(noc_, index_acc_, weight_acc_, (m + 1) % 2, walk_.next());
            }
            b_.build(m, m % 2);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
    }

private:
    Builder& b_;
    Walk& walk_;
    Noc& noc_;
    const IndexAcc& index_acc_;
    const WeightAcc& weight_acc_;
    uint32_t total_;
    uint32_t built_ = 0;
};

}  // namespace moe_combine_weights
