// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast — the page walk shared by the reader and the writer.
//
// Both kernels walk a core's pages in the identical order, so CB slot i always holds the page the writer stores back.
// The pages of an interleaved buffer sit on the DRAM banks round-robin (page p on bank p % nb). The host orders them
// by bank GROUP (`group` consecutive banks) and gives each core a run of that order: within a group the walk takes
// `group` consecutive pages (one per bank of the group), then skips the `skip` = nb - group pages of the other banks.
//   - group = nb (skip 0): plain contiguous pages;
//   - group = 1 (skip nb - 1): one bank's pages, p, p + nb, p + 2nb, ...;
//   - group = the banks of one DRAM column: that column's banks only.
// A core visits seg0_count pages from seg0_page, then seg1_count pages from seg1_page; each segment starts run_pos
// pages into its group run. Two segments cover a contiguous run rotated by a bank-stagger offset ([start + offset,
// end) then [start, start + offset)), or a run that crosses from one group into the next. The host
// (aten_typecast_planner.cpp -> core_segments) guarantees seg0_count >= 1.
//
// group and skip are core-uniform compile-time args ("walk_group" / "walk_skip"), so the contiguous walk (skip 0)
// compiles to a plain page increment: no run bookkeeping on the 1-tile-per-core latency path.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "aten_typecast_args.hpp"

namespace aten_typecast {

template <uint32_t group, uint32_t skip>
class PageWalk {
    static_assert(group >= 1, "a bank group holds at least one bank");

public:
    // The walk words, at runtime-arg indices [first_arg, first_arg + NUM_ARGS) in both kernels, in walk_word order
    // (aten_typecast_args.hpp, the slots the program factory writes).
    static constexpr uint32_t NUM_ARGS = walk_word::COUNT;

    explicit PageWalk(uint32_t first_arg) :
        page_(get_arg_val<uint32_t>(first_arg + walk_word::SEG0_PAGE)),
        left_(get_arg_val<uint32_t>(first_arg + walk_word::SEG0_COUNT)),
        run_pos_(get_arg_val<uint32_t>(first_arg + walk_word::SEG0_RUN_POS)),
        next_page_(get_arg_val<uint32_t>(first_arg + walk_word::SEG1_PAGE)),
        next_left_(get_arg_val<uint32_t>(first_arg + walk_word::SEG1_COUNT)),
        next_run_pos_(get_arg_val<uint32_t>(first_arg + walk_word::SEG1_RUN_POS)) {
        ASSERT(left_ >= 1 && run_pos_ < group && next_run_pos_ < group);
    }

    // Pages this core walks in total (both segments); valid before the first next().
    uint32_t total() const { return left_ + next_left_; }

    // The next page id; call it exactly total() times.
    uint32_t next() {
        const uint32_t page = page_;
        ++page_;
        if constexpr (skip != 0) {
            if (++run_pos_ == group) {
                run_pos_ = 0;
                page_ += skip;
            }
        }
        if (--left_ == 0) {
            page_ = next_page_;
            left_ = next_left_;
            run_pos_ = next_run_pos_;
            next_left_ = 0;
        }
        return page;
    }

private:
    uint32_t page_;
    uint32_t left_;
    uint32_t run_pos_;
    uint32_t next_page_;
    uint32_t next_left_;
    uint32_t next_run_pos_;
};

}  // namespace aten_typecast
