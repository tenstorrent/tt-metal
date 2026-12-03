// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast — the page walk shared by the reader and the writer.
//
// Both kernels walk a core's pages in the identical order, so CB slot i always holds the page the writer stores back.
// The pages of an interleaved buffer sit on the DRAM banks round-robin (page p on bank p % nb). The host orders them
// by bank GROUP — `group` consecutive banks — and gives each core a run of that order: within a group the walk takes
// `group` consecutive pages (one per bank of the group), then skips the nb - group pages of the other banks.
//   - group = nb (skip 0): plain contiguous pages;
//   - group = 1 (skip nb - 1): one bank's pages, p, p + nb, p + 2nb, ...;
//   - group = the banks of one DRAM column: that column's banks only.
// A core visits seg0_count pages from seg0_page, then seg1_count pages from seg1_page; each segment starts run_pos
// pages into its group run. Two segments cover a contiguous run rotated by a bank-stagger offset ([start + offset,
// end) then [start, start + offset)), or a run that crosses from one group into the next. The host
// (aten_typecast_program_descriptor.py -> core_segments) guarantees seg0_count >= 1.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace aten_typecast {

class PageWalk {
public:
    // The walk words, at runtime-arg indices [first_arg, first_arg + NUM_ARGS) in both kernels:
    // seg0_page, seg0_count, seg0_run_pos, seg1_page, seg1_count, seg1_run_pos, group, skip.
    static constexpr uint32_t NUM_ARGS = 8;

    explicit PageWalk(uint32_t first_arg) :
        page_(get_arg_val<uint32_t>(first_arg)),
        left_(get_arg_val<uint32_t>(first_arg + 1)),
        run_pos_(get_arg_val<uint32_t>(first_arg + 2)),
        next_page_(get_arg_val<uint32_t>(first_arg + 3)),
        next_left_(get_arg_val<uint32_t>(first_arg + 4)),
        next_run_pos_(get_arg_val<uint32_t>(first_arg + 5)),
        group_(get_arg_val<uint32_t>(first_arg + 6)),
        skip_(get_arg_val<uint32_t>(first_arg + 7)) {
        ASSERT(left_ >= 1 && group_ >= 1 && run_pos_ < group_ && next_run_pos_ < group_);
    }

    // Pages this core walks in total (both segments); valid before the first next().
    uint32_t total() const { return left_ + next_left_; }

    // The next page id; call it exactly total() times.
    uint32_t next() {
        const uint32_t page = page_;
        ++page_;
        if (++run_pos_ == group_) {
            run_pos_ = 0;
            page_ += skip_;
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
    uint32_t group_;
    uint32_t skip_;
};

}  // namespace aten_typecast
