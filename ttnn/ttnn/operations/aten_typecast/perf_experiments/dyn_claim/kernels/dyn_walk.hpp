// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim bench — page walks shared by the reader and the writer.
//
// Pages are ordered by bank group (`group` consecutive banks = one DRAM column): position q of group g is page
// (q / group) * nb + g * group + q % group (nb = group + skip). Within a group a walk takes `group` consecutive pages
// then skips `skip`. Same order as the op's aten_typecast::PageWalk (kernels/aten_typecast_page_walk.hpp), minus its
// non-empty assert (a core may own no static base here).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace dyn {

// One run of `left` pages starting at `page`, `run_pos` pages into its group run.
template <uint32_t group, uint32_t skip>
struct Run {
    uint32_t page;
    uint32_t run_pos;
    FORCE_INLINE uint32_t next() {
        const uint32_t p = page;
        ++page;
        if constexpr (skip != 0) {
            if (++run_pos == group) {
                run_pos = 0;
                page += skip;
            }
        }
        return p;
    }
};

// Position q of group g -> (page, run_pos).
template <uint32_t group, uint32_t skip>
FORCE_INLINE Run<group, skip> run_at(uint32_t g, uint32_t q) {
    constexpr uint32_t nb = group + skip;
    return Run<group, skip>{(q / group) * nb + g * group + q % group, q % group};
}

// The op's two-segment static walk (6 runtime-arg words), allowed to be empty.
template <uint32_t group, uint32_t skip>
class Walk {
public:
    explicit Walk(uint32_t first_arg) :
        run_{get_arg_val<uint32_t>(first_arg), get_arg_val<uint32_t>(first_arg + 2)},
        left_(get_arg_val<uint32_t>(first_arg + 1)),
        next_{get_arg_val<uint32_t>(first_arg + 3), get_arg_val<uint32_t>(first_arg + 5)},
        next_left_(get_arg_val<uint32_t>(first_arg + 4)) {}
    uint32_t total() const { return left_ + next_left_; }
    FORCE_INLINE uint32_t next() {
        const uint32_t p = run_.next();
        if (--left_ == 0) {
            run_ = next_;
            left_ = next_left_;
            next_left_ = 0;
        }
        return p;
    }

private:
    Run<group, skip> run_;
    uint32_t left_;
    Run<group, skip> next_;
    uint32_t next_left_;
};

// Control-CB messages (one 16 B page each).
// reader -> writer, one per dynamic block: {page, run_pos, count}; count == 0 ends the stream.
// reader -> compute, one per claimed chunk: {blocks}; blocks == 0 ends the stream.
constexpr uint32_t CTRL_PAGE_BYTES = 16;

}  // namespace dyn
