// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mode1d's dispatch terms (TRC, replacing N16's fitted replay share): n_rects (the rectangles _hw.rects_crs
// makes of a core list), kernel_ranges, dispatch_rects (config destinations / kernel groups of program_1d) and
// dispatch_terms. The 1D price is max(period, in-replay dispatch); the binaries and replay terms are reported.
// Counts only (no constant here): the program's config destinations and kernel groups from its core rectangles; the
// cycles per rectangle and the replay terms are dispatch::terms' (dispatch.cpp). DESIGN §2.5 (N16 -> TRC), §2.27 (FLR:
// the period's floor is the dispatch with binaries)

#include "cost1d.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace ttnn::experimental::prim::automatmul::cost1d {

int64_t n_rects(const std::vector<Core>& cores) {
    // the distinct cores by row (y), then column (x): the rows in ascending y, each row's columns ascending (PLAN1:
    // a sorted vector instead of a std::set + std::map; same rows, runs and merge order)
    std::vector<Core> yx;
    yx.reserve(cores.size());
    for (const auto& c : cores) {
        yx.emplace_back(c.second, c.first);
    }
    std::sort(yx.begin(), yx.end());
    yx.erase(std::unique(yx.begin(), yx.end()), yx.end());
    struct Box {
        uint32_t x0, x1, y0, y1;
    };
    std::vector<Box> boxes;
    for (size_t r0 = 0; r0 < yx.size();) {
        const uint32_t y = yx[r0].first;
        size_t r1 = r0;
        while (r1 < yx.size() && yx[r1].first == y) {
            ++r1;
        }
        for (size_t i = r0; i < r1;) {  // the row's runs of consecutive columns
            const uint32_t x0 = yx[i].second;
            size_t k = i;
            while (k + 1 < r1 && yx[k + 1].second == yx[k].second + 1) {
                ++k;
            }
            const uint32_t x1 = yx[k].second;
            i = k + 1;
            bool merged = false;
            for (auto& bx : boxes) {
                if (bx.x0 == x0 && bx.x1 == x1 && bx.y1 + 1 == y) {
                    bx.y1 = y;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                boxes.push_back(Box{x0, x1, y, y});
            }
        }
        r0 = r1;
    }
    return int64_t(boxes.size());
}

// PLAN1 (planning time): the rectangle counts come with the memoised layout (Layout::rects_*), not recounted per call
int64_t kernel_ranges(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    const auto [rh, ro] = layout_rects(geo, Nt, pcn, w_tb, segs, place, corner);
    return 1 + 2 * rh + ro;
}

std::pair<int64_t, int64_t> dispatch_rects(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    // kernel groups: 1 + the rectangles of the cores other than the sender; config destinations: one more
    const int64_t n_kg = 1 + layout_rects(geo, Nt, pcn, w_tb, segs, place, corner).second;
    return {n_kg + 1, n_kg};
}

std::optional<dispatch::Terms> dispatch_terms(const Cfg& cfg, int64_t Nt, int64_t w_tb, const Segs& segs, double f) {
    if (!cfg.geo) {
        return std::nullopt;  // tt_cfg: tt-metal's own program
    }
    if (cfg.ded) {  // FAB: the dedicated sender core (its two kernels) + the slices' rectangles, all receivers
        const int64_t n_kg = 1 + layout_rects(*cfg.geo, Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner).first;
        return dispatch::terms(n_kg + 1, n_kg, f);
    }
    const auto [n_cfg, n_kg] = dispatch_rects(*cfg.geo, Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner);
    return dispatch::terms(n_cfg, n_kg, f);
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
