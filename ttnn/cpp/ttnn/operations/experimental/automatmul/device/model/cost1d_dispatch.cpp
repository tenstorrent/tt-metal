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
    std::map<uint32_t, std::vector<uint32_t>> rows;
    for (const auto& c : std::set<Core>(cores.begin(), cores.end())) {
        rows[c.second].push_back(c.first);
    }
    struct Box {
        uint32_t x0, x1, y0, y1;
    };
    std::vector<Box> boxes;
    for (auto& [y, xs] : rows) {
        std::sort(xs.begin(), xs.end());
        std::vector<std::pair<uint32_t, uint32_t>> runs;
        uint32_t a = xs[0];
        for (size_t i = 0; i < xs.size(); ++i) {
            if (i + 1 == xs.size() || xs[i + 1] != xs[i] + 1) {
                runs.emplace_back(a, xs[i]);
                if (i + 1 < xs.size()) {
                    a = xs[i + 1];
                }
            }
        }
        for (const auto& [x0, x1] : runs) {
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
    }
    return int64_t(boxes.size());
}

namespace {
const Layout& need(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                   std::optional<Layout>& keep) {
    keep = layout(geo, Nt, pcn, w_tb, segs, place, corner);
    if (!keep) {
        throw std::invalid_argument("cost1d: the placement does not fit");
    }
    return *keep;
}
std::vector<Core> others_of(const Layout& lay) {
    std::vector<Core> o;
    for (const auto& c : lay.holder) {
        if (c != lay.snd) {
            o.push_back(c);
        }
    }
    return o;
}
}  // namespace

int64_t kernel_ranges(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    std::optional<Layout> keep;
    const auto& lay = need(geo, Nt, pcn, w_tb, segs, place, corner, keep);
    return 1 + 2 * n_rects(lay.holder) + n_rects(others_of(lay));
}

std::pair<int64_t, int64_t> dispatch_rects(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    std::optional<Layout> keep;
    const auto& lay = need(geo, Nt, pcn, w_tb, segs, place, corner, keep);
    // kernel groups: 1 + the rectangles of the cores other than the sender; config destinations: one more
    const int64_t n_kg = 1 + n_rects(others_of(lay));
    return {n_kg + 1, n_kg};
}

std::optional<dispatch::Terms> dispatch_terms(const Cfg& cfg, int64_t Nt, int64_t w_tb, const Segs& segs, double f) {
    if (!cfg.geo) {
        return std::nullopt;  // tt_cfg: tt-metal's own program
    }
    if (cfg.ded) {  // FAB: the dedicated sender core (its two kernels) + the slices' rectangles, all receivers
        std::optional<Layout> keep;
        const auto& lay = need(*cfg.geo, Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner, keep);
        const int64_t n_kg = 1 + n_rects(lay.holder);
        return dispatch::terms(n_kg + 1, n_kg, f);
    }
    const auto [n_cfg, n_kg] = dispatch_rects(*cfg.geo, Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner);
    return dispatch::terms(n_cfg, n_kg, f);
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
