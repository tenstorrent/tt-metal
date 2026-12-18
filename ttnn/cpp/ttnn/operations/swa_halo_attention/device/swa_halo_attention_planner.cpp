// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

#include <tt_stl/assert.hpp>

#include "kernels/swa_halo_attention_args.hpp"

namespace ttnn::operations::swa_halo_attention::planner {

namespace {

using ::swa_halo_attention::HALO_ROWS;
using ::swa_halo_attention::HEADS_PER_CORE;

// Python floor division of signed integers (b > 0).
int64_t planner_floor_div(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

uint32_t planner_num_streams(const PlanInputs& in) {
    TT_FATAL(in.num_kv_heads >= 1, "swa_halo_attention: num_kv_heads must be >= 1");
    const uint32_t heads_per_group = in.num_q_heads / in.num_kv_heads;
    return in.num_kv_heads * (heads_per_group / HEADS_PER_CORE);
}

// all_cores[i] of the Python: row-major, y outer, x inner.
CoreCoord planner_core_at(const CoreCoord& grid, size_t i) { return CoreCoord(i % grid.x, i / grid.x); }

}  // namespace

int64_t raw_cores_per_stream(const PlanInputs& in) {
    const uint32_t num_streams = planner_num_streams(in);
    TT_FATAL(num_streams >= 1, "swa_halo_attention: no worker streams for {} q heads", in.num_q_heads);
    const auto all_cores = static_cast<int64_t>(in.grid.x * in.grid.y);
    const int64_t n_special = static_cast<int64_t>(in.num_links) + 1;
    return planner_floor_div(all_cores - n_special, static_cast<int64_t>(num_streams));
}

Plan solve_plan(const PlanInputs& in) {
    const int64_t raw = raw_cores_per_stream(in);
    TT_FATAL(raw >= 1, "swa_halo_attention: grid {}x{} too small", in.grid.x, in.grid.y);

    Plan plan;
    TT_FATAL(in.num_q_heads % in.num_kv_heads == 0, "swa_halo_attention: num_q_heads not a multiple of num_kv_heads");
    plan.heads_per_group = in.num_q_heads / in.num_kv_heads;
    TT_FATAL(plan.heads_per_group % HEADS_PER_CORE == 0, "swa_halo_attention: heads per group not a multiple of 4");
    plan.halves = plan.heads_per_group / HEADS_PER_CORE;
    TT_FATAL(plan.halves == 2, "swa_halo_attention: band sharing pairs exactly two head halves per kv group");
    plan.num_streams = in.num_kv_heads * plan.halves;
    plan.cores_per_stream = static_cast<uint32_t>(std::min<int64_t>(raw, in.q_rows_t));
    TT_FATAL(plan.cores_per_stream >= 1, "swa_halo_attention: no query tiles to split");
    const uint32_t cps = plan.cores_per_stream;

    const size_t total = static_cast<size_t>(in.grid.x) * in.grid.y;
    plan.ring_core = planner_core_at(in.grid, total - in.num_links - 1);
    plan.fabric_cores.reserve(in.num_links);
    for (size_t i = total - in.num_links; i < total; ++i) {
        plan.fabric_cores.push_back(planner_core_at(in.grid, i));
    }

    // _split_bands: the LAST q_rows_t % cps cores get one more tile.
    const uint32_t base = in.q_rows_t / cps;
    const uint32_t extra = in.q_rows_t % cps;
    std::vector<std::pair<uint32_t, uint32_t>> bands;
    bands.reserve(cps);
    uint32_t t = 0;
    for (uint32_t i = 0; i < cps; ++i) {
        const uint32_t n = base + (i >= cps - extra ? 1u : 0u);
        bands.emplace_back(t, n);
        t += n;
        plan.band_max = std::max(plan.band_max, n);
    }
    plan.r_max = plan.band_max + (2 * HALO_ROWS);

    plan.workers.reserve(static_cast<size_t>(plan.num_streams) * cps);
    for (uint32_t s = 0; s < plan.num_streams; ++s) {
        for (uint32_t i = 0; i < cps; ++i) {
            const auto [qt0, n] = bands[i];
            if (n == 0) {
                continue;
            }
            Worker w;
            w.core = planner_core_at(in.grid, (static_cast<size_t>(s) * cps) + i);
            w.stream = s;
            w.qt0 = qt0;
            w.band = n;
            w.partner = planner_core_at(in.grid, (static_cast<size_t>(s ^ 1u) * cps) + i);
            w.is_leader = s % plan.halves == 0;
            w.kv_group = s / plan.halves;
            w.head0 = (w.kv_group * plan.heads_per_group) + ((s % plan.halves) * HEADS_PER_CORE);
            w.defer_wait = 0;
            plan.workers.push_back(std::move(w));
        }
    }

    // First-window deferral, per kv group.
    for (uint32_t gi = 0; gi < in.num_kv_heads; ++gi) {
        uint32_t nmax = 0;
        bool any = false;
        for (const auto& w : plan.workers) {
            if (w.kv_group == gi) {
                nmax = std::max(nmax, w.band);
                any = true;
            }
        }
        if (!any) {
            continue;
        }
        std::vector<CoreCoord> short_cores;
        uint32_t long_leaders = 0;
        for (const auto& w : plan.workers) {
            if (w.kv_group != gi) {
                continue;
            }
            if (w.band < nmax) {
                short_cores.push_back(w.core);
            } else if (w.is_leader) {
                ++long_leaders;
            }
        }
        for (auto& w : plan.workers) {
            if (w.kv_group != gi) {
                continue;
            }
            if (w.band < nmax) {
                w.defer_wait = long_leaders;
            } else if (w.is_leader) {
                w.defer_targets = short_cores;
            }
        }
    }
    return plan;
}

}  // namespace ttnn::operations::swa_halo_attention::planner
