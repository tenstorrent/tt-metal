// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The C++ form of the Python planners of matmul_reduce_scatter (matmul_reduce_scatter_program_descriptor.py: make_plan
// and its helpers; strip_descriptor.py: plan). Every branch and every formula follows the Python. The measurement-only
// environment knobs of the Python (MRS_LINE_ORDER, MRS_FULLPKT*, MRS_BAL_CUT_ANY, MRS_PUR_PAIR, MRS_PP_*,
// MRS_PSR_PLACE) are collapsed to the values the op runs with.

#include "matmul_reduce_scatter_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt_stl/indestructible.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd/soc_arch_descriptor.hpp>
#include <tt-umd/types/arch.hpp>

#include "ttnn/cluster.hpp"

#include "kernels/matmul_reduce_scatter_args.hpp"

namespace ttnn::operations::matmul_reduce_scatter::planner {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::DataType;
using tt::tt_metal::MathFidelity;

constexpr int kTile = static_cast<int>(tt::constants::TILE_WIDTH);
int bf16_tile_bytes() { return static_cast<int>(tt::tt_metal::tile_size(DataType::BFLOAT16)); }
int fp32_tile_bytes() { return static_cast<int>(tt::tt_metal::tile_size(DataType::FLOAT32)); }

// ---------------------------------------------------------------- blocking-model knobs (the Python's design defaults)
constexpr int D_STREAM = 2;
constexpr int STAGGER_MIN_CHUNKS = 2;
constexpr double FEED_READ_BPS = 30e9;
constexpr double FEED_MCAST_BPS = 55e9;
constexpr int D_STREAM_MAX = 3;
constexpr int P4F_POLICY = 1;
constexpr int REREAD_POLICY = 1;
constexpr int KB_RULE = 1;
constexpr int HANDOFF_MIN_CYC = 1536;
constexpr int COL_SB = 1;
constexpr int KB_RES0 = 1;
constexpr int FOLD = 0;
constexpr int FOLD_RULE = 1;
constexpr double FOLD_GAIN = 0.95;
constexpr double FULLPKT_GAIN = 1.3;
constexpr int P4F_DEPTH = 3;
constexpr int D_SHARED = 2;
constexpr int D_FIN = 2;
constexpr int D_LAND = 2;
constexpr int MS_SENDERS = 2;
constexpr int MS_MAX = 3;
constexpr int FEED_AHEAD = 0;
constexpr int FINISH_LAG = 2;
constexpr int FINISH_LAG_MIN_CHUNKS = 2;
constexpr int FINISH_LAG_MIN_KBLOCKS = 3;
constexpr int DEST_RES = 2;
constexpr int DEST_RES_MAX_P = 8;
constexpr int FINISH_LAG_MAX_KBLOCKS_RES = 3;
constexpr double HALF_SYNC_MAX_UNPACK = 1.3;
constexpr int SB_SPLIT = 1;
constexpr int PUSH_ORDER = 2;
constexpr int PUSH_ASYNC = 1;
constexpr int PUSH_DEPTH = 0;
constexpr int PORT_BATCH = 4;
constexpr int64_t LAND_BUDGET = 256 * 1024;
constexpr int64_t L1_HEADROOM = 64 * 1024;
constexpr int MAX_MATMUL_CORES = 110;
constexpr int KB_MAX = 32;
constexpr std::array<int, 5> CHUNK_CANDIDATES = {1, 2, 3, 4, 7};
constexpr double AICLK_HZ = 1.35e9;
constexpr double FEED_STEP_S = 1.4e-6;
constexpr double FIXED_HOP_S = 2e-6;
constexpr double LINK_PEAK_BPS = 48.5e9;
constexpr double PORT_PACKET_OVERHEAD_S = 165e-9;
constexpr double STREAM_DRAM_BPS = 300e9;
constexpr double TWO_LINK_EFFICIENCY = 0.85;
constexpr double PORT_PKT_FLOOR_S = 0.4e-6;
constexpr int BAL = 2;
constexpr int VW = 1;
constexpr int NARROW = 1;
constexpr int REGION_OUTER = 1;
constexpr int RO_REGIONS = 2;
constexpr int FS = 2;
constexpr int FS_R_N = 1;
constexpr int FS_R_D = 3;
constexpr int FF = 1;
constexpr double FF_ROUND_ROW_S = 2 * FEED_STEP_S;
constexpr double FF_ROUND_COL_S = 1.25 * FEED_STEP_S;
constexpr double FF_INFLIGHT_B = 104 * 1024;
constexpr int FF_ON_SD1 = 0;
constexpr int FPM = 1;
constexpr double FPM_FILL_BPS_SD1 = 185e9;
constexpr double FPM_FILL_BPS_SD2 = 255e9;
constexpr double FPM_FIRST_BPS = 245e9;
constexpr double FPM_PACK_S = 0.06e-6;

constexpr int EAST = 0;
constexpr int WEST = 1;
constexpr int ACT_STORE = static_cast<int>(::matmul_reduce_scatter::piece_word::ACT_STORE);

int pymod(int a, int b) {
    const int r = a % b;
    return r < 0 ? r + b : r;
}
int cdiv(int a, int b) { return (a + b - 1) / b; }

std::pair<int, int> split(int n, int k, int i) {
    TT_FATAL(k > 0, "matmul_reduce_scatter: split of {} into {} parts", n, k);
    const int base = n / k;
    const int rem = n % k;
    return {(i * base) + std::min(i, rem), base + (i < rem ? 1 : 0)};
}

int cycles_per_tile(MathFidelity f) {
    switch (f) {
        case MathFidelity::LoFi: return 16;
        case MathFidelity::HiFi2: return 32;
        case MathFidelity::HiFi3: return 48;
        default: return 64;  // HiFi4 and anything else
    }
}

// `overrides.get(k) or default` (a 0 takes the default too)
int or_default(const std::optional<int32_t>& v, int def) { return (v.has_value() && *v != 0) ? *v : def; }

using Groups = std::vector<std::vector<std::pair<uint32_t, uint32_t>>>;

Groups build_groups(uint32_t rows, uint32_t cols, uint32_t cluster_axis) {
    Groups g;
    if (cluster_axis == 0) {
        for (uint32_t c = 0; c < cols; ++c) {
            auto& grp = g.emplace_back();
            for (uint32_t r = 0; r < rows; ++r) {
                grp.emplace_back(r, c);
            }
        }
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            auto& grp = g.emplace_back();
            for (uint32_t c = 0; c < cols; ++c) {
                grp.emplace_back(r, c);
            }
        }
    }
    return g;
}

// ==================================================================================================== geometry
struct Geo {
    int blk_rows = 0, blk_cols = 0;
    std::array<Half, 2> halves;
    int chunks_m = 1, chunks_n = 1, CM = 1, CN = 1, P = 1;
    bool stack_y = false, stream_rows = false;
    int region_outer = 0, res_regions = 1;
};

using Rect = std::array<int, 4>;  // x0, y0, w, h

Half make_half(int r0, int nr, int c0, int nc) {
    Half h;
    h.r0 = r0;
    h.nr = nr;
    h.c0 = c0;
    h.nc = nc;
    return h;
}

std::array<Half, 2> block_halves(int blk_rows, int blk_cols) {
    if (blk_cols >= blk_rows) {
        const int a = (blk_cols + 1) / 2;
        return {make_half(0, blk_rows, 0, a), make_half(0, blk_rows, a, blk_cols - a)};
    }
    const int a = (blk_rows + 1) / 2;
    return {make_half(0, a, 0, blk_cols), make_half(a, blk_rows - a, 0, blk_cols)};
}

std::pair<Rect, std::vector<CoreCoord>> matmul_rect(int gx, int gy, const std::string& strip) {
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<CoreCoord> cells;
    if (strip == "row") {
        y0 = 1;
        w = gx;
        h = gy - 1;
        for (int x = 0; x < gx; ++x) {
            cells.emplace_back(x, 0);
        }
    } else {
        w = gx - 1;
        h = gy;
        for (int y = 0; y < gy; ++y) {
            cells.emplace_back(gx - 1, y);
        }
    }
    while (w * h > MAX_MATMUL_CORES && w > 2) {
        --w;
    }
    while (w * h > MAX_MATMUL_CORES && h > 1) {
        --h;
    }
    return {Rect{x0, y0, w, h}, cells};
}

std::optional<int> balanced_cut(int blk_cols, std::array<int, 2> widths, int chunks_n, int G) {
    std::optional<std::tuple<int, int, int, int, int>> best;
    for (int a = 1; a < blk_cols; ++a) {
        const int b = blk_cols - a;
        std::optional<std::pair<int, int>> key;
        bool ok = true;
        for (const auto& [n, w] : {std::pair{a, widths[0]}, std::pair{b, widths[1]}}) {
            int mn = 0, cn = 0;
            for (int i = 0; i < chunks_n; ++i) {
                const int sz = split(n, chunks_n, i).second;
                mn = i == 0 ? sz : std::min(mn, sz);
            }
            if (mn < w) {
                ok = false;
                break;
            }
            TT_FATAL(w > 0, "matmul_reduce_scatter: a half of zero core columns");
            for (int i = 0; i < chunks_n; ++i) {
                cn = std::max(cn, cdiv(split(n, chunks_n, i).second, w));
            }
            const int busiest = cdiv(G * n, w);
            key = key ? std::pair{std::max(busiest, key->first), std::max(cn, key->second)} : std::pair{busiest, cn};
        }
        if (!ok || !key) {
            continue;
        }
        const auto cand = std::tuple{key->first, key->second, std::abs(a - b), -a, a};
        if (!best || cand < *best) {
            best = cand;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return std::get<4>(*best);
}

Geo make_geometry_inner(
    int Mt, int Nt, int G, int sd, int chunks_m, int chunks_n, const Rect& rect, bool stack_y, int bal, int ro) {
    Geo g;
    g.blk_rows = sd == -1 ? Mt : Mt / G;
    g.blk_cols = sd == -1 ? Nt / G : Nt;
    auto halves = block_halves(g.blk_rows, g.blk_cols);
    if (ro != 0) {
        const int a = (g.blk_cols + 1) / 2;
        halves = {make_half(0, g.blk_rows, 0, a), make_half(0, g.blk_rows, a, g.blk_cols - a)};
    }
    if (bal >= 2 && sd == -1 && !stack_y && (g.blk_cols >= g.blk_rows || ro != 0)) {
        const int rw = rect[2];
        const auto a = balanced_cut(
            g.blk_cols, {rw / 2, rw - (rw / 2)}, std::max(1, chunks_n), G * (ro != 0 ? std::max(1, chunks_m) : 1));
        if (a.has_value()) {
            halves = {make_half(0, g.blk_rows, 0, *a), make_half(0, g.blk_rows, *a, g.blk_cols - *a)};
        }
    }
    int cm = chunks_m;
    int cn = chunks_n;
    for (const auto& h : halves) {
        if (!h.empty()) {
            cm = std::min<int>(cm, h.nr);
            cn = std::min<int>(cn, h.nc);
        }
    }
    cm = std::max(1, cm);
    cn = std::max(1, cn);
    const int rx0 = rect[0], ry0 = rect[1], rw = rect[2], rh = rect[3];
    const std::array<int, 2> half_w = {rw / 2, rw - (rw / 2)};
    const std::array<int, 2> half_h = {rh / 2, rh - (rh / 2)};
    const bool rows_on_y = sd == -1 || stack_y;
    for (auto& h : halves) {
        h.rows_on_y = rows_on_y;
        if (h.empty()) {
            continue;
        }
        for (int i = 0; i < cm; ++i) {
            const auto [off, sz] = split(static_cast<int>(h.nr), cm, i);
            h.rows.emplace_back(h.r0 + off, sz);
        }
        for (int i = 0; i < cn; ++i) {
            const auto [off, sz] = split(static_cast<int>(h.nc), cn, i);
            h.cols.emplace_back(h.c0 + off, sz);
        }
    }
    for (int idx = 0; idx < 2; ++idx) {
        auto& h = halves[idx];
        if (h.empty()) {
            continue;
        }
        const int avail_x = stack_y ? rw : half_w[idx];
        const int avail_y = stack_y ? half_h[idx] : rh;
        int min_nr = INT32_MAX, min_nc = INT32_MAX;
        for (const auto& r : h.rows) {
            min_nr = std::min<int>(min_nr, r.second);
        }
        for (const auto& c : h.cols) {
            min_nc = std::min<int>(min_nc, c.second);
        }
        if (rows_on_y) {
            h.n_row = std::min(avail_y, min_nr);
            h.n_col = std::min(avail_x, min_nc);
            h.w = h.n_col;
            h.h = h.n_row;
        } else {
            h.n_row = std::min(avail_x, min_nr);
            h.n_col = std::min(avail_y, min_nc);
            h.w = h.n_row;
            h.h = h.n_col;
        }
        TT_FATAL(h.n_row > 0 && h.n_col > 0, "matmul_reduce_scatter: a half of the owner block gets no cores");
    }
    halves[0].x0 = rx0;
    halves[0].y0 = ry0;
    if (stack_y) {
        halves[1].x0 = rx0;
        halves[1].y0 = ry0 + (halves[0].empty() ? 0 : halves[0].h);
    } else {
        halves[1].x0 = rx0 + (halves[0].empty() ? 0 : halves[0].w);
        halves[1].y0 = ry0;
    }
    int CM = 0, CN = 0;
    for (const auto& h : halves) {
        if (h.empty()) {
            continue;
        }
        for (const auto& r : h.rows) {
            CM = std::max(CM, cdiv(r.second, h.n_row));
        }
        for (const auto& c : h.cols) {
            CN = std::max(CN, cdiv(c.second, h.n_col));
        }
    }
    g.halves = halves;
    g.chunks_m = cm;
    g.chunks_n = cn;
    g.CM = CM == 0 ? 1 : CM;
    g.CN = CN == 0 ? 1 : CN;
    g.P = g.CM * g.CN;
    g.stack_y = stack_y;
    g.stream_rows = sd == -2 && stack_y;
    g.region_outer = ro != 0 ? 1 : 0;
    g.res_regions = ro != 0 ? 1 : (sd == -1 ? cm : cn);
    return g;
}

Geo make_geometry(
    int Mt,
    int Nt,
    int G,
    int sd,
    int chunks_m,
    int chunks_n,
    const Rect& rect,
    bool stack_y,
    int bal = 0,
    int ro = 0) {
    if (sd == -1 && stack_y) {
        // only halves cut along the block's rows can stack (see the Python)
        std::vector<Half> hv;
        for (const auto& h : block_halves(Mt, Nt / G)) {
            if (!h.empty()) {
                hv.push_back(h);
            }
        }
        if (hv.size() == 2 && hv[0].r0 == hv[1].r0) {
            stack_y = false;
        }
    }
    return make_geometry_inner(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack_y, bal, sd == -1 ? ro : 0);
}

// The fewest cores per half that keep every chunk's largest core block: a chunk of n tiles over k cores loads the
// busiest one with ceil(n / k), which often stays the same for a smaller k (12 tiles: 2 on 10 cores and on 6).
Geo trim_grid(Geo g) {
    auto fewest = [](const std::vector<std::pair<uint32_t, uint32_t>>& chunks, uint32_t cores) {
        for (uint32_t k = 1; k < cores; ++k) {
            const bool same = std::all_of(chunks.begin(), chunks.end(), [&](const auto& c) {
                return (c.second + k - 1) / k == (c.second + cores - 1) / cores;
            });
            if (same) {
                return k;
            }
        }
        return cores;
    };
    for (auto& h : g.halves) {
        if (h.empty()) {
            continue;
        }
        h.n_row = fewest(h.rows, h.n_row);
        h.n_col = fewest(h.cols, h.n_col);
        h.w = h.rows_on_y ? h.n_col : h.n_row;
        h.h = h.rows_on_y ? h.n_row : h.n_col;
    }
    if (!g.halves[0].empty()) {  // half 1 stays next to half 0
        if (g.stack_y) {
            g.halves[1].y0 = g.halves[0].y0 + g.halves[0].h;
        } else {
            g.halves[1].x0 = g.halves[0].x0 + g.halves[0].w;
        }
    }
    return g;
}

std::vector<const Half*> live_halves(const Geo& g) {
    std::vector<const Half*> out;
    for (const auto& h : g.halves) {
        if (!h.empty()) {
            out.push_back(&h);
        }
    }
    return out;
}

double packet_rate(int pkt_tiles) {
    const double b = static_cast<double>(bf16_tile_bytes()) * pkt_tiles;
    return b / (PORT_PACKET_OVERHEAD_S + b / LINK_PEAK_BPS) * TWO_LINK_EFFICIENCY;
}

int largest_kb(int Kt, int cap = KB_MAX) {
    int best = 1;
    for (int d = 1; d <= std::min(Kt, cap); ++d) {
        if (Kt % d == 0) {
            best = d;
        }
    }
    return best;
}

int packet_tiles(int max_pkt, int P) { return std::max(1, std::min(max_pkt, P)); }

std::pair<int, int> chunk_rule(
    int Mt,
    int Kt,
    int Nt,
    int G,
    int sd,
    const Rect& rect,
    int L,
    MathFidelity fidelity,
    int max_pkt,
    int t_stream,
    bool stack_y,
    int bal) {
    const int blk_rows = sd == -1 ? Mt : Mt / G;
    const int blk_cols = sd == -1 ? Nt / G : Nt;
    const Half h0b = block_halves(blk_rows, blk_cols)[0];
    const bool along_rows = h0b.nr > h0b.nc;
    const int cyc = cycles_per_tile(fidelity);
    const int nkb = Kt / largest_kb(Kt);
    const bool along_shared = sd == -1 ? along_rows : !along_rows;
    struct Cand {
        int C;
        double est;
        int p_min;
    };
    std::vector<Cand> cands;
    std::vector<int> candidates =
        along_shared ? std::vector<int>{1} : std::vector<int>(CHUNK_CANDIDATES.begin(), CHUNK_CANDIDATES.end());
    for (const int C : candidates) {
        if (C > static_cast<int>(along_rows ? h0b.nr : h0b.nc)) {
            continue;
        }
        const Geo geo = make_geometry(Mt, Nt, G, sd, along_rows ? C : 1, along_rows ? 1 : C, rect, stack_y, bal);
        const Half& h = geo.halves[0];
        std::vector<std::pair<int, int>> pieces;
        for (const auto& r : h.rows) {
            for (const auto& c : h.cols) {
                pieces.emplace_back(r.second, c.second);
            }
        }
        int p_min = INT32_MAX;
        double step = 0;
        for (const auto& [nr, nc] : pieces) {
            p_min = std::min(p_min, static_cast<int>((nr / h.n_row) * (nc / h.n_col)));
            const int p_core = cdiv(nr, h.n_row) * cdiv(nc, h.n_col);
            const int st = 2 * Kt * (sd == -1 ? nc : nr);
            step += std::max(
                {static_cast<double>(p_core) * Kt * cyc / AICLK_HZ,
                 nkb * FEED_STEP_S,
                 static_cast<double>(st) * t_stream / STREAM_DRAM_BPS});
        }
        const int pkt = std::max(1, std::min(max_pkt, geo.P));
        const double rate = L * packet_rate(pkt);
        const double piece_bytes =
            static_cast<double>(h.nr) * h.nc * bf16_tile_bytes() / static_cast<double>(pieces.size());
        const double hop = piece_bytes / rate + FIXED_HOP_S;
        const double block_bytes = static_cast<double>(blk_rows) * blk_cols * bf16_tile_bytes();
        const double est =
            std::max((G * step) + ((G - 1) * std::max(0.0, hop - step)) + hop, (G - 1) * block_bytes / 2 / rate);
        cands.push_back({C, est, p_min});
    }
    TT_FATAL(!cands.empty(), "matmul_reduce_scatter: no chunk count fits the owner block");
    std::vector<Cand> keep;
    for (const auto& c : cands) {
        if (c.p_min >= 2) {
            keep.push_back(c);
        }
    }
    if (keep.empty()) {
        keep = cands;
    }
    double best = keep[0].est;
    for (const auto& c : keep) {
        best = std::min(best, c.est);
    }
    int C = -1;
    for (const auto& c : keep) {
        if (c.C == 2 && c.est <= best * 1.03) {
            C = 2;
            break;
        }
    }
    if (C < 0) {
        const Cand* m = keep.data();
        for (const auto& c : keep) {
            if (c.est < m->est) {
                m = &c;
            }
        }
        C = m->C;
    }
    return along_rows ? std::pair{C, 1} : std::pair{1, C};
}

std::pair<double, int> stack_estimate(
    int Mt,
    int Kt,
    int Nt,
    int G,
    int sd,
    const Rect& rect,
    int L,
    MathFidelity fidelity,
    int max_pkt,
    bool ring,
    bool stack_y,
    int cm,
    int cn) {
    const Geo geo = make_geometry(Mt, Nt, G, sd, cm, cn, rect, stack_y);
    const int cyc = cycles_per_tile(fidelity);
    const int nkb = Kt / largest_kb(Kt);
    const int pkt = packet_tiles(max_pkt, geo.P);
    const auto live = live_halves(geo);
    double step = 0, hop = 0;
    for (size_t ci = 0; ci < live[0]->rows.size(); ++ci) {
        for (size_t cj = 0; cj < live[0]->cols.size(); ++cj) {
            int p_core = 0, n_core = 0;
            for (const Half* h : live) {
                p_core = std::max(p_core, cdiv(h->rows[ci].second, h->n_row) * cdiv(h->cols[cj].second, h->n_col));
                n_core = std::max(n_core, static_cast<int>(h->n_row * h->n_col));
            }
            step += std::max(static_cast<double>(p_core) * Kt * cyc / AICLK_HZ, nkb * FEED_STEP_S);
            n_core *= ring ? 1 : static_cast<int>(live.size());
            hop = std::max(hop, (cdiv(n_core, L) * cdiv(p_core, pkt) * PORT_PKT_FLOOR_S) + FIXED_HOP_S);
        }
    }
    return {(G * step) + ((G - 1) * std::max(0.0, hop - step)) + hop, geo.P};
}

int64_t l1_footprint(
    const Geo& geo,
    int sd,
    int Kt,
    int kb,
    int res_kt,
    int t_a,
    int t_w,
    int land_pages,
    int max_pkt,
    int port_batch,
    int finish_lag,
    int d_stream,
    int d_shared,
    int d_fin) {
    const int64_t CM = geo.CM, CN = geo.CN, P = geo.P;
    const int64_t shared_win = sd == -1 ? CM * kb : CN * kb;
    const int64_t stream_win = sd == -1 ? CN * kb : CM * kb;
    const int64_t t_sh = sd == -1 ? t_a : t_w;
    const int64_t t_st = sd == -1 ? t_w : t_a;
    const int64_t shared_cross = sd == -1 ? CM : CN;
    int64_t f = geo.res_regions * shared_cross * res_kt * t_sh;
    f += res_kt < Kt ? d_shared * shared_win * t_sh : 0;
    f += d_stream * stream_win * t_st;
    f += (finish_lag + 1) * P * fp32_tile_bytes();
    f = std::max<int64_t>(f, 2LL * port_batch * packet_tiles(max_pkt, geo.P) * bf16_tile_bytes());
    f += static_cast<int64_t>(land_pages) * bf16_tile_bytes();
    f += d_fin * P * bf16_tile_bytes();
    return f;
}

std::pair<int, int> subblock(int CM, int CN, int limit) {
    std::pair<int, int> best{1, 1};
    for (int h = 1; h <= CM; ++h) {
        if (CM % h != 0) {
            continue;
        }
        for (int w = 1; w <= CN; ++w) {
            if (CN % w != 0 || h * w > limit) {
                continue;
            }
            if (h * w > best.first * best.second || (h * w == best.first * best.second && w > best.second)) {
                best = {h, w};
            }
        }
    }
    return best;
}

bool half_sync_ok(int CM, int CN, MathFidelity fidelity) {
    const auto [h, w] = subblock(CM, CN, 4);
    return static_cast<double>(h + w) / (h * w) * 32 / cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK;
}

int unpacks(int h, int w) { return w >= h ? h * (1 + w) : w * (1 + h); }

struct SplitSb {
    double ratio;
    int h0, w0, rh, rw;
};

SplitSb split_subblocks(int CM, int CN, int limit = 4) {
    std::optional<std::tuple<double, int, int, int, int, int>> best;
    for (int h0 = 1; h0 <= CM; ++h0) {
        if (CM % h0 != 0) {
            continue;
        }
        for (int w0 = 1; w0 <= std::min(CN, limit / h0); ++w0) {
            const int main_w = CN / w0 * w0;
            const int rw = CN - main_w;
            int n_sb = CM / h0 * (main_w / w0);
            int unp = n_sb * unpacks(h0, w0);
            int rh = 1;
            if (rw != 0) {
                for (int h = 1; h <= CM; ++h) {
                    if (CM % h == 0 && h * rw <= limit) {
                        rh = h;
                    }
                }
                n_sb += CM / rh;
                unp += CM / rh * unpacks(rh, rw);
            }
            const auto cand = std::tuple{static_cast<double>(unp) / (CM * CN), n_sb, h0, w0, rh, rw};
            if (!best ||
                std::pair{std::get<0>(cand), std::get<1>(cand)} < std::pair{std::get<0>(*best), std::get<1>(*best)}) {
                best = cand;
            }
        }
    }
    return {std::get<0>(*best), std::get<2>(*best), std::get<3>(*best), std::get<4>(*best), std::get<5>(*best)};
}

// ==================================================================================================== schedules
struct SPiece {
    int o = 0, cm = 0, cn = 0, act = 0, rot = 0, fill = 0;
    std::vector<int> arr;
    std::vector<Arrival> arrs;
};
using Sched = std::vector<std::array<std::vector<SPiece>, 2>>;
using Order = std::vector<std::pair<int, int>>;

Order chunk_order(const Geo& geo, int sd) {
    Order o;
    if (sd == -1) {
        for (int n = 0; n < geo.chunks_n; ++n) {
            for (int m = 0; m < geo.chunks_m; ++m) {
                o.emplace_back(m, n);
            }
        }
    } else {
        for (int m = 0; m < geo.chunks_m; ++m) {
            for (int n = 0; n < geo.chunks_n; ++n) {
                o.emplace_back(m, n);
            }
        }
    }
    return o;
}

std::vector<SPiece> ring_schedule(int p, int G, int d, const Order& order) {
    const int sign = d == EAST ? 1 : -1;
    std::vector<SPiece> out;
    for (int t = 0; t < G; ++t) {
        const int o = pymod(p - (sign * (1 + t)), G);
        for (const auto& [cm, cn] : order) {
            SPiece pc;
            pc.o = o;
            pc.cm = cm;
            pc.cn = cn;
            if (t != 0) {
                pc.arr = {d};
            }
            pc.act = t < G - 1 ? d : ACT_STORE;
            out.push_back(pc);
        }
    }
    return out;
}

// LINE_ORDER "dir": every block of one direction first
std::vector<SPiece> line_schedule(int p, int G, const Order& order) {
    std::vector<SPiece> east, west, blocks;
    for (int o = G - 1; o > p; --o) {
        SPiece b;
        b.o = o;
        if (p > 0) {
            b.arr = {EAST};
        }
        b.act = EAST;
        east.push_back(b);
    }
    for (int o = 0; o < p; ++o) {
        SPiece b;
        b.o = o;
        if (p < G - 1) {
            b.arr = {WEST};
        }
        b.act = WEST;
        west.push_back(b);
    }
    SPiece owner;
    owner.o = p;
    if (p > 0) {
        owner.arr.push_back(EAST);
    }
    if (p < G - 1) {
        owner.arr.push_back(WEST);
    }
    owner.act = ACT_STORE;
    const bool east_first = p <= G - 1 - p;
    for (const auto& b : east_first ? east : west) {
        blocks.push_back(b);
    }
    for (const auto& b : east_first ? west : east) {
        blocks.push_back(b);
    }
    blocks.push_back(owner);
    std::vector<SPiece> out;
    for (const auto& b : blocks) {
        for (const auto& [cm, cn] : order) {
            SPiece pc = b;
            pc.cm = cm;
            pc.cn = cn;
            out.push_back(pc);
        }
    }
    return out;
}

Sched schedules(int G, bool ring, const Order& order, bool region_outer) {
    std::vector<Order> parts;
    if (region_outer) {
        std::set<int> regions;
        for (const auto& [cm, cn] : order) {
            regions.insert(cm);
        }
        for (const int r : regions) {
            Order part;
            for (const auto& [cm, cn] : order) {
                if (cm == r) {
                    part.emplace_back(cm, cn);
                }
            }
            parts.push_back(part);
        }
    } else {
        parts.push_back(order);
    }
    Sched out(G);
    for (int p = 0; p < G; ++p) {
        if (ring) {
            for (const int d : {EAST, WEST}) {
                for (const auto& part : parts) {
                    for (auto& pc : ring_schedule(p, G, d, part)) {
                        out[p][d].push_back(pc);
                    }
                }
            }
        } else {
            for (const auto& part : parts) {
                for (auto& pc : line_schedule(p, G, part)) {
                    out[p][0].push_back(pc);
                }
            }
            out[p][1] = out[p][0];
        }
    }
    for (int p = 0; p < G; ++p) {
        for (int h = 0; h < 2; ++h) {
            std::array<uint32_t, 2> k{0, 0};
            uint32_t slot = 0;
            for (auto& pc : out[p][h]) {
                pc.arrs.clear();
                for (const int d : pc.arr) {
                    k[d] += 1;
                    pc.arrs.push_back(Arrival{.d = static_cast<uint32_t>(d), .thr = k[d], .slot = slot});
                    ++slot;
                }
            }
        }
    }
    return out;
}

int land_slots(int G, bool ring, int C) {
    Order order;
    for (int c = 0; c < C; ++c) {
        order.emplace_back(0, c);
    }
    if (ring) {
        return (G - 1) * C;
    }
    int most = 0;
    for (int p = 0; p < G; ++p) {
        int n = 0;
        for (const auto& pc : line_schedule(p, G, order)) {
            n += static_cast<int>(pc.arr.size());
        }
        most = std::max(most, n);
    }
    return most;
}

using RotMap = std::map<std::array<int, 4>, int>;

RotMap rotations(const Geo& geo, int G, const Order& order) {
    RotMap rot;
    for (int hidx = 0; hidx < 2; ++hidx) {
        const Half& h = geo.halves[hidx];
        if (h.empty()) {
            continue;
        }
        int acc = 0;
        for (int o = 0; o < G; ++o) {
            for (const auto& [cm, cn] : order) {
                rot[{hidx, o, cm, cn}] = acc % static_cast<int>(h.n_col);
                acc += static_cast<int>(h.cols[cn].second % h.n_col);
            }
        }
    }
    return rot;
}

int rot_of(const RotMap& rot, int h, int o, int cm, int cn) {
    const auto it = rot.find({h, o, cm, cn});
    return it == rot.end() ? 0 : it->second;
}

int geo_busiest(const Geo& geo, int G, int sd, int bal) {
    const Order order = chunk_order(geo, sd);
    const RotMap rot = bal != 0 ? rotations(geo, G, order) : RotMap{};
    int out = 0;
    for (int hidx = 0; hidx < 2; ++hidx) {
        const Half& h = geo.halves[hidx];
        if (h.empty()) {
            continue;
        }
        const int n_row = static_cast<int>(h.n_row), n_col = static_cast<int>(h.n_col);
        for (int i_r = 0; i_r < n_row; ++i_r) {
            for (int i_c = 0; i_c < n_col; ++i_c) {
                int t = 0;
                for (int o = 0; o < G; ++o) {
                    for (const auto& [cm, cn] : order) {
                        const int vm = split(static_cast<int>(h.rows[cm].second), n_row, i_r).second;
                        const int v = (i_c + n_col - rot_of(rot, hidx, o, cm, cn)) % n_col;
                        const int vn = split(static_cast<int>(h.cols[cn].second), n_col, v).second;
                        t += vm * vn;
                    }
                }
                out = std::max(out, t);
            }
        }
    }
    return out;
}

double bal_estimate(const Geo& geo, int G, int sd, int bal, int Kt, MathFidelity fidelity, int L, int max_pkt) {
    const double t_mm = static_cast<double>(geo_busiest(geo, G, sd, bal)) * Kt * cycles_per_tile(fidelity) / AICLK_HZ;
    int64_t most = 0;
    for (const Half* h : live_halves(geo)) {
        most = std::max<int64_t>(most, static_cast<int64_t>(h->nr) * h->nc);
    }
    const double half_bytes = static_cast<double>(most) * bf16_tile_bytes();
    const double rate = L * packet_rate(packet_tiles(max_pkt, geo.P));
    return std::max(t_mm, (G - 1) * half_bytes / rate);
}

bool uniform_kblock(const Geo& geo, MathFidelity fidelity, bool half_ok, const PlanOverrides& ov);

// ==================================================================================================== the L1 solve
struct Sol {
    Geo geo;
    int kb = 1, nkb = 1, res_kt = 0;
    bool land_dram = false;
    int n_land_slots = 0, pkt_tiles = 1, sb_h = 1, sb_w = 1, port_batch = PORT_BATCH;
    int64_t footprint = 0;
    int d_land = D_LAND, d_shared = D_SHARED, d_fin = D_FIN;
    std::optional<int> d_stream_forced;
};

struct Ctx {
    int Mt = 0, Kt = 0, Nt = 0, G = 0, sd = -2, L = 0, max_pkt = 1, t_a = 0, t_w = 0;
    bool ring = false;
    Rect rect{};
    MathFidelity fidelity{};
    int64_t budget = 0;
};

std::optional<Sol> solve_plan(const Ctx& c, const PlanOverrides& ov, int finish_lag, int bal, int ro) {
    const int Mt = c.Mt, Kt = c.Kt, Nt = c.Nt, G = c.G, sd = c.sd;
    const int t_stream = sd == -1 ? c.t_w : c.t_a;
    auto chunks_of = [&](bool stack_y) -> std::pair<int, int> {
        if (ov.chunks.has_value()) {
            const int blk_rows = sd == -1 ? Mt : Mt / G;
            const int blk_cols = sd == -1 ? Nt / G : Nt;
            const Half h0 = block_halves(blk_rows, blk_cols)[0];
            return h0.nr > h0.nc ? std::pair{*ov.chunks, 1} : std::pair{1, *ov.chunks};
        }
        return chunk_rule(Mt, Kt, Nt, G, sd, c.rect, c.L, c.fidelity, c.max_pkt, t_stream, stack_y, bal);
    };
    bool stack_y = false;
    int cm = 1, cn = 1;
    if (ro != 0) {
        cm = ro;
        cn = 1;
    } else {
        if (ov.sd2_stack.has_value() && !ov.sd2_stack->empty()) {
            stack_y = *ov.sd2_stack == "y";
        } else if (sd == -2) {
            // choose_stack: "y" where it lowers both P and the per-packet ring estimate
            const auto [xm, xn] = chunks_of(false);
            const auto [ym, yn] = chunks_of(true);
            const auto ex =
                stack_estimate(Mt, Kt, Nt, G, sd, c.rect, c.L, c.fidelity, c.max_pkt, c.ring, false, xm, xn);
            const auto ey = stack_estimate(Mt, Kt, Nt, G, sd, c.rect, c.L, c.fidelity, c.max_pkt, c.ring, true, ym, yn);
            stack_y = ey.second < ex.second && ey.first < ex.first;
        }
        std::tie(cm, cn) = chunks_of(stack_y);
    }
    Geo geo;
    int land_pages = 0, n_slots = 0, d_land = 0, d_stream_f = 0, d_shared = 0, d_fin = 0, port_batch = 0;
    bool land_dram = false;
    std::pair<int, int> chosen{0, 0};
    auto fp = [&](int kb, int res) {
        return l1_footprint(
            geo,
            sd,
            Kt,
            kb,
            res,
            c.t_a,
            c.t_w,
            land_pages,
            c.max_pkt,
            port_batch,
            finish_lag,
            d_stream_f,
            d_shared,
            d_fin);
    };
    while (true) {
        geo = make_geometry(Mt, Nt, G, sd, cm, cn, c.rect, stack_y, bal, ro);
        const int C = geo.chunks_m * geo.chunks_n;
        const int P = geo.P;
        n_slots = land_slots(G, c.ring, C);
        std::string land;
        if (ov.landing.has_value() && !ov.landing->empty()) {
            land = *ov.landing;
        } else {
            land = static_cast<int64_t>(n_slots) * P * bf16_tile_bytes() <= LAND_BUDGET ? "l1" : "dram";
        }
        land_dram = land == "dram";
        d_land = or_default(ov.d_land, D_LAND);
        d_stream_f = or_default(ov.d_stream, D_STREAM);
        d_shared = or_default(ov.d_shared, D_SHARED);
        d_fin = or_default(ov.d_fin, D_FIN);
        land_pages = land_dram ? d_land * P : n_slots * P;
        std::vector<int> divisors;
        for (int d = std::min(Kt, KB_MAX); d >= 1; --d) {
            if (Kt % d == 0) {
                divisors.push_back(d);
            }
        }
        if (ov.kb.has_value()) {
            TT_FATAL(*ov.kb > 0, "matmul_reduce_scatter: kb override {} must be positive", *ov.kb);
            divisors = {*ov.kb};
        }
        const int cyc = cycles_per_tile(c.fidelity);
        const int kb_min_bound = static_cast<int>(std::ceil(2 * FEED_STEP_S * AICLK_HZ / std::max(1, P * cyc)));
        int kb_min = divisors[0];
        for (const int d : std::ranges::reverse_view(divisors)) {
            if (d >= kb_min_bound) {
                kb_min = d;
                break;
            }
        }
        port_batch = or_default(ov.port_batch, PORT_BATCH);
        std::optional<std::pair<int, int>> pick;
        if (!ov.res_kt.has_value()) {
            for (const int kb : divisors) {
                if (kb < kb_min && kb != divisors[0]) {
                    break;
                }
                if (fp(kb, Kt) <= c.budget) {
                    pick = std::pair{kb, Kt};
                    break;
                }
            }
            if (!pick) {
                const int kb = kb_min;
                int res = 0;
                if (sd == -1) {
                    res = (Kt / kb) * kb;
                    while (res > 0 && fp(kb, res) > c.budget) {
                        res -= kb;
                    }
                }
                if (fp(kb, res) <= c.budget) {
                    pick = std::pair{kb, res};
                }
            }
        } else {
            const int kb = divisors[0];
            int res = std::min(Kt, (*ov.res_kt / kb) * kb);
            if (sd == -2 && res != 0 && res != Kt) {
                res = 0;
            }
            while (res > 0 && fp(kb, res) > c.budget) {
                res -= kb;
            }
            pick = std::pair{kb, res};
        }
        if (pick && fp(pick->first, pick->second) <= c.budget) {
            chosen = *pick;
            break;
        }
        if (ro != 0) {
            return std::nullopt;
        }
        const Half& h0 = geo.halves[0];
        const bool m_room = geo.chunks_m < static_cast<int>(h0.nr);
        const bool n_room = geo.chunks_n < static_cast<int>(h0.nc);
        // the Python's order: m when CM >= CN, else n, else m
        const bool cut_m = m_room && (geo.CM >= geo.CN || !n_room);
        if (cut_m) {
            cm = geo.chunks_m + 1;
        } else if (n_room) {
            cn = geo.chunks_n + 1;
        } else {
            throw std::runtime_error("matmul_reduce_scatter: no blocking fits L1");
        }
    }
    Sol s;
    // Per-core args are sent to every core on every call, so a core that does not lower the busiest one only costs host
    // time. Rows only: scatter on N rotates its remainder over all grid columns (bal) and uses every one.
    s.geo = sd == -2 && !ov.ncol.has_value() ? trim_grid(geo) : geo;
    s.kb = chosen.first;
    s.nkb = Kt / chosen.first;
    s.res_kt = chosen.second;
    s.land_dram = land_dram;
    s.n_land_slots = n_slots;
    s.pkt_tiles = packet_tiles(c.max_pkt, geo.P);
    std::tie(s.sb_h, s.sb_w) = subblock(geo.CM, geo.CN, 8);
    s.port_batch = port_batch;
    s.footprint = fp(chosen.first, chosen.second);
    s.d_land = d_land;
    s.d_shared = d_shared;
    s.d_fin = d_fin;
    if (ov.d_stream.has_value()) {
        s.d_stream_forced = d_stream_f;
    }
    return s;
}

double dram_bytes(const Sol& sol, int G, int Kt, int sd, int t_a, int t_w) {
    const Geo& geo = sol.geo;
    const double res = sol.res_kt;
    const double t_sh = sd == -1 ? t_a : t_w;
    const double t_st = sd == -1 ? t_w : t_a;
    const int cm = geo.chunks_m, cn = geo.chunks_n;
    const int per_shared = sd == -1 ? cn : cm;
    const int per_stream = sd == -1 ? cm : cn;
    double shared = 0, stream = 0;
    int cores = 0;
    for (const Half* h : live_halves(geo)) {
        const double rows = sd == -1 ? h->nr : h->nc;
        const double cols = sd == -1 ? h->nc : h->nr;
        shared += rows * (res + ((Kt - res) * G * per_shared));
        stream += cols * Kt * G * per_stream;
        cores += static_cast<int>(h->n_row * h->n_col);
    }
    shared *= t_sh;
    stream *= t_st;
    const double land = sol.land_dram ? 2.0 * sol.n_land_slots * geo.P * cores * bf16_tile_bytes() : 0.0;
    return shared + stream + land;
}

bool fold_rows_fit(const Geo& geo, int sb_h) {
    for (const auto& h : geo.halves) {
        if (h.empty()) {
            continue;
        }
        for (const auto& r : h.rows) {
            for (const auto& cc : h.cols) {
                const int e = static_cast<int>(cc.second % h.n_col);
                if (e == 0) {
                    continue;
                }
                const int vm = cdiv(r.second, h.n_row);
                const int g = static_cast<int>(h.n_col) / e;
                if (cdiv(vm, g) > sb_h) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool uniform_kblock(const Geo& geo, MathFidelity fidelity, bool half_ok, const PlanOverrides& ov) {
    const std::string sp = ov.sb_split.value_or("");
    if (!sp.empty() && sp != "0" && sp != "auto") {
        int v[4] = {0, 0, 0, 0};
        TT_FATAL(
            std::sscanf(sp.c_str(), "%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3]) == 4,
            "matmul_reduce_scatter: sb_split override {} is not h0,w0,rh,rw",
            sp);
        return v[3] == 0;
    }
    bool half_sync = half_ok && half_sync_ok(geo.CM, geo.CN, fidelity);
    if (ov.half_sync.has_value()) {
        half_sync = half_ok && *ov.half_sync != 0;
    }
    if (half_ok && (sp == "auto" || (SB_SPLIT != 0 && !half_sync && sp != "0"))) {
        const SplitSb s = split_subblocks(geo.CM, geo.CN, 4);
        if (s.rw != 0 && (sp == "auto" || s.ratio * 32 / cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK)) {
            return false;
        }
    }
    return true;
}

bool merge_expressible(const Sched& sched, const Geo& geo, int sd, int dest_res, int res_kt, int Kt) {
    if (dest_res == 0 || res_kt != Kt) {
        return false;
    }
    for (const auto& chip : sched) {
        for (int h = 0; h < 2; ++h) {
            if (geo.halves[h].empty()) {
                continue;
            }
            const auto& pcs = chip[h];
            if (pcs.size() < 2) {
                return false;
            }
            const SPiece& a = pcs[0];
            const SPiece& b = pcs[1];
            const int ra = sd == -1 ? a.cm : a.cn;
            const int rb = sd == -1 ? b.cm : b.cn;
            if (!a.arr.empty() || a.act == ACT_STORE || b.arr.size() > 1 || ra != rb) {
                return false;
            }
        }
    }
    return true;
}

bool merge_rule(
    const Sol& sol,
    int G,
    int sd,
    int bal,
    int Kt,
    MathFidelity fidelity,
    int L,
    int max_pkt,
    int t_a,
    int t_w,
    const Sched& sched) {
    const Geo& geo = sol.geo;
    const int nkb = sol.nkb;
    const auto live = live_halves(geo);
    const int NP = static_cast<int>(sched[0][0].size());
    const int C = geo.chunks_m * geo.chunks_n;
    const double t_p =
        static_cast<double>(geo_busiest(geo, G, sd, bal)) / NP * Kt * cycles_per_tile(fidelity) / AICLK_HZ;
    const double t_kb = t_p / nkb;
    double fill = 0, stream = 0;
    if (sd == -1) {
        const bool span = live.size() == 2 && live[0]->rows == live[1]->rows && live[0]->n_row == live[1]->n_row;
        for (size_t i = 0; i < (span ? 1 : live.size()); ++i) {
            fill += live[i]->rows[0].second;
        }
        fill *= static_cast<double>(Kt) * t_a;
        for (const Half* h : live) {
            stream += h->cols[0].second;
        }
        stream *= static_cast<double>(Kt) * t_w;
    } else {
        const bool span = live.size() == 2 && live[0]->cols == live[1]->cols && live[0]->n_col == live[1]->n_col;
        for (size_t i = 0; i < (span ? 1 : live.size()); ++i) {
            fill += live[i]->cols[0].second;
        }
        fill *= static_cast<double>(Kt) * t_w;
        for (const Half* h : live) {
            stream += h->rows[0].second;
        }
        stream *= static_cast<double>(Kt) * t_a;
    }
    const double w0 = (fill + stream) / nkb / FPM_FIRST_BPS;
    const double t_fill = fill / (sd == -1 ? FPM_FILL_BPS_SD1 : FPM_FILL_BPS_SD2) + t_kb;
    const double delay = std::max(w0 + 2 * t_p + 2.0 * nkb * geo.P * FPM_PACK_S, t_fill) - std::max(w0 + t_p, t_fill);
    int64_t most = 0;
    for (const Half* h : live) {
        most = std::max<int64_t>(most, static_cast<int64_t>(h->nr) * h->nc);
    }
    const double unit =
        static_cast<double>(most) * bf16_tile_bytes() / C / (L * packet_rate(packet_tiles(max_pkt, geo.P)));
    const double slack = (NP - 1) * t_p - (NP - C) * unit;
    return fill >= stream && slack >= delay;
}

bool fill_split_on(const Geo& geo, int res_kt, int Kt, int t_a, int t_w) {
    const Half& h0 = geo.halves[0];
    const Half& h1 = geo.halves[1];
    const auto live = live_halves(geo);
    const bool span = live.size() == 2 && h0.rows == h1.rows && h0.n_row == h1.n_row && h0.h == h1.h;
    double fill = 0, stream = 0;
    for (size_t i = 0; i < (span ? 1 : live.size()); ++i) {
        fill += live[i]->rows[0].second;
    }
    fill *= static_cast<double>(res_kt) * t_a;
    for (const Half* h : live) {
        stream += h->cols[0].second;
    }
    stream *= static_cast<double>(Kt) * t_w;
    return fill >= stream;
}

struct FillLines {
    int lines, cross;
    bool col_lines;
};

FillLines fill_lines(const Geo& geo, int sd) {
    const Half& h0 = geo.halves[0];
    const Half& h1 = geo.halves[1];
    const auto live = live_halves(geo);
    const bool col_lines = sd == -2 && geo.stack_y;
    bool span = false;
    if (sd == -1) {
        span = live.size() == 2 && h0.rows == h1.rows && h0.n_row == h1.n_row && h0.h == h1.h;
    } else if (col_lines) {
        span = live.size() == 2 && h0.cols == h1.cols && h0.n_col == h1.n_col && h0.w == h1.w && h0.x0 == h1.x0;
    } else {
        span = live.size() == 2 && h0.cols == h1.cols && h0.n_col == h1.n_col && h0.h == h1.h;
    }
    int lines = 0;
    for (size_t i = 0; i < (span ? 1 : live.size()); ++i) {
        lines += static_cast<int>(col_lines ? live[i]->w : live[i]->h);
    }
    return {lines, sd == -1 ? geo.CM : geo.CN, col_lines};
}

int ff_rule(const Geo& geo, int sd, int kb, int t_a, int t_w, MathFidelity fidelity) {
    if (FF == 0 || (sd == -1 && FF_ON_SD1 == 0)) {
        return 1;
    }
    const int t_sh = sd == -1 ? t_a : t_w;
    const FillLines fl = fill_lines(geo, sd);
    const double t_win = static_cast<double>(fl.lines) * kb * fl.cross * t_sh / STREAM_DRAM_BPS;
    const double t_mm = static_cast<double>(geo.P) * kb * cycles_per_tile(fidelity) / AICLK_HZ;
    if (t_win <= t_mm) {
        return 1;
    }
    const double t_round = fl.col_lines ? FF_ROUND_COL_S : FF_ROUND_ROW_S;
    int best = 1;
    for (int d = 1; d <= kb; ++d) {
        if (kb % d == 0 && (d == 1 || t_win / d >= t_round)) {
            best = d;
        }
    }
    return best;
}

int ff_inflight(const Geo& geo, int sd, int kb, int ff, int t_a, int t_w) {
    if (ff <= 1) {
        return 0;
    }
    const int kf = kb / ff;  // ff divides kb
    const double sub = static_cast<double>(kf) * (sd == -1 ? geo.CM : geo.CN) * (sd == -1 ? t_a : t_w);
    return std::max(1, std::min(3, static_cast<int>(std::nearbyint(FF_INFLIGHT_B / sub)) - 1));
}

bool stagger_rule(int chunks, double t_mm, double t_feed) { return chunks >= STAGGER_MIN_CHUNKS && t_feed > t_mm; }

// ==================================================================================================== make_plan
struct Built {
    Plan plan;
    Geo geo;
};

void apply_defaults(PlanOverrides& base, const PlanOverrides& pol) {
    auto fill = [](std::optional<int32_t>& b, const std::optional<int32_t>& p) {
        if (!b.has_value() && p.has_value()) {
            b = p;
        }
    };
    fill(base.res_spread, pol.res_spread);
    fill(base.d_fin, pol.d_fin);
    fill(base.d_stream, pol.d_stream);
    fill(base.d_shared, pol.d_shared);
    fill(base.sh_ahead, pol.sh_ahead);
    fill(base.st_ahead, pol.st_ahead);
    fill(base.d_land, pol.d_land);
}

std::pair<int, int> parse_fs_r(const PlanOverrides& ov) {
    if (!ov.fs_r.has_value()) {
        return {FS_R_N, FS_R_D};
    }
    int n = 0, d = 0;
    TT_FATAL(
        std::sscanf(ov.fs_r->c_str(), "%d/%d", &n, &d) == 2, "matmul_reduce_scatter: fs_r {} is not n/d", *ov.fs_r);
    return {n, d};
}

Built make_plan_s1(const PlanInputs& in, PlanOverrides ov) {
    const int sd = in.scatter_dim;
    const Groups groups = build_groups(in.mesh_rows, in.mesh_cols, in.cluster_axis);
    Ctx c;
    c.G = static_cast<int>(groups[0].size());
    c.Mt = static_cast<int>(in.Mt);
    c.Kt = static_cast<int>(in.Kt);
    c.Nt = static_cast<int>(in.Nt);
    c.sd = sd;
    c.ring = in.ring;
    c.fidelity = in.fidelity;
    const int G = c.G, Kt = c.Kt;
    const std::string strip = ov.strip.has_value() && !ov.strip->empty() ? *ov.strip : "col";
    auto [rect, cells] = matmul_rect(static_cast<int>(in.grid_x), static_cast<int>(in.grid_y), strip);
    if (ov.ncol.has_value()) {
        rect[2] = std::min(rect[2], 2 * *ov.ncol);
    }
    c.rect = rect;
    const int L = static_cast<int>(in.num_links);
    c.L = L;
    if (static_cast<int>(cells.size()) < 2 * L) {
        throw std::invalid_argument(
            "matmul_reduce_scatter: the transport strip has " + std::to_string(cells.size()) + " cells, " +
            std::to_string(2 * L) + " needed");
    }
    const int max_pkt = std::max(1, static_cast<int>(in.max_payload_bytes) / bf16_tile_bytes());
    c.max_pkt = max_pkt;
    c.t_a = static_cast<int>(tt::tt_metal::tile_size(in.a_dtype));
    c.t_w = static_cast<int>(tt::tt_metal::tile_size(in.w_dtype));
    const int t_a = c.t_a, t_w = c.t_w;
    c.budget = static_cast<int64_t>(in.l1_bank_bytes) - L1_HEADROOM - static_cast<int64_t>(in.l1_out_bytes);
    const MathFidelity fidelity = in.fidelity;
    const bool half_ok = in.half_ok;

    std::optional<int32_t> saved_bal = ov.bal;
    int bal = saved_bal.has_value() ? *saved_bal : BAL;
    bal = sd == -1 ? bal : 0;
    const bool fold_req = ov.fold.value_or(FOLD) != 0 && sd == -1;
    if (fold_req) {
        bal = 0;
        saved_bal = 0;
    }
    int ro = 0;
    auto solve = [&](int lag) { return solve_plan(c, ov, lag, bal, ro); };
    Sol sol = *solve(0);
    const int dr_req = ov.dest_res.value_or(DEST_RES);
    if (bal != 0 && dr_req != 0 && sol.geo.P > DEST_RES_MAX_P && !ov.chunks.has_value()) {
        const Geo& g0 = sol.geo;
        const int base_busiest = G * g0.chunks_m * g0.chunks_n * g0.P;
        const PlanOverrides saved = ov;
        ov.chunks = 2 * std::max(g0.chunks_m, g0.chunks_n);
        const Sol sol2 = *solve(0);
        if (sol2.geo.P <= DEST_RES_MAX_P && geo_busiest(sol2.geo, G, sd, bal) < base_busiest) {
            sol = sol2;
        } else {
            ov = saved;
        }
    }
    if (bal != 0 && (dr_req == 0 || sol.geo.P > DEST_RES_MAX_P) && !uniform_kblock(sol.geo, fidelity, half_ok, ov)) {
        bal = 0;
        sol = *solve(0);
    }
    if (bal >= 2 && !saved_bal.has_value()) {
        bal = 1;
        const Geo g1 = solve(0)->geo;
        const double e1 = bal_estimate(g1, G, sd, 1, Kt, fidelity, L, max_pkt);
        const double e2 = bal_estimate(sol.geo, G, sd, 2, Kt, fidelity, L, max_pkt);
        if (e2 <= e1) {
            bal = 2;
        } else {
            sol = *solve(0);
        }
    }
    const int ro_mode = ov.ro.value_or(REGION_OUTER);
    if (ro_mode != 0 && sd == -1 && !ov.chunks.has_value() && (bal >= 2 || ro_mode == 2)) {
        ro = RO_REGIONS;
        const auto sol_ro = solve(0);
        bool ok = sol_ro.has_value() && sol_ro->res_kt == Kt && sol_ro->geo.chunks_m == RO_REGIONS;
        if (ok && ro_mode != 2) {
            const Geo& g0 = sol.geo;
            const Geo& g1 = sol_ro->geo;
            const bool path_ok = (dr_req != 0 && g1.P <= DEST_RES_MAX_P) || uniform_kblock(g1, fidelity, half_ok, ov);
            // The two regions stream every W window twice. That pays off where it makes the core block DEST-resident; a
            // plain plan that already is gets no such gain (measured, deepseek_v3_o_proj and kimi_k31_o_proj:
            // 239 and 185 us with the regions, 155 and 119 us without).
            const bool plain_resident = dr_req != 0 && g0.P <= DEST_RES_MAX_P;
            ok = !plain_resident && sol.res_kt == Kt && path_ok &&
                 geo_busiest(g1, G, sd, bal) < geo_busiest(g0, G, sd, bal) &&
                 bal_estimate(g1, G, sd, bal, Kt, fidelity, L, max_pkt) <
                     bal_estimate(g0, G, sd, bal, Kt, fidelity, L, max_pkt);
        }
        if (ok) {
            sol = *sol_ro;
        } else {
            ro = 0;
        }
    }
    const std::optional<int32_t> kb_explicit = ov.kb;
    // re-read traffic policy
    if (ov.reread.value_or(REREAD_POLICY) != 0 && sd == -1 && 0 < sol.res_kt && sol.res_kt < Kt && ro == 0) {
        const Geo& geo0 = sol.geo;
        const int c0 = std::max(geo0.chunks_m, geo0.chunks_n);
        if (geo0.chunks_m == 1 || geo0.chunks_n == 1) {
            struct Trial {
                std::optional<int32_t> chunks, kb;
                std::optional<std::string> landing;
            };
            double best_bytes = dram_bytes(sol, G, Kt, sd, t_a, t_w);
            std::optional<Trial> best_trial;
            std::vector<std::string> lands =
                sol.land_dram ? std::vector<std::string>{"dram", "l1"} : std::vector<std::string>{"l1"};
            for (int C = c0; C > 0; --C) {
                for (const auto& land : lands) {
                    Trial trial{C, sol.kb, land};
                    if (ov.chunks.has_value()) {
                        trial.chunks = ov.chunks;
                    }
                    if (ov.kb.has_value()) {
                        trial.kb = ov.kb;
                    }
                    if (ov.landing.has_value()) {
                        trial.landing = ov.landing;
                    }
                    const PlanOverrides base = ov;
                    ov.chunks = trial.chunks;
                    ov.kb = trial.kb;
                    ov.landing = trial.landing;
                    std::optional<Sol> s_;
                    try {
                        s_ = solve(0);
                    } catch (const std::runtime_error&) {
                        s_ = std::nullopt;
                    }
                    ov = base;
                    if (!s_.has_value()) {
                        continue;
                    }
                    const double b = dram_bytes(*s_, G, Kt, sd, t_a, t_w);
                    if (b < best_bytes * 0.99) {
                        best_bytes = b;
                        best_trial = trial;
                    }
                }
            }
            if (best_trial.has_value()) {
                ov.chunks = best_trial->chunks;
                ov.kb = best_trial->kb;
                ov.landing = best_trial->landing;
                sol = *solve(0);
            }
        }
    }
    if (ov.p4f.value_or(P4F_POLICY) != 0 && sd == -1 && 0 < sol.res_kt && sol.res_kt < Kt) {
        PlanOverrides pol;
        pol.res_spread = 1;
        pol.d_fin = 1;
        pol.d_stream = P4F_DEPTH;
        pol.d_shared = P4F_DEPTH;
        pol.sh_ahead = P4F_DEPTH - 1;
        pol.st_ahead = P4F_DEPTH - 1;
        if (sol.land_dram) {
            pol.d_land = 1;
        }
        const PlanOverrides base = ov;
        ov = base;
        apply_defaults(ov, pol);
        sol = *solve(0);
        if (!base.d_stream.has_value()) {
            pol.d_stream = P4F_DEPTH + 1;
            pol.st_ahead = P4F_DEPTH;
            ov = base;
            apply_defaults(ov, pol);
            const Sol sol_x = *solve(0);
            if (sol_x.res_kt == sol.res_kt) {
                sol = sol_x;
            } else {
                pol.d_stream = P4F_DEPTH;
                pol.st_ahead = P4F_DEPTH - 1;
                ov = base;
                apply_defaults(ov, pol);
            }
        }
    }
    // packed4_feed K-block rule
    if (ov.kb_rule.value_or(KB_RULE) != 0 && !kb_explicit.has_value() && ov.p4f.value_or(P4F_POLICY) != 0 && sd == -1 &&
        0 < sol.res_kt && sol.res_kt < Kt) {
        const int kb_solve = sol.kb;
        const Geo& g0 = sol.geo;
        const bool half = half_ok && half_sync_ok(g0.CM, g0.CN, fidelity);
        const auto [sh, sw] = subblock(g0.CM, g0.CN, half ? 4 : 8);
        const int kb_h =
            static_cast<int>(std::ceil(static_cast<double>(HANDOFF_MIN_CYC) / (sh * sw * cycles_per_tile(fidelity))));
        std::vector<int> ups;
        for (int d = 1; d <= std::min(Kt, KB_MAX); ++d) {
            if (Kt % d == 0 && kb_solve < d && d <= kb_h) {
                ups.push_back(d);
            }
        }
        auto keep = [](const Sol& x) { return std::tuple{x.geo.chunks_m, x.geo.chunks_n, x.land_dram, x.d_shared}; };
        for (const int up : std::ranges::reverse_view(ups)) {
            const PlanOverrides base = ov;
            ov.kb = up;
            std::optional<Sol> s_up;
            try {
                s_up = solve(0);
            } catch (const std::runtime_error&) {
                s_up = std::nullopt;
            }
            if (s_up.has_value() && keep(*s_up) == keep(sol) &&
                (s_up->res_kt > 0 || ov.kb_res0.value_or(KB_RES0) != 0)) {
                sol = *s_up;
                break;
            }
            ov = base;
        }
    }
    // finish_lag
    int finish_lag = 0;
    auto key = [](const Sol& s) { return std::tuple{s.geo.chunks_m, s.geo.chunks_n, s.kb, s.res_kt, s.land_dram}; };
    const int nkb_dec = sol.nkb;
    int dest_res = ov.dest_res.value_or(DEST_RES);
    dest_res = sol.geo.P <= DEST_RES_MAX_P ? dest_res : 0;
    if (ov.finish_lag.has_value()) {
        finish_lag = *ov.finish_lag;
        const auto sol_f = finish_lag > 0 ? solve(finish_lag) : std::optional<Sol>(sol);
        TT_FATAL(sol_f.has_value(), "finish_lag override: the region-outer blocking does not fit L1");
        sol = *sol_f;
    } else if (
        sol.geo.chunks_m * sol.geo.chunks_n >= FINISH_LAG_MIN_CHUNKS && nkb_dec >= FINISH_LAG_MIN_KBLOCKS &&
        (dest_res == 0 || nkb_dec <= FINISH_LAG_MAX_KBLOCKS_RES)) {
        const int spill_slot = (dest_res != 0 && ov.dr_spill.value_or(1) != 0) ? 1 : 0;
        for (int lag = FINISH_LAG; lag > 0; --lag) {
            const auto sol_lag = solve(lag + spill_slot);
            if (sol_lag.has_value() && key(*sol_lag) == key(sol)) {
                sol = *sol_lag;
                finish_lag = lag;
                break;
            }
        }
    }
    // first_pass_merge
    int merge = 0;
    bool merge_spill = false;
    const int fpm = ov.fpm.value_or(FPM);
    if (fpm != 0) {
        const Sched sched_m = schedules(G, c.ring, chunk_order(sol.geo, sd), sol.geo.region_outer != 0);
        if (merge_expressible(sched_m, sol.geo, sd, dest_res, sol.res_kt, Kt)) {
            for (const auto& chip : sched_m) {
                for (int h = 0; h < 2; ++h) {
                    if (chip[h].size() > 1 && !chip[h][1].arr.empty()) {
                        merge_spill = true;
                    }
                }
            }
            const int spill =
                (dest_res != 0 && (finish_lag > 0 || merge_spill) && ov.dr_spill.value_or(1) != 0) ? 1 : 0;
            const auto sol_m = solve(std::max(finish_lag + 1, 2) + spill - 1);
            if (sol_m.has_value() && key(*sol_m) == key(sol)) {
                const bool ok = fpm == 2 || merge_rule(*sol_m, G, sd, bal, Kt, fidelity, L, max_pkt, t_a, t_w, sched_m);
                if (ok) {
                    sol = *sol_m;
                    merge = 1;
                }
            }
        }
    }
    const Geo geo = sol.geo;
    bool half_sync = half_ok && half_sync_ok(geo.CM, geo.CN, fidelity);
    if (ov.half_sync.has_value()) {
        half_sync = half_ok && *ov.half_sync != 0;
    }
    auto [sb_h, sb_w] = subblock(geo.CM, geo.CN, half_sync ? 4 : 8);
    if (dest_res != 0) {
        half_sync = half_ok && ov.dr_half.value_or(0) != 0 && geo.P <= DEST_RES_MAX_P / 2;
        sb_h = geo.CM;
        sb_w = geo.CN;
    }
    int rem_h = 1, rem_w = 0;
    const std::string sp = ov.sb_split.value_or("");
    if (dest_res == 0 && !sp.empty() && sp != "0" && sp != "auto") {
        TT_FATAL(
            std::sscanf(sp.c_str(), "%d,%d,%d,%d", &sb_h, &sb_w, &rem_h, &rem_w) == 4,
            "matmul_reduce_scatter: sb_split override {} is not h0,w0,rh,rw",
            sp);
        half_sync = half_ok && std::max(sb_h * sb_w, rem_h * rem_w) <= 4;
    } else if (dest_res == 0 && half_ok && (sp == "auto" || (SB_SPLIT != 0 && !half_sync && sp != "0"))) {
        const SplitSb s = split_subblocks(geo.CM, geo.CN, 4);
        if (s.rw != 0 && (sp == "auto" || s.ratio * 32 / cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK)) {
            half_sync = true;
            sb_h = s.h0;
            sb_w = s.w0;
            rem_h = s.rh;
            rem_w = s.rw;
        }
    }
    if (ov.col_sb.value_or(COL_SB) != 0 && dest_res == 0 && half_ok && (sp.empty() || sp == "0") &&
        geo.P > DEST_RES_MAX_P) {
        int h_c = 1;
        for (int h = 1; h <= std::min(4, geo.CM); ++h) {
            if (geo.CM % h == 0) {
                h_c = h;
            }
        }
        if (h_c > 1) {
            half_sync = true;
            sb_h = h_c;
            sb_w = 1;
            rem_h = 1;
            rem_w = 0;
        }
    }
    bool row_mop = half_sync || dest_res != 0;
    if (ov.row_mop.has_value()) {
        row_mop = *ov.row_mop != 0;
    }
    const int t_st = sd == -1 ? t_w : t_a;
    const int64_t stream_win_bytes = static_cast<int64_t>(sd == -1 ? geo.CN : geo.CM) * sol.kb * t_st;
    const double t_mm = static_cast<double>(geo.P) * sol.kb * cycles_per_tile(fidelity) / AICLK_HZ;
    const double t_feed =
        static_cast<double>(stream_win_bytes) / FEED_READ_BPS + static_cast<double>(stream_win_bytes) / FEED_MCAST_BPS;
    const int C = geo.chunks_m * geo.chunks_n;
    const bool stagger = ov.stagger.has_value() ? *ov.stagger != 0 : stagger_rule(C, t_mm, t_feed);
    int d_stream = D_STREAM;
    while (!sol.d_stream_forced.has_value() && stagger && d_stream < D_STREAM_MAX &&
           sol.footprint + ((d_stream + 1 - D_STREAM) * stream_win_bytes) <= c.budget) {
        ++d_stream;
    }
    if (sol.d_stream_forced.has_value()) {
        d_stream = *sol.d_stream_forced;
    }
    int st_line = INT32_MAX;
    for (const Half* h : live_halves(geo)) {
        st_line = std::min<int>(st_line, geo.stream_rows ? h->w : h->h);
    }
    int ms = ov.ms.value_or(MS_SENDERS);
    if (fold_req) {
        ms = 1;
    }
    if (!ov.ms.has_value() && ms > 1) {
        if (geo.stream_rows || (C >= 2 && nkb_dec <= 2) || geo.P > DEST_RES_MAX_P) {
            ms = 1;
        }
    }
    ms = std::max(1, std::min({ms, MS_MAX, st_line}));
    const bool prefix_suffix = sd == -1 && 0 < sol.res_kt && sol.res_kt < Kt;
    const bool res_spread = ov.res_spread.value_or(0) != 0 && prefix_suffix;
    const int sh_ahead = prefix_suffix ? std::min({ov.sh_ahead.value_or(0), sol.d_shared - 1, 3}) : 0;
    const int st_ahead = std::min({ov.st_ahead.value_or(0), d_stream - 1, 3});
    if (ms > 1) {
        const int outer = sd == -1 ? sol.kb : geo.CM;
        if (1 < outer && outer < ms) {
            ms = outer;
        }
    }
    const Order order = chunk_order(geo, sd);
    Sched sched = schedules(G, c.ring, order, geo.region_outer != 0);
    const int vw = (dest_res != 0 || rem_w == 0) ? ov.vw.value_or(VW) : 0;
    const int fold = (fold_req && vw != 0 && dest_res == 0 && rem_w == 0 && sb_w == 1 && fold_rows_fit(geo, 4)) ? 1 : 0;
    if (bal != 0 && vw == 0) {
        bal = 0;
    }
    const RotMap rot = bal != 0 ? rotations(geo, G, order) : RotMap{};
    for (auto& chip : sched) {
        for (int h = 0; h < 2; ++h) {
            for (auto& pc : chip[h]) {
                pc.rot = rot_of(rot, h, pc.o, pc.cm, pc.cn);
            }
        }
    }
    int ff = 1, ff_ahead = 0;
    const bool ff_ok = dest_res > 0 && sol.res_kt > 0 && (sd == -2 || geo.CM == 1) && sh_ahead == 0 &&
                       ov.feed_ahead.value_or(FEED_AHEAD) == 0;
    if (ff_ok) {
        const int rule_ff = ff_rule(geo, sd, sol.kb, t_a, t_w, fidelity);
        const int ff_req = ov.ff.value_or(rule_ff);
        for (int d = 1; d <= sol.kb; ++d) {
            if (sol.kb % d == 0 && d <= std::max(1, ff_req)) {
                ff = d;
            }
        }
        ff_ahead = ov.ff_ahead.has_value() ? *ov.ff_ahead : ff_inflight(geo, sd, sol.kb, ff, t_a, t_w);
    }
    size_t most = 0;
    for (const auto& chip : sched) {
        for (int h = 0; h < 2; ++h) {
            size_t n = 0;
            for (const auto& pc : chip[h]) {
                n += pc.arrs.size();
            }
            most = std::max(most, n);
        }
    }
    TT_FATAL(
        most <= static_cast<size_t>(sol.n_land_slots),
        "a core receives {} arrivals, {} landing slots",
        most,
        sol.n_land_slots);

    Plan p;
    p.G = G;
    p.sd = sd;
    p.ring = c.ring;
    p.L = L;
    p.Mt = c.Mt;
    p.Kt = Kt;
    p.Nt = c.Nt;
    p.blk_rows = geo.blk_rows;
    p.blk_cols = geo.blk_cols;
    p.chunks_m = geo.chunks_m;
    p.chunks_n = geo.chunks_n;
    p.CM = geo.CM;
    p.CN = geo.CN;
    p.P = geo.P;
    p.stack_y = geo.stack_y;
    p.stream_rows = geo.stream_rows;
    p.region_outer = geo.region_outer != 0;
    p.res_regions = geo.res_regions;
    p.halves = geo.halves;
    p.kb = sol.kb;
    p.nkb = sol.nkb;
    p.res_kt = sol.res_kt;
    p.land_dram = sol.land_dram;
    p.n_land_slots = sol.n_land_slots;
    p.pkt_tiles = sol.pkt_tiles;
    p.port_batch = sol.port_batch;
    p.feed_ahead = ov.feed_ahead.value_or(FEED_AHEAD);
    p.d_stream = d_stream;
    p.stagger = stagger;
    p.half_sync = half_sync;
    p.sb_h = sb_h;
    p.sb_w = sb_w;
    p.rem_h = rem_h;
    p.rem_w = rem_w;
    p.rect = {
        static_cast<uint32_t>(rect[0]),
        static_cast<uint32_t>(rect[1]),
        static_cast<uint32_t>(rect[2]),
        static_cast<uint32_t>(rect[3])};
    p.strip_cells = cells;
    p.groups = groups;
    p.chips.resize(sched.size());
    for (size_t pos = 0; pos < sched.size(); ++pos) {
        for (int h = 0; h < 2; ++h) {
            for (const auto& pc : sched[pos][h]) {
                Piece q;
                q.o = pc.o;
                q.cm = pc.cm;
                q.cn = pc.cn;
                q.act = pc.act;
                q.rot = pc.rot;
                q.arrs = pc.arrs;
                p.chips[pos][h].push_back(q);
            }
        }
    }
    p.budget = static_cast<uint32_t>(std::max<int64_t>(0, c.budget));
    p.footprint = static_cast<uint32_t>(
        sol.footprint + (sol.d_stream_forced.has_value() ? 0 : (d_stream - D_STREAM) * stream_win_bytes));
    p.finish_lag = finish_lag;
    p.push_depth = or_default(ov.push_depth, PUSH_DEPTH);
    p.push_order = ov.push_order.value_or(PUSH_ORDER);
    p.push_async = ov.push_async.value_or(PUSH_ASYNC);
    p.res_spread = res_spread;
    p.sh_ahead = std::max(0, sh_ahead);
    p.st_ahead = std::max(0, st_ahead);
    p.sh_last = ov.sh_last.has_value() ? *ov.sh_last != 0 : sd != -1;
    p.sh_stagger = or_default(ov.sh_stagger, 0) != 0;
    p.d_shared = sol.d_shared;
    p.d_land = sol.d_land;
    p.d_fin = sol.d_fin;
    p.dest_res = dest_res;
    p.row_mop = row_mop;
    p.dr_spill = (dest_res != 0 && (finish_lag > 0 || (merge != 0 && merge_spill))) ? ov.dr_spill.value_or(1) : 0;
    p.merge = merge;
    p.ms = ms;
    p.bal = bal;
    p.vw = vw;
    p.narrow = (vw != 0 && sd == -1 && fold == 0) ? ov.narrow.value_or(NARROW) : 0;
    p.fold = fold;
    p.compact = (vw != 0 && dest_res != 0) ? 1 : 0;
    // No split fill with staggered senders: fs 2 gives the senders their own kernels, and a diagonal of them cuts both
    // kernels' cores into many rectangles. Every call sends the common args once per rectangle
    // (kimi_k3_dense_ffn_down_ring: 52, about 4.7 us of host time). Device time without the split: -1.8 to +1.3 % on ten
    // shapes. fs 1 also gives one kernel, but its dynamic NoC mode on the senders cost up to 7.6 %.
    p.fs = (sd == -1 && sh_ahead == 0 && sol.res_kt > 0)
               ? (ov.fs.has_value() ? *ov.fs : (!stagger && fill_split_on(geo, sol.res_kt, Kt, t_a, t_w) ? FS : 0))
               : 0;
    std::tie(p.fs_n, p.fs_d) = parse_fs_r(ov);
    p.ff = ff;
    p.ff_ahead = ff > 1 ? std::min(ff_ahead, 3) : 0;
    return {std::move(p), geo};
}

int piece_busiest(const Plan& plan) {
    int out = 0;
    for (const auto& h : plan.halves) {
        if (h.empty()) {
            continue;
        }
        const int n_row = static_cast<int>(h.n_row), n_col = static_cast<int>(h.n_col);
        for (const auto& r : h.rows) {
            for (const auto& cc : h.cols) {
                const int nr = static_cast<int>(r.second), nc = static_cast<int>(cc.second);
                const int q = nc / n_col, e = nc % n_col;
                for (int i_r = 0; i_r < n_row; ++i_r) {
                    const int vm = split(nr, n_row, i_r).second;
                    for (int i_c = 0; i_c < n_col; ++i_c) {
                        int t = 0;
                        if (plan.fold != 0 && plan.sd == -1) {
                            t = vm * q;
                            if (e != 0) {
                                int j = 0;
                                std::pair<int, int> g;
                                while (true) {
                                    g = split(n_col, e, j);
                                    if (i_c < g.first + g.second) {
                                        break;
                                    }
                                    ++j;
                                }
                                t += split(vm, g.second, i_c - g.first).second;
                            }
                        } else {
                            t = vm * cdiv(nc, n_col);
                        }
                        out = std::max(out, t);
                    }
                }
            }
        }
    }
    return out;
}

Built full_packets(Built built, const PlanInputs& in, const PlanOverrides& ov) {
    const Plan& plan = built.plan;
    if (plan.ring || in.scatter_dim != -1 || plan.fold != 0 || ov.chunks.has_value() || ov.ncol.has_value()) {
        return built;
    }
    const int pk = std::max(1, static_cast<int>(in.max_payload_bytes) / bf16_tile_bytes());
    if (static_cast<int>(plan.P) % pk == 0) {
        return built;
    }
    const int base = geo_busiest(built.geo, plan.G, plan.sd, static_cast<int>(plan.bal));
    for (int ncol = static_cast<int>(plan.rect[2]) / 2; ncol > 1; --ncol) {
        PlanOverrides alt_ov = ov;
        alt_ov.chunks = 1;
        alt_ov.ncol = ncol;
        std::optional<Built> alt;
        try {
            alt = make_plan_s1(in, alt_ov);
        } catch (const std::runtime_error&) {
            continue;
        } catch (const std::invalid_argument&) {
            continue;
        }
        if (alt->plan.land_dram || static_cast<int>(alt->plan.P) % pk != 0) {
            continue;
        }
        if (geo_busiest(alt->geo, alt->plan.G, alt->plan.sd, static_cast<int>(alt->plan.bal)) <= FULLPKT_GAIN * base) {
            return std::move(*alt);
        }
        return built;
    }
    return built;
}

// ==================================================================================================== derived tables
void derive_tables(Plan& plan, uint32_t max_payload_bytes) {
    // mark_fills: the first piece of each shared-operand region
    for (auto& chip : plan.chips) {
        for (auto& pieces : chip) {
            std::set<uint32_t> seen;
            for (auto& pc : pieces) {
                const uint32_t region = plan.sd == -1 ? pc.cm : pc.cn;
                pc.fill = seen.contains(region) ? 0 : 1;
                seen.insert(region);
            }
        }
    }
    // _core_lists
    uint32_t k_global = 0;
    for (int hidx = 0; hidx < 2; ++hidx) {
        const Half& h = plan.halves[hidx];
        auto& cores = plan.cores[hidx];
        cores.clear();
        if (h.empty()) {
            continue;
        }
        uint32_t idx = 0;
        for (uint32_t y = h.y0; y < h.y0 + h.h; ++y) {
            for (uint32_t x = h.x0; x < h.x0 + h.w; ++x) {
                const uint32_t dx = x - h.x0, dy = y - h.y0;
                cores.push_back(MatmulCore{
                    .x = x,
                    .y = y,
                    .i_r = h.rows_on_y ? dy : dx,
                    .i_c = h.rows_on_y ? dx : dy,
                    .link = idx % plan.L,
                    .k = k_global});
                ++idx;
                ++k_global;
            }
        }
    }
    // port_layout ("split", the op's placement)
    const uint32_t L = plan.L;
    TT_FATAL(L >= 1 && L <= 2, "matmul_reduce_scatter: {} links; the port layout places at most 2 per direction", L);
    const auto& cells = plan.strip_cells;
    const size_t n = cells.size();
    const bool column = n >= 2 && cells[0].x == cells[1].x;
    const bool top = plan.land_dram || !column || n < 2 * L + 4;
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < L; ++l) {
            if (top) {
                plan.ports[d][l] = PortCell{cells[(d * L) + l], tt::tt_metal::NOC::NOC_1};
            } else if (d == 0) {
                plan.ports[d][l] = PortCell{cells[l], tt::tt_metal::NOC::NOC_1};
            } else {
                const std::array<size_t, 2> low = {n - 2, n - 5};
                plan.ports[d][l] = PortCell{cells[low[l]], tt::tt_metal::NOC::NOC_0};
            }
        }
    }
    // pack_packets
    const int pk =
        (static_cast<int>(max_payload_bytes) - (2 * static_cast<int>(::matmul_reduce_scatter::PAIR_WORD_BYTES))) /
        bf16_tile_bytes();
    plan.pack_bits = 0;
    plan.pk_tiles = static_cast<uint32_t>(std::max(pk, 1));
    plan.pk_look = 1;
    if (!plan.land_dram && static_cast<int>(plan.P) <= pk && plan.push_order == 2) {
        // port_spans: every span a core sends per unit (the plain split's sizes)
        std::set<int> spans;
        for (const auto& chip : plan.chips) {
            for (int hh = 0; hh < 2; ++hh) {
                const Half& h = plan.halves[hh];
                if (h.empty()) {
                    continue;
                }
                const int n_row = static_cast<int>(h.n_row), n_col = static_cast<int>(h.n_col);
                for (const auto& pc : chip[hh]) {
                    const int nr = static_cast<int>(h.rows[pc.cm].second), nc = static_cast<int>(h.cols[pc.cn].second);
                    for (int i_r = 0; i_r < n_row; ++i_r) {
                        const int vm = split(nr, n_row, i_r).second;
                        for (int i_c = 0; i_c < n_col; ++i_c) {
                            const int vn = split(nc, n_col, i_c).second;
                            if (vm > 0 && vn > 0) {
                                spans.insert(plan.compact != 0 ? vm * vn : ((vm - 1) * static_cast<int>(plan.CN)) + vn);
                            }
                        }
                    }
                }
            }
        }
        if (!spans.empty()) {
            const int lo = *spans.begin();
            const int hi = *spans.rbegin();
            uint32_t bits = 0;
            if (2 * lo <= pk) {
                bits |= 1U | (2 * hi <= pk ? 4U : 0U);
            } else {
                const int hh = std::min(lo - 1, pk - lo);
                if (hh >= 1 && (2 * lo) - hh <= pk && plan.ring) {
                    bits |= 2U;
                }
            }
            if (!plan.ring && (bits & 4U) == 0) {
                bits = 0;  // MRS_PP_STREAM off
            }
            if ((bits & 1U) == 0) {
                bits &= ~4U;
            }
            plan.pack_bits = bits;
            plan.pk_tiles = static_cast<uint32_t>(pk);
            plan.pk_look = (bits & 1U) != 0 ? 4 : 2;
        }
    }
    // _shared_lines_match on two live halves
    const Half& h0 = plan.halves[0];
    const Half& h1 = plan.halves[1];
    if (h0.empty() || h1.empty()) {
        plan.span_shared = false;
    } else if (plan.sd == -1) {
        plan.span_shared = h0.rows == h1.rows && h0.n_row == h1.n_row && h0.h == h1.h;
    } else if (plan.stack_y) {
        plan.span_shared = h0.cols == h1.cols && h0.n_col == h1.n_col && h0.w == h1.w && h0.x0 == h1.x0;
    } else {
        plan.span_shared = h0.cols == h1.cols && h0.n_col == h1.n_col && h0.h == h1.h;
    }
}

auto tie_overrides(const PlanOverrides& o) {
    return std::tie(
        o.fold,
        o.fold_rule,
        o.reread,
        o.kb_rule,
        o.col_sb,
        o.kb_res0,
        o.ro,
        o.bal,
        o.vw,
        o.narrow,
        o.chunks,
        o.ncol,
        o.res_kt,
        o.kb,
        o.port_batch,
        o.feed_ahead,
        o.d_stream,
        o.stagger,
        o.finish_lag,
        o.half_sync,
        o.push_depth,
        o.push_order,
        o.push_async,
        o.res_spread,
        o.sh_ahead,
        o.st_ahead,
        o.d_shared,
        o.d_land,
        o.d_fin,
        o.sh_last,
        o.p4f,
        o.sh_stagger,
        o.ms,
        o.dest_res,
        o.dr_half,
        o.row_mop,
        o.dr_spill,
        o.fs,
        o.ff,
        o.ff_ahead,
        o.fpm,
        o.landing,
        o.strip,
        o.sd2_stack,
        o.sb_split,
        o.fs_r);
}

bool same_inputs(const PlanInputs& a, const PlanInputs& b) {
    return std::tie(
               a.mesh_rows,
               a.mesh_cols,
               a.cluster_axis,
               a.Mt,
               a.Kt,
               a.Nt,
               a.a_dtype,
               a.w_dtype,
               a.scatter_dim,
               a.ring,
               a.num_links,
               a.fidelity,
               a.half_ok,
               a.grid_x,
               a.grid_y,
               a.l1_bank_bytes,
               a.l1_out_bytes,
               a.max_payload_bytes) ==
               std::tie(
                   b.mesh_rows,
                   b.mesh_cols,
                   b.cluster_axis,
                   b.Mt,
                   b.Kt,
                   b.Nt,
                   b.a_dtype,
                   b.w_dtype,
                   b.scatter_dim,
                   b.ring,
                   b.num_links,
                   b.fidelity,
                   b.half_ok,
                   b.grid_x,
                   b.grid_y,
                   b.l1_bank_bytes,
                   b.l1_out_bytes,
                   b.max_payload_bytes) &&
           tie_overrides(a.overrides) == tie_overrides(b.overrides);
}

// make_plan: the plan, or the folded / stacked plan where the fold rule takes it, then the full-packet rule
std::vector<uint64_t> resource_key_of(const Plan& plan, const PlanInputs& in) {
    std::vector<CoreCoord> cells;
    for (const auto& per_d : plan.ports) {
        for (const auto& pc : per_d) {
            cells.push_back(pc.cell);
        }
    }
    std::sort(cells.begin(), cells.end());
    std::vector<uint64_t> key{in.mesh_rows, in.mesh_cols};
    for (const auto& c : cells) {
        key.push_back(c.x);
        key.push_back(c.y);
    }
    key.insert(key.end(), plan.rect.begin(), plan.rect.end());
    return key;
}

Plan make_plan(const PlanInputs& in) {
    const PlanOverrides& ov = in.overrides;
    Built built = make_plan_s1(in, ov);
    if (ov.fold_rule.value_or(FOLD_RULE) != 0 && !ov.fold.has_value() && !ov.sd2_stack.has_value() &&
        in.scatter_dim == -1 && built.plan.fold == 0) {
        PlanOverrides alt_ov = ov;
        alt_ov.fold = 1;
        alt_ov.sd2_stack = "y";
        std::optional<Built> alt;
        try {
            alt = make_plan_s1(in, alt_ov);
        } catch (const std::runtime_error&) {
            alt = std::nullopt;
        } catch (const std::invalid_argument&) {
            alt = std::nullopt;
        }
        if (alt.has_value() && alt->plan.fold != 0 && alt->plan.stack_y &&
            piece_busiest(alt->plan) <= FOLD_GAIN * piece_busiest(built.plan)) {
            built = std::move(*alt);
        }
    }
    built = full_packets(std::move(built), in, ov);
    derive_tables(built.plan, in.max_payload_bytes);
    built.plan.resource_key = resource_key_of(built.plan, in);
    return std::move(built.plan);
}

// ==================================================================================================== strip path
constexpr int STRIP_COL_UNIT = 1;
constexpr int STRIP_W_DEPTH = 3;
constexpr int STRIP_DEPTH = 2;
constexpr int STRIP_INC_EVERY = 1;
constexpr bool STRIP_LAND_L1 = true;
constexpr int STRIP_KB_TARGET = 32;
constexpr int64_t STRIP_L1_BUDGET = 1'461'120;  // bytes the allocator hands out per core on Blackhole
constexpr int STRIP_FLAG_WORDS = 128;
constexpr uint64_t STRIP_MAX_WORK = 100'000;

// strip_descriptor._chip_physical_maps: per chip (by ASIC unique id) the arch SoC descriptor's Ethernet cores (physical
// x, y, indexed by Ethernet channel) and the translated -> physical Tensix column map (empty when NoC translation is
// off; Tensix columns compacted around the harvested ones), with the arch's unharvested grid. Host files only, read
// once per mesh (the Python's _MAP_CACHE).
struct ChipPhysicalMaps {
    std::map<uint64_t, std::map<uint32_t, uint32_t>> t2p;  // chips of the cluster descriptor
    std::vector<std::pair<uint32_t, uint32_t>> arch_eth;
    uint32_t ngx = 0;
    uint32_t ngy = 0;
};

const ChipPhysicalMaps& chip_physical_maps(const tt::tt_metal::distributed::MeshDevice& mesh) {
    static ttsl::Indestructible<std::mutex> mutex;
    static ttsl::Indestructible<std::map<int, ChipPhysicalMaps>> cache;
    const std::lock_guard lock(mutex.get());
    auto& map = cache.get();
    if (const auto it = map.find(mesh.id()); it != map.end()) {
        return it->second;
    }
    const tt::ARCH arch = mesh.arch();
    TT_FATAL(
        arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0,
        "matmul_reduce_scatter: no SoC descriptor for arch {}",
        tt::arch_to_str(arch));
    const tt::umd::SocArchDescriptor soc(arch);
    const auto desc = tt::umd::ClusterDescriptor::create_from_yaml(ttnn::cluster::serialize_cluster_descriptor());
    ChipPhysicalMaps maps;
    for (const auto& e : soc.get_eth_cores()) {
        maps.arch_eth.emplace_back(static_cast<uint32_t>(e.x), static_cast<uint32_t>(e.y));
    }
    std::set<uint32_t> tensix_set;
    for (const auto& w : soc.get_tensix_cores()) {
        tensix_set.insert(static_cast<uint32_t>(w.x));
    }
    const std::vector<uint32_t> tensix_cols(tensix_set.begin(), tensix_set.end());
    maps.ngx = static_cast<uint32_t>(soc.get_grid_size().x);
    maps.ngy = static_cast<uint32_t>(soc.get_grid_size().y);
    const auto& translation = desc->get_noc_translation_table_en();
    for (const auto& [chip, uid] : desc->get_chip_unique_ids()) {
        std::map<uint32_t, uint32_t> t2p;
        const auto tr = translation.find(chip);
        if (tr != translation.end() && tr->second) {
            const size_t tmask = desc->get_harvesting_masks(chip).tensix_harvesting_mask;
            std::vector<uint32_t> live;
            for (size_t i = 0; i < tensix_cols.size(); ++i) {
                if (((tmask >> i) & 1U) == 0) {
                    live.push_back(tensix_cols[i]);
                }
            }
            for (size_t k = 0; k < live.size(); ++k) {
                t2p[tensix_cols[k]] = live[k];
            }
        }
        maps.t2p[uid] = std::move(t2p);
    }
    return map.emplace(mesh.id(), std::move(maps)).first->second;
}

std::shared_ptr<const StripPlan> solve_strip(tt::tt_metal::distributed::MeshDevice& mesh, const StripInputs& in) {
    using tt::tt_metal::distributed::MeshCoordinate;
    const int rows = static_cast<int>(in.mesh_rows), cols = static_cast<int>(in.mesh_cols);
    const int G = in.cluster_axis == 1 ? cols : rows;
    if (G < 2) {
        return nullptr;  // ValueError: a ring needs >= 2
    }
    const Groups groups = build_groups(in.mesh_rows, in.mesh_cols, in.cluster_axis);
    const int L = static_cast<int>(in.num_links);
    const int tile_bytes = bf16_tile_bytes();
    const int w_tile_bytes = static_cast<int>(tt::tt_metal::tile_size(DataType::BFLOAT8_B));
    auto node = [&](const std::pair<uint32_t, uint32_t>& c) {
        return mesh.get_fabric_node_id(MeshCoordinate(c.first, c.second));
    };
    auto flat = [&](const std::pair<uint32_t, uint32_t>& c) { return (c.first * in.mesh_cols) + c.second; };
    auto plan = std::make_shared<StripPlan>();
    plan->links.resize(static_cast<size_t>(rows) * cols);
    std::vector<std::array<std::pair<uint32_t, uint32_t>, 2>> peers(static_cast<size_t>(rows) * cols);
    // ---- links (discovered): every hop of the ring, both directions
    for (const auto& grp : groups) {
        for (int p = 0; p < G; ++p) {
            for (const auto& [d, step] : {std::pair{0, 1}, std::pair{1, -1}}) {
                const auto& peer = grp[pymod(p + step, G)];
                auto found = tt::tt_fabric::get_forwarding_link_indices(mesh, node(grp[p]), node(peer));
                if (static_cast<int>(found.size()) < L) {
                    return nullptr;  // ValueError: fewer usable links than requested
                }
                found.resize(L);
                plan->links[flat(grp[p])][d] = found;
                peers[flat(grp[p])][d] = peer;
            }
        }
    }
    // ---- matmul grid
    const int Mt = static_cast<int>(in.M) / kTile, Kt = static_cast<int>(in.K) / kTile,
              Nt = static_cast<int>(in.N) / kTile;
    const int gx = static_cast<int>(in.grid_x), gy = static_cast<int>(in.grid_y);
    int mm_rows = 1;
    for (int r = gy; r > 0; --r) {
        if (Mt % r == 0) {
            mm_rows = r;
            break;
        }
    }
    const int mm_cols = std::min(gx - 1, MAX_MATMUL_CORES / mm_rows);
    const int m_band = Mt / mm_rows;
    if (Nt % (2 * G) != 0 || Nt / (2 * G) == 0 || mm_cols <= 0) {
        return nullptr;  // NotImplementedError
    }
    const int Ht = Nt / (2 * G);
    const int max_rounds = cdiv(Nt, mm_cols);
    int KB = largest_kb(Kt, STRIP_KB_TARGET);
    int64_t l1 = 0;
    while (true) {
        l1 = (static_cast<int64_t>(m_band) * Kt * tile_bytes) +
             (static_cast<int64_t>(STRIP_W_DEPTH) * Kt * STRIP_COL_UNIT * w_tile_bytes) +
             (static_cast<int64_t>(max_rounds) * m_band * STRIP_COL_UNIT * tile_bytes);
        l1 += KB < Kt ? static_cast<int64_t>(m_band) * STRIP_COL_UNIT * fp32_tile_bytes() : 0;
        if (l1 <= STRIP_L1_BUDGET - L1_HEADROOM || KB == 1) {
            break;
        }
        int next = 1;
        for (int d = 1; d < KB; ++d) {
            if (Kt % d == 0) {
                next = d;
            }
        }
        KB = next;
    }
    if (l1 > STRIP_L1_BUDGET - L1_HEADROOM || Kt % KB != 0 || Ht % L != 0 || mm_rows * mm_cols > STRIP_FLAG_WORDS) {
        return nullptr;  // NotImplementedError
    }
    const int strip_tiles = mm_rows * m_band;
    const int packet_tiles_ = std::max(1, std::min(static_cast<int>(in.max_payload_bytes) / tile_bytes, strip_tiles));
    const int packets_per_strip = cdiv(strip_tiles, packet_tiles_);
    if (gy < 4 * L) {
        return nullptr;  // NotImplementedError: the spare column is too short
    }

    // ---- spare column for the ports: the one with the fewest NoC1 hops to the Ethernet cores. The Ethernet core of
    // each (coord, d, l) connection is the arch SoC descriptor's Ethernet core of the channel the connection takes (the
    // first arg append_fabric_connection_rt_args appends, on a scratch descriptor); none when the chip is not in the
    // cluster descriptor or the channel is past the arch's list (eth_phys).
    const ChipPhysicalMaps& maps = chip_physical_maps(mesh);
    auto chip_uid = [&](const std::pair<uint32_t, uint32_t>& coord) {
        const auto n = node(coord);
        return ttnn::cluster::get_chip_unique_id_from_fabric_node_id(mesh, *n.mesh_id, n.chip_id);
    };
    std::map<std::tuple<size_t, int, int>, std::optional<std::pair<uint32_t, uint32_t>>> eth;
    for (const auto& grp : groups) {
        for (const auto& coord : grp) {
            const bool known = maps.t2p.contains(chip_uid(coord));
            for (int d = 0; d < 2; ++d) {
                for (int l = 0; l < L; ++l) {
                    tt::tt_metal::ProgramDescriptor scratch;
                    std::vector<uint32_t> args;
                    tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                        mesh,
                        node(coord),
                        node(peers[flat(coord)][d]),
                        plan->links[flat(coord)][d][l],
                        scratch,
                        CoreCoord(0, 0),
                        args,
                        tt::CoreType::WORKER);
                    TT_FATAL(!args.empty(), "matmul_reduce_scatter: the fabric connection appended no args");
                    const uint32_t chan = args[0];
                    eth[{flat(coord), d, l}] = known && chan < maps.arch_eth.size()
                                                   ? std::optional<std::pair<uint32_t, uint32_t>>(maps.arch_eth[chan])
                                                   : std::nullopt;
                }
            }
        }
    }
    // phys: the worker's NoC coordinate, its column mapped translated -> physical on a translated chip
    auto phys = [&](const std::pair<uint32_t, uint32_t>& coord, int x, int y) {
        const CoreCoord v = mesh.worker_core_from_logical_core(CoreCoord(x, y));
        const auto t = maps.t2p.find(chip_uid(coord));
        uint32_t px = v.x;
        if (t != maps.t2p.end()) {
            if (const auto m = t->second.find(v.x); m != t->second.end()) {
                px = m->second;
            }
        }
        return std::pair<int, int>{static_cast<int>(px), static_cast<int>(v.y)};
    };
    // NoC1 routes -Y, then -X: rows plus columns, with wrap, on the arch grid; 0 without an Ethernet core
    auto hops = [&](const std::pair<uint32_t, uint32_t>& coord, int x, int y, int d, int l) -> uint32_t {
        const auto& e = eth.at({flat(coord), d, l});
        if (!e.has_value()) {
            return 0;
        }
        const auto [px, py] = phys(coord, x, y);
        return static_cast<uint32_t>(
            pymod(py - static_cast<int>(e->second), static_cast<int>(maps.ngy)) +
            pymod(px - static_cast<int>(e->first), static_cast<int>(maps.ngx)));
    };
    using PortSet = std::vector<std::array<std::array<CoreCoord, 2>, 2>>;
    auto place = [&](int spare_x, PortSet& ports, PortSet& finals) {
        uint64_t total = 0;
        ports.assign(static_cast<size_t>(rows) * cols, {});
        finals.assign(static_cast<size_t>(rows) * cols, {});
        for (const auto& grp : groups) {
            for (const auto& coord : grp) {
                std::vector<int> free;
                free.reserve(gy);
                for (int y = 0; y < gy; ++y) {
                    free.push_back(y);
                }
                for (int d = 0; d < 2; ++d) {
                    for (int l = 0; l < L; ++l) {
                        size_t bi = 0;
                        uint32_t bh = hops(coord, spare_x, free[0], d, l);
                        for (size_t i = 1; i < free.size(); ++i) {
                            const uint32_t hv = hops(coord, spare_x, free[i], d, l);
                            if (hv < bh) {  // ties: the lower row (free stays sorted)
                                bh = hv;
                                bi = i;
                            }
                        }
                        total += bh;
                        ports[flat(coord)][d][l] = CoreCoord(spare_x, free[bi]);
                        free.erase(free.begin() + static_cast<std::ptrdiff_t>(bi));
                    }
                }
                for (int l = 0; l < L; ++l) {
                    const double mid = (l + 0.5) * mm_rows / L;
                    for (int d = 0; d < 2; ++d) {
                        size_t bi = 0;
                        for (size_t i = 1; i < free.size(); ++i) {
                            if (std::abs(free[i] + 0.5 - mid) < std::abs(free[bi] + 0.5 - mid)) {
                                bi = i;
                            }
                        }
                        finals[flat(coord)][d][l] = CoreCoord(spare_x, free[bi]);
                        free.erase(free.begin() + static_cast<std::ptrdiff_t>(bi));
                    }
                }
            }
        }
        return total;
    };
    std::set<int> candidates = {0, gx - 1};
    std::optional<uint64_t> best_total;
    for (const int x : candidates) {
        PortSet ports, finals;
        const uint64_t total = place(x, ports, finals);
        if (!best_total || total < *best_total) {
            best_total = total;
            plan->ports = ports;
            plan->finals = finals;
            plan->spare_x = x;
        }
    }
    const int mm_x0 = plan->spare_x == 0 ? 1 : 0;
    for (int x = mm_x0; x < mm_x0 + mm_cols; ++x) {
        plan->mm_logical_x.push_back(x);
    }
    // ---- landing: L1 when a whole call's landed strips fit next to the matmul's L1
    const int sps = Ht / L;
    const int land_strips = std::max((G - 2) * sps, sps);
    const int64_t land_l1_bytes = static_cast<int64_t>(land_strips) * strip_tiles * tile_bytes;
    const int64_t port_l1 = (3LL * STRIP_DEPTH * strip_tiles * tile_bytes) + land_l1_bytes + (STRIP_FLAG_WORDS * 4);
    plan->land_l1 = STRIP_LAND_L1 && l1 + land_l1_bytes <= STRIP_L1_BUDGET - L1_HEADROOM &&
                    port_l1 <= STRIP_L1_BUDGET - L1_HEADROOM;
    plan->G = G;
    plan->mm_rows = mm_rows;
    plan->mm_cols = mm_cols;
    plan->m_band = m_band;
    plan->Mt = Mt;
    plan->Kt = Kt;
    plan->Nt = Nt;
    plan->KB = KB;
    plan->Ht = Ht;
    plan->Bt = Nt / G;
    plan->max_rounds = max_rounds;
    plan->rows_per_link = mm_rows / L;
    plan->strip_tiles = strip_tiles;
    plan->packet_tiles = packet_tiles_;
    plan->packets_per_strip = packets_per_strip;
    plan->num_links = L;
    plan->gy = gy;
    plan->land_pages_per_port = (G - 1) * (Ht / L) * packets_per_strip;
    plan->land_tiles = land_strips * strip_tiles;
    plan->inc_every = STRIP_INC_EVERY;
    plan->groups = groups;
    return plan;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- public

std::shared_ptr<const Plan> plan_for(const PlanInputs& inputs) {
    // Memo on every input the solve reads (bounded: the free inputs are shapes and overrides, few per process).
    constexpr size_t kMaxEntries = 64;
    static ttsl::Indestructible<std::mutex> mutex;
    static ttsl::Indestructible<std::vector<std::pair<PlanInputs, std::shared_ptr<const Plan>>>> memo;
    {
        const std::lock_guard lock(mutex.get());
        for (const auto& [key, plan] : memo.get()) {
            if (same_inputs(key, inputs)) {
                return plan;
            }
        }
    }
    auto plan = std::make_shared<const Plan>(make_plan(inputs));
    const std::lock_guard lock(mutex.get());
    auto& entries = memo.get();
    if (entries.size() >= kMaxEntries) {
        entries.erase(entries.begin());
    }
    entries.emplace_back(inputs, plan);
    return plan;
}

std::shared_ptr<const StripPlan> strip_plan_for(
    tt::tt_metal::distributed::MeshDevice& mesh, const StripInputs& inputs) {
    // Solved once per (mesh id, inputs; the mesh shape is in the inputs) and kept: it walks the fabric. The key assumes
    // the mesh keeps its device placement and fabric routing (the program cache is cleared before the fabric is
    // reconfigured).
    static ttsl::Indestructible<std::mutex> mutex;
    static ttsl::Indestructible<std::vector<std::tuple<int, StripInputs, std::shared_ptr<const StripPlan>>>> memo;
    const int mesh_id = mesh.id();
    {
        const std::lock_guard lock(mutex.get());
        for (const auto& [id, key, plan] : memo.get()) {
            if (id == mesh_id && key == inputs) {
                return plan;
            }
        }
    }
    auto plan = solve_strip(mesh, inputs);
    const std::lock_guard lock(mutex.get());
    memo.get().emplace_back(mesh_id, inputs, plan);
    return plan;
}

bool strip_eligible(const MatmulReduceScatterParams& attrs, const Tensor& input_tensor, const Tensor& weight) {
    if (!attrs.ring || attrs.scatter_dim != -1 || attrs.split_width.has_value() || attrs.cluster_axis != 1 ||
        attrs.num_links != 2) {
        return false;
    }
    if (input_tensor.dtype() != DataType::BFLOAT16 || weight.dtype() != DataType::BFLOAT8_B) {
        return false;
    }
    if (attrs.output_memory_config.buffer_type() != tt::tt_metal::BufferType::DRAM) {
        return false;
    }
    const auto& a_shape = input_tensor.logical_shape();
    const auto& w_shape = weight.logical_shape();
    for (int i = 0; i + 2 < static_cast<int>(a_shape.rank()); ++i) {
        if (a_shape[i] != 1) {
            return false;
        }
    }
    if (w_shape.rank() != 2) {
        return false;
    }
    const uint64_t work = static_cast<uint64_t>(a_shape[-2] / kTile) * (a_shape[-1] / kTile) * (w_shape[-1] / kTile);
    return work <= STRIP_MAX_WORK;
}

uint32_t push_entries(uint32_t cb_bytes, uint32_t P, uint32_t depth) {
    uint32_t n = cb_bytes / (P * static_cast<uint32_t>(bf16_tile_bytes()));
    if (depth != 0) {
        n = std::min(n, depth);
    }
    TT_FATAL(n >= 1 && n < (1U << 16), "push staging: {} entries", n);
    return n;
}

uint32_t l1_out_share(uint32_t num_l1_banks, const std::vector<ttnn::Shape>& out_shapes) {
    uint32_t share = 0;
    for (const auto& shape : out_shapes) {
        uint64_t lead = 1;
        for (int i = 0; i + 2 < static_cast<int>(shape.rank()); ++i) {
            lead *= shape[i];
        }
        const uint64_t pages = lead * (shape[-2] / kTile) * (shape[-1] / kTile);
        const uint64_t banks = std::max<uint32_t>(1, num_l1_banks);
        share += static_cast<uint32_t>((pages + banks - 1) / banks) * static_cast<uint32_t>(bf16_tile_bytes());
    }
    return share;
}

}  // namespace ttnn::operations::matmul_reduce_scatter::planner
