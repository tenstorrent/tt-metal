// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_planner.hpp"

#include <algorithm>
#include <functional>
#include <list>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/observability/memory_reporter.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>

#include "kernels/groupnorm_args.hpp"

namespace ttnn::operations::normalization::group_norm::planner {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
namespace args = ::groupnorm_kernel_args;

namespace {

constexpr int64_t GN_TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr int64_t OUT_SEQ_BYTES = 2 * OUT_SEQ_PAGES * OUT_SEQ_PAGE_BYTES;
// Sharded RM pilot span alignment: the 16 B L1 NoC read alignment (L1_BANK_ALIGN is 64).
constexpr int64_t RM_STICK_ALIGN = L1_BANK_ALIGN / 4;

// Floor division (the operands may be negative).
int64_t gn_floor_div(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

// The largest divisor of n that is at most cap (1 when none).
int64_t gn_largest_divisor_at_most(int64_t n, int64_t cap) {
    for (int64_t d = std::min(n, cap); d > 0; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

// The reader's AFFINE_STAGE_BYTES for this slice (one formula, in the args header).
int64_t affine_stage_bytes(int64_t W, int64_t map_period, const Formats& fmt) {
    return args::affine_stage_bytes(
        fmt.aff_tile, static_cast<uint32_t>(W), fmt.aff_tile_stage, static_cast<uint32_t>(map_period), fmt.aff_elem);
}

int64_t gn_staging_bytes(
    int64_t W, int64_t map_period, bool is_rm, int64_t n_affine, const Formats& fmt, bool sharded, int64_t pilot_cols) {
    const int64_t stick = is_rm ? map_period * fmt.in_elem : 0;
    int64_t pilot = 0;
    if (sharded && is_rm) {
        pilot = std::max(stick, pilot_cols * (tt::round_up(stick, RM_STICK_ALIGN) + RM_STICK_ALIGN));
    } else if (sharded) {
        pilot = static_cast<int64_t>(MAX_GROUP_LANES) * PILOT_SLOT_BYTES;
    } else {
        pilot = is_rm ? stick : W * fmt.pilot_tile_stage;
    }
    const int64_t affine = n_affine * affine_stage_bytes(W, map_period, fmt);
    return tt::round_up(std::max(pilot, affine), L1_BANK_ALIGN);
}

int64_t gn_input_ring_pages(int64_t T, int64_t K_alloc, bool stream, bool is_rm, int64_t in_depth) {
    return (K_alloc * T) + (static_cast<int64_t>(stream) * (is_rm ? 1 : in_depth) * T);
}

struct Footprint {
    int64_t W = 0, T = 0, R = 0, K_alloc = 0;
    bool stream = false, is_rm = false, has_gamma = false, has_beta = false;
    int64_t map_period = -1;  // -1: W * 32
    bool sharded = false;
    int64_t ring_pages = -1;  // -1: the input ring
    int64_t stage_pages = 0;
    int64_t NU = 1, NSEG = 1, pilot_cols = 1;
    int64_t in_depth = D_IN;
    bool sfpu_shift = false;
    bool map_aliased = false;  // Plan::map_aliased: the group map takes no L1 of its own
    int64_t stats_tile = 0;    // STATS_EXPORT page bytes (the input's tile), 0 when mean / rstd are not requested
};

// The L1 the program's static CBs take on one core. Invariant: Plan::footprint (this, plus the optional second writer
// output chunk plan_interleaved adds when it fits) equals, byte for byte, the sum of the CBs the program factory
// allocates for the plan (an alias group counts once; a shard-backed CB counts zero, its bytes are the tensor's). An
// undercount is not refused here: it shows up as a CB clash with a live L1 buffer at run time.
// Each term and the args header cb:: ids it pays for:
//   in_tile * in_pages     INPUT_RM (interleaved RM, D_RM * T) + the input ring INPUT_TILES / INPUT_KEEP / INPUT_F32
//                          (one allocation; zero on a TILE shard) + RM_STAGE_IN / RM_STAGE_OUT (stage_pages)
//   bf16 W                 GROUP_MAP (W; zero when map_aliased puts the map in GAMMA_ROWS)
//   pilot_bytes            PILOT_ROWS (W pages, Float32 under the SFPU shift)
//   amap_tile * amap_pages GAMMA_ROWS (W pages per affine tensor)
//   out_ring               interleaved only: OUTPUT_TILES + OUTPUT_B (D_OUT chunks, one each) + OUT_SEQ_A + OUT_SEQ_B
//   fp32 2 * W             SUM_ACC / CHAN_SCALE (alias) + SUMSQ_ACC / CHAN_WORK (alias), W each
//   fp32 2 * R * NU        GATHERED_PARTIALS
//   fp32 2 * NSEG          LOCAL_PARTIALS
//   fp32 4 * NU + 2        STATS_OUT (2 * NU) + GROUP_STATS (2 * NU + 1) + GROUP_SHIFT (1)
//   staging                AFFINE_STAGING (staging_bytes)
//   stats_tile 2 * NU      STATS_EXPORT (mean and rstd pages per image; zero without mean / rstd)
int64_t footprint_bytes(const Footprint& f, const Formats& fmt) {
    const int64_t hg = f.has_gamma ? 1 : 0;
    const int64_t hb = f.has_beta ? 1 : 0;
    const int64_t map_period = f.map_period < 0 ? f.W * GN_TILE_DIM : f.map_period;
    const bool tile_shard = f.sharded && !f.is_rm;
    int64_t ring = 0;
    if (tile_shard) {
        ring = 0;
    } else if (f.ring_pages >= 0) {
        ring = f.ring_pages;
    } else {
        ring = gn_input_ring_pages(f.T, f.K_alloc, f.stream, f.is_rm, f.in_depth);
    }
    const int64_t in_pages = ((f.is_rm && !f.sharded) ? D_RM * f.T : 0) + ring + f.stage_pages;
    const int64_t bf16_pages = f.map_aliased ? 0 : f.W;  // group map
    const int64_t pilot_bytes = f.W * pilot_tile_bytes(f.sfpu_shift);
    const int64_t amap_pages = f.W * (hg + hb);
    const int64_t out_ring = f.sharded ? 0 : (D_OUT * f.T * fmt.in_tile) + OUT_SEQ_BYTES;
    const int64_t f32_bytes =
        out_ring + (F32_TILE_BYTES * ((2 * f.W) + (2 * f.R * f.NU) + (2 * f.NSEG) + (4 * f.NU) + 2));
    const int64_t staging = gn_staging_bytes(f.W, map_period, f.is_rm, hg + hb, fmt, f.sharded, f.pilot_cols);
    const int64_t stats_export = 2 * f.NU * f.stats_tile;
    return (fmt.in_tile * in_pages) + (BF16_TILE_BYTES * bf16_pages) + pilot_bytes + (fmt.amap_tile * amap_pages) +
           f32_bytes + staging + stats_export;
}

[[noreturn]] void gn_not_implemented(const std::string& msg) { throw PlanNotImplemented(msg); }

// Preconditions of every solve and of the sharded work list (C / G, the core coordinates, the chunk bytes). The
// caller validates the tensors first, so a failure here is a caller bug, not a refusal.
void check_inputs(const PlanInputs& in) {
    TT_FATAL(
        in.N > 0 && in.HW > 0 && in.C > 0 && in.G > 0 && in.C % in.G == 0,
        "group_norm planner: needs N, HW, C, G > 0 and C % G == 0 (N={}, HW={}, C={}, G={})",
        in.N,
        in.HW,
        in.C,
        in.G);
    TT_FATAL(
        in.grid_x > 0 && in.grid_y > 0 && in.fmt.in_tile > 0,
        "group_norm planner: needs a non-empty grid and an input tile size (grid {}x{}, in_tile {})",
        in.grid_x,
        in.grid_y,
        in.fmt.in_tile);
}

// ---------------- Interleaved ----------------

struct GxCandidate {
    int64_t gx = 0, W = 0, G_core = 0, U = 0, cpi = 0, rows_core_max = 0, h = 0, T = 0, R = 0, f_fixed = 0;
    int64_t max_core_tiles = 0, cores_used = 0;
};

struct InterleavedGeom {
    int64_t N, Ht, Wt, S, span_tiles, gps, P;
    bool is_rm, has_gamma, has_beta;
    int64_t l1_budget, gather_rows, in_depth;
    bool sfpu_shift;
    int64_t stats_tile;
};

std::optional<GxCandidate> evaluate_gx(int64_t gx, const InterleavedGeom& g, int64_t chunk_target, const Formats& fmt) {
    GxCandidate c;
    c.gx = gx;
    c.W = std::min((g.S / gx) * g.span_tiles, g.Wt);
    c.G_core = (g.S / gx) * g.gps;
    if (c.G_core > MAX_GROUP_LANES) {
        return std::nullopt;
    }
    c.U = g.N * gx;
    c.cpi = c.U < g.P ? std::min(g.P / c.U, g.Ht) : 1;
    c.rows_core_max = tt::div_up(g.Ht, c.cpi);
    c.h = std::max<int64_t>(1, std::min(chunk_target / c.W, c.rows_core_max));
    const int64_t n_chunks = std::max(tt::div_up(c.rows_core_max, c.h), std::min<int64_t>(c.rows_core_max, 2));
    c.h = tt::div_up(c.rows_core_max, n_chunks);
    c.T = c.h * c.W;
    c.R = tt::div_up(g.gather_rows * c.cpi, GN_TILE_DIM);
    Footprint f;
    f.W = c.W;
    f.T = c.T;
    f.R = c.R;
    f.K_alloc = 0;
    f.stream = true;
    f.is_rm = g.is_rm;
    f.has_gamma = g.has_gamma;
    f.has_beta = g.has_beta;
    f.in_depth = g.in_depth;
    f.sfpu_shift = g.sfpu_shift;
    f.stats_tile = g.stats_tile;
    c.f_fixed = footprint_bytes(f, fmt);
    if (c.f_fixed > g.l1_budget) {
        // The streaming minimum holds in_depth ring chunks; with fewer chunks per core than that, keeping every chunk
        // resident takes less L1, so the candidate still fits when that does.
        f.K_alloc = tt::div_up(c.rows_core_max, c.h);
        f.stream = false;
        if (footprint_bytes(f, fmt) > g.l1_budget) {
            return std::nullopt;
        }
    }
    if (c.U < g.P) {
        c.max_core_tiles = c.rows_core_max * c.W;
        c.cores_used = c.U * c.cpi;
    } else {
        c.max_core_tiles = tt::div_up(c.U, g.P) * g.Ht * c.W;
        c.cores_used = g.P;
    }
    return c;
}

std::optional<GxCandidate> choose_gx(const InterleavedGeom& g, int64_t chunk_target, const Formats& fmt) {
    std::optional<GxCandidate> best;
    std::tuple<int64_t, int64_t, int64_t> best_key{};
    for (int64_t gx = 1; gx <= g.S; ++gx) {
        if (g.S % gx != 0) {
            continue;
        }
        const auto cand = evaluate_gx(gx, g, chunk_target, fmt);
        if (!cand.has_value()) {
            continue;
        }
        // Minimize max per-core tiles; ties: more cores, then larger gx (TILE) / smaller gx (RM).
        const std::tuple<int64_t, int64_t, int64_t> key{cand->max_core_tiles, -cand->cores_used, g.is_rm ? gx : -gx};
        if (!best.has_value() || key < best_key) {
            best = cand;
            best_key = key;
        }
    }
    return best;
}

Plan plan_interleaved(const PlanInputs& in, int64_t gather_rows, int64_t in_depth, bool sfpu_shift) {
    const auto& fmt = in.fmt;
    const int64_t N = in.N, HW = in.HW, C = in.C, G = in.G;
    TT_FATAL(HW > 0 && C > 0 && N > 0, "group_norm: empty input (N={}, HW={}, C={})", N, HW, C);
    const int64_t Ht = tt::div_up(HW, GN_TILE_DIM);
    const int64_t Wt = tt::div_up(C, GN_TILE_DIM);
    const int64_t Cg = C / G;
    const int64_t L = std::lcm(Cg, GN_TILE_DIM);
    const int64_t span_tiles = L / GN_TILE_DIM;
    const int64_t gps = L / Cg;
    const int64_t S = tt::div_up(C, L);
    const int64_t P = static_cast<int64_t>(in.grid_x) * in.grid_y;
    int64_t chunk_target = CHUNK_TILES_TARGET;
    auto l1_budget = static_cast<int64_t>(in.l1_budget);
    if (in.out_l1 && !in.output_allocated) {
        TT_FATAL(in.l1_num_banks > 0, "group_norm: the device reports no L1 banks");
        TT_FATAL(in.l1_alignment > 0, "group_norm: the device reports no L1 alignment");
        // An interleaved output is TILE whatever the input layout (compute_output_specs); its tiles go round-robin
        // over the L1 banks. The allocator reserves each page rounded up to the L1 alignment
        // (calculate_bank_size_spread).
        const int64_t out_pages = N * Ht * Wt;
        const int64_t out_page_bytes = tt::round_up(fmt.in_tile, static_cast<int64_t>(in.l1_alignment));
        const int64_t out_bank_bytes = tt::div_up(out_pages, in.l1_num_banks) * out_page_bytes;
        // The budget is the free window below the lowest live L1 buffer. An output larger than that window cannot be
        // allocated inside it, so it leaves the window to the CBs; the program factory checks the CBs against the
        // real lowest buffer once the output exists (it must).
        if (out_bank_bytes <= l1_budget) {
            l1_budget -= out_bank_bytes;
        }
    }
    const int64_t stats_tile = in.stats ? fmt.in_tile : 0;
    const InterleavedGeom g{
        N,
        Ht,
        Wt,
        S,
        span_tiles,
        gps,
        P,
        in.is_rm,
        in.has_gamma,
        in.has_beta,
        l1_budget,
        gather_rows,
        in_depth,
        sfpu_shift,
        stats_tile};
    auto best = choose_gx(g, chunk_target, fmt);
    while (!best.has_value() && chunk_target > 1) {
        chunk_target /= 2;
        best = choose_gx(g, chunk_target, fmt);
    }
    if (!best.has_value()) {
        gn_not_implemented(fmt::format(
            "group_norm: no feasible column-slice count for C={}, G={} (G_core <= 32 and L1 fit); "
            "cross_column_group_combine regime not built",
            C,
            G));
    }
    const int64_t W = best->W, T = best->T, R = best->R, h = best->h;
    const int64_t B_max = tt::div_up(best->rows_core_max, h);
    const int64_t chunk_bytes = fmt.in_tile * T;
    int64_t K_max = gn_floor_div(l1_budget - best->f_fixed, chunk_bytes);
    Footprint f;
    f.W = W;
    f.T = T;
    f.R = R;
    f.K_alloc = 0;
    f.stream = false;
    f.is_rm = in.is_rm;
    f.has_gamma = in.has_gamma;
    f.has_beta = in.has_beta;
    f.in_depth = in_depth;
    f.sfpu_shift = sfpu_shift;
    f.stats_tile = stats_tile;
    const int64_t f_resident = footprint_bytes(f, fmt);
    if (gn_floor_div(l1_budget - f_resident, chunk_bytes) >= B_max) {
        K_max = std::max(K_max, B_max);
    }
    const int64_t K_alloc = std::min(B_max, K_max);
    const bool stream = B_max > K_alloc;
    f.K_alloc = K_alloc;
    f.stream = stream;
    int64_t footprint = footprint_bytes(f, fmt);
    const int64_t out_writer_chunks = (l1_budget - footprint >= chunk_bytes) ? 2 : 1;
    footprint += (out_writer_chunks - 1) * chunk_bytes;
    const int64_t vc_last = C - ((best->gx - 1) * W * GN_TILE_DIM);

    Plan p;
    p.N = in.N;
    p.HW = in.HW;
    p.C = in.C;
    p.G = in.G;
    p.Ht = static_cast<uint32_t>(Ht);
    p.Wt = static_cast<uint32_t>(Wt);
    p.Cg = static_cast<uint32_t>(Cg);
    p.span_tiles = static_cast<uint32_t>(span_tiles);
    p.gps = static_cast<uint32_t>(gps);
    p.S = static_cast<uint32_t>(S);
    p.gx = static_cast<uint32_t>(best->gx);
    p.W = static_cast<uint32_t>(W);
    p.G_core = static_cast<uint32_t>(best->G_core);
    p.U = static_cast<uint32_t>(best->U);
    p.P = static_cast<uint32_t>(P);
    p.cpi = static_cast<uint32_t>(best->cpi);
    p.h = static_cast<uint32_t>(h);
    p.T = static_cast<uint32_t>(T);
    p.R = static_cast<uint32_t>(R);
    p.rows_core_max = static_cast<uint32_t>(best->rows_core_max);
    p.B_max = static_cast<uint32_t>(B_max);
    p.K_max = static_cast<uint32_t>(std::max<int64_t>(0, K_max));
    p.K_alloc = static_cast<uint32_t>(K_alloc);
    p.stream = stream;
    p.is_rm = in.is_rm;
    p.has_gamma = in.has_gamma;
    p.has_beta = in.has_beta;
    p.gamma_one = in.gamma_one;
    p.grid_x = in.grid_x;
    p.grid_y = in.grid_y;
    p.l1_budget = static_cast<uint64_t>(l1_budget);
    p.footprint = static_cast<uint64_t>(footprint);
    p.map_period = static_cast<uint32_t>(W * GN_TILE_DIM);
    p.vc_last = static_cast<uint32_t>(vc_last);
    p.col_mask = vc_last < W * GN_TILE_DIM;
    p.out_writer_chunks = static_cast<uint32_t>(out_writer_chunks);
    p.out_l1 = in.out_l1;
    p.fmt = fmt;
    p.gather_rows = static_cast<uint32_t>(gather_rows);
    p.in_depth = static_cast<uint32_t>(in_depth);
    p.stats = in.stats;
    return p;
}

// ---------------- Sharded ----------------

struct Segment {
    int64_t image, a, b;  // image, first / end stick relative to the shard
};

struct RmPieces {
    std::vector<uint32_t> ops;
    std::vector<std::array<uint32_t, 3>> staged;
};

RmPieces rm_core_ops(const std::vector<Segment>& segs, int64_t tr, int64_t h) {
    struct Item {
        size_t si;
        int64_t t;
        bool staged;
        std::array<uint32_t, 3> trip;
    };
    std::vector<Item> items;
    for (size_t si = 0; si < segs.size(); ++si) {
        const int64_t a = segs[si].a, b = segs[si].b;
        int64_t t = a / tr;
        while (t * tr < b) {
            const int64_t lo = t * tr, hi = (t * tr) + tr;
            if (a <= lo && hi <= b) {
                items.push_back({si, t, false, {}});
            } else {
                const int64_t st = std::max(a, lo);
                items.push_back(
                    {si,
                     t,
                     true,
                     {static_cast<uint32_t>(st),
                      static_cast<uint32_t>(st - lo),
                      static_cast<uint32_t>(std::min(b, hi) - st)}});
            }
            ++t;
        }
    }
    int64_t max_full = -1;
    for (const auto& it : items) {
        if (!it.staged) {
            max_full = std::max(max_full, it.t);
        }
    }
    RmPieces out;
    uint32_t run = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        const Item* nxt = i + 1 < items.size() ? &items[i + 1] : nullptr;
        const bool seg_last = nxt == nullptr || nxt->si != it.si;
        if (!it.staged) {
            ++run;
            if (run == h || seg_last || nxt->staged) {
                out.ops.push_back(run | (seg_last ? args::OP_SEG_END : 0u));
                run = 0;
            }
            continue;
        }
        out.ops.push_back(1u | args::OP_STAGED | (seg_last ? args::OP_SEG_END : 0u));
        out.staged.push_back(it.trip);
        if ((nxt == nullptr || nxt->t != it.t) && it.t < max_full) {
            out.ops.push_back(args::OP_SKIP);
        }
    }
    return out;
}

// The sharded geometry both the solve and the work list read.
struct ShardGeom {
    int64_t N, HW, C, G, Cg, sh, sw, x0, y0, bw, bh_grid;
    bool is_rm, height, col_major;
    int64_t gx = 0, gy = 0;
    bool lrow_along_x = false;
    // Shard rows per image: HW on ROW_MAJOR, ceil(HW / 32) * 32 on TILE, whose images keep their pad rows.
    int64_t HWp = 0;
    int64_t NHW = 0;
    std::vector<int64_t> vrows, vcols;
    int64_t W = 0, tr = 0;
    bool split_cols = false;
    int64_t cl_cols = 0, lanes_max = 0, bh = 0, unit_cores = 0, NU = 0, NSEG = 0;
    std::vector<std::vector<Segment>> seg_rows;
    bool simple = false;

    CoreCoord core_of(int64_t lx, int64_t ly) const {
        if (height) {
            if (col_major) {
                return CoreCoord(x0 + (ly / bh_grid), y0 + (ly % bh_grid));
            }
            return CoreCoord(x0 + (ly % bw), y0 + (ly / bw));
        }
        if (col_major) {
            return CoreCoord(x0 + ly, y0 + lx);
        }
        return CoreCoord(x0 + lx, y0 + ly);
    }
    std::pair<int64_t, int64_t> band_images(int64_t y) const {
        const int64_t yb = y - (y % bh);
        const int64_t first = (yb * sh) / HWp;
        const int64_t last = (std::min((yb + bh) * sh, NHW) - 1) / HWp;
        return {first, last - first + 1};
    }
};

// stop_at_lanes: return as soon as lanes_max is known, before its refusal (sharded_lanes_exceed).
ShardGeom shard_geom(const PlanInputs& in, bool stop_at_lanes = false) {
    check_inputs(in);
    ShardGeom s{
        in.N,
        in.HW,
        in.C,
        in.G,
        in.C / in.G,
        in.shard_h,
        in.shard_w,
        in.shard_x0,
        in.shard_y0,
        in.shard_bw,
        in.shard_bh,
        in.is_rm,
        in.height_sharded,
        in.col_major};
    const std::string kind = s.height ? "height-sharded" : "block-sharded";
    auto refuse = [&](const std::string& why) {
        gn_not_implemented(fmt::format("group_norm: {} input: {}", kind, why));
    };
    if (!in.shard_in_l1) {
        refuse("only L1 shards are supported");
    }
    if (in.shard_num_cores != s.bw * s.bh_grid) {
        refuse("the shard grid must be one rectangle");
    }
    if (s.height) {
        if (s.sw != s.C) {
            refuse(fmt::format("a height shard must hold all {} channels (shard width {})", s.C, s.sw));
        }
        s.gx = 1;
        s.gy = s.bw * s.bh_grid;
        s.lrow_along_x = !s.col_major;
    } else if (s.col_major) {
        s.gx = s.bh_grid;
        s.gy = s.bw;
        s.lrow_along_x = true;
    } else {
        s.gx = s.bw;
        s.gy = s.bh_grid;
        s.lrow_along_x = false;
    }
    s.HWp = s.is_rm ? s.HW : tt::round_up(s.HW, GN_TILE_DIM);
    s.NHW = s.N * s.HWp;
    TT_FATAL(s.sh > 0 && s.sw > 0 && s.HW > 0, "group_norm: empty shard or image");
    if (s.height && (s.gy - 1) * s.sh >= s.NHW) {
        refuse(fmt::format(
            "{} cores for {} shards of {} rows (sparse grid): every core of the shard grid must hold rows",
            s.gy,
            tt::div_up(s.NHW, s.sh),
            s.sh));
    }
    // The work list gives each core of the grid one shard; a layout with more shards than cores (several per core)
    // would leave rows or channels without work.
    if (s.gy * s.sh < s.NHW || s.gx * s.sw < s.C) {
        refuse(fmt::format(
            "shard {}x{} on a {}x{} grid covers {} of {} rows and {} of {} channels: more than one shard per core is "
            "not supported",
            s.sh,
            s.sw,
            s.gx,
            s.gy,
            std::min(s.gy * s.sh, s.NHW),
            s.NHW,
            std::min(s.gx * s.sw, s.C),
            s.C));
    }
    for (int64_t y = 0; y < s.gy; ++y) {
        s.vrows.push_back(std::min(s.sh, s.NHW - (y * s.sh)));
    }
    for (int64_t x = 0; x < s.gx; ++x) {
        s.vcols.push_back(std::min(s.sw, s.C - (x * s.sw)));
    }
    if (*std::min_element(s.vrows.begin(), s.vrows.end()) <= 0 ||
        *std::min_element(s.vcols.begin(), s.vcols.end()) <= 0) {
        refuse(fmt::format("shard {}x{} on a {}x{} grid leaves a core without data", s.sh, s.sw, s.gx, s.gy));
    }
    int64_t k = 1;
    if (s.is_rm) {
        const int64_t L = std::lcm(s.sw, GN_TILE_DIM);
        k = L / s.sw;
        s.W = L / GN_TILE_DIM;
    } else {
        s.W = s.sw / GN_TILE_DIM;
    }
    s.tr = GN_TILE_DIM * k;
    s.split_cols = s.sw % s.Cg == 0;
    s.cl_cols = s.split_cols ? 1 : s.gx;
    s.lanes_max = s.split_cols ? s.sw / s.Cg : s.G;
    if (stop_at_lanes) {
        return s;
    }
    if (s.lanes_max > MAX_GROUP_LANES) {
        refuse(fmt::format("{} groups per statistic unit exceed one tile row of group lanes", s.lanes_max));
    }
    std::vector<int64_t> band_starts{0};
    for (int64_t y = 1; y < s.gy; ++y) {
        if ((y * s.sh) % s.HWp == 0) {
            band_starts.push_back(y);
        }
    }
    s.bh = band_starts.size() > 1 ? band_starts[1] : s.gy;
    for (size_t i = 0; i < band_starts.size(); ++i) {
        const int64_t end = i + 1 < band_starts.size() ? band_starts[i + 1] : s.gy;
        if (end - band_starts[i] != s.bh) {
            refuse(fmt::format("image bands of unequal height (shard height {}, {} rows per image)", s.sh, s.HWp));
        }
    }
    s.unit_cores = s.bh * s.cl_cols;
    s.NU = 0;
    s.NSEG = 0;
    s.simple = true;
    for (int64_t y = 0; y < s.gy; ++y) {
        s.NU = std::max(s.NU, s.band_images(y).second);
        const int64_t r0 = y * s.sh, r1 = (y * s.sh) + s.vrows[y];
        std::vector<Segment> segs;
        for (int64_t n = r0 / s.HWp; n * s.HWp < r1; ++n) {
            segs.push_back({n, std::max(n * s.HWp, r0) - r0, std::min((n + 1) * s.HWp, r1) - r0});
        }
        s.NSEG = std::max<int64_t>(s.NSEG, static_cast<int64_t>(segs.size()));
        s.seg_rows.push_back(std::move(segs));
        if (s.vrows[y] % s.tr != 0) {
            s.simple = false;
        }
    }
    if (s.NSEG != 1) {
        s.simple = false;
    }
    return s;
}

Plan plan_sharded(const PlanInputs& in, int64_t gather_rows, bool sfpu_shift, bool map_aliased) {
    const ShardGeom s = shard_geom(in);
    const auto& fmt = in.fmt;
    const int64_t R = tt::div_up(gather_rows * s.unit_cores, GN_TILE_DIM);
    const int64_t out_shard_bytes =
        (in.in_place || in.output_allocated) ? 0 : tt::round_up(s.sh * s.sw * fmt.in_elem, L1_BANK_ALIGN);
    const int64_t l1_budget = static_cast<int64_t>(in.l1_budget) - out_shard_bytes;
    const int64_t rows_nominal = tt::div_up(s.sh, s.tr);

    Footprint common;
    common.W = s.W;
    common.R = R;
    common.is_rm = s.is_rm;
    common.has_gamma = in.has_gamma;
    common.has_beta = in.has_beta;
    common.map_period = s.sw;
    common.sharded = true;
    common.NU = s.NU;
    common.NSEG = s.NSEG;
    common.pilot_cols = s.cl_cols;
    common.sfpu_shift = sfpu_shift;
    common.map_aliased = map_aliased;
    const bool col_mask = s.is_rm && s.vcols.back() < s.sw;

    int64_t h_ops = 0, max_ring_rows = 0, stage_pages_rm = 0, fp_ops = 0;
    if (s.is_rm) {
        h_ops = rows_nominal;
        size_t n_staged = 0;
        for (int64_t y = 0; y < s.gy; ++y) {
            const auto pieces = rm_core_ops(s.seg_rows[y], s.tr, h_ops);
            int64_t ring_rows = 0;
            for (const uint32_t op : pieces.ops) {
                if ((op & args::OP_SKIP) == 0) {
                    ring_rows += op & args::OP_ROWS;
                }
            }
            max_ring_rows = std::max(max_ring_rows, ring_rows);
            n_staged = std::max(n_staged, pieces.staged.size());
        }
        stage_pages_rm = n_staged != 0 ? (static_cast<int64_t>(n_staged) + 1) * s.W : 0;
        Footprint f = common;
        f.T = h_ops * s.W;
        f.K_alloc = 0;
        f.stream = false;
        f.ring_pages = max_ring_rows * s.W;
        f.stage_pages = stage_pages_rm;
        fp_ops = footprint_bytes(f, fmt);
    }
    auto refuse = [&](const std::string& why) {
        gn_not_implemented(fmt::format("group_norm: {} input: {}", s.height ? "height-sharded" : "block-sharded", why));
    };

    int64_t rows_core = rows_nominal, h = 0, T = 0, B = 0, K_max = 0, K_alloc = 0, stage_pages = 0, footprint = 0;
    bool ops_path = false;
    if (!s.is_rm) {
        h = rows_core;
        T = h * s.W;
        B = 1;
        K_max = K_alloc = B;
        Footprint f = common;
        f.T = T;
        f.K_alloc = K_alloc;
        f.stream = false;
        footprint = footprint_bytes(f, fmt);
        ops_path = true;
    } else if (s.simple && s.sh % s.tr == 0 && fp_ops > l1_budget) {
        // The streamed chunks span the borrowed shard buffers exactly, so the shard height must be whole tile rows.
        // The largest chunk height that divides the shard's tile rows and leaves room for the static CBs.
        Footprint f = common;
        f.K_alloc = 0;
        f.stream = true;
        int64_t K_part = -1, f_fixed = 0, chunk_bytes = 0;
        for (h = gn_largest_divisor_at_most(rows_core, std::max<int64_t>(1, CHUNK_TILES_TARGET / s.W));;
             h = gn_largest_divisor_at_most(rows_core, h - 1)) {
            T = h * s.W;
            chunk_bytes = fmt.in_tile * T;
            f.T = T;
            f_fixed = footprint_bytes(f, fmt);
            K_part = gn_floor_div(l1_budget - f_fixed, chunk_bytes);
            if (K_part >= 0 || h == 1) {
                break;
            }
        }
        B = rows_core / h;
        if (K_part < 0) {
            refuse(
                fmt::format("the static CBs ({} B) exceed the L1 left beside the shards ({} B)", f_fixed, l1_budget));
        }
        K_max = K_part;
        K_alloc = std::min(K_part, B);
        f.K_alloc = K_alloc;
        f.stream = B > K_alloc;
        footprint = footprint_bytes(f, fmt);
        ops_path = false;
    } else {
        if (fp_ops > l1_budget) {
            refuse(fmt::format(
                "the fully resident ragged RM pieces ({} B) exceed the L1 left beside the shards ({} B)",
                fp_ops,
                l1_budget));
        }
        h = h_ops;
        T = h * s.W;
        B = tt::div_up(rows_core, h);
        K_max = K_alloc = B;
        footprint = fp_ops;
        stage_pages = stage_pages_rm;
        ops_path = true;
    }
    if (footprint > l1_budget) {
        refuse(fmt::format("the static CBs ({} B) exceed the L1 left beside the shards ({} B)", footprint, l1_budget));
    }

    Plan p;
    p.N = in.N;
    p.HW = in.HW;
    p.C = in.C;
    p.G = in.G;
    p.Ht = static_cast<uint32_t>(s.HWp / GN_TILE_DIM);
    p.Wt = static_cast<uint32_t>(s.C / GN_TILE_DIM);
    p.Cg = static_cast<uint32_t>(s.Cg);
    p.pad_hr = static_cast<uint32_t>(s.is_rm ? 0 : s.HW % GN_TILE_DIM);
    p.span_tiles = 0;
    p.gps = 0;
    p.S = static_cast<uint32_t>(s.gx);
    p.gx = static_cast<uint32_t>(s.gx);
    p.W = static_cast<uint32_t>(s.W);
    p.G_core = static_cast<uint32_t>(s.lanes_max);
    p.U = static_cast<uint32_t>(s.N * s.gx);
    p.P = static_cast<uint32_t>(s.gx * s.gy);
    p.cpi = static_cast<uint32_t>(s.unit_cores);
    p.h = static_cast<uint32_t>(h);
    p.T = static_cast<uint32_t>(T);
    p.R = static_cast<uint32_t>(R);
    p.rows_core_max = static_cast<uint32_t>(rows_core);
    p.B_max = static_cast<uint32_t>(B);
    p.K_max = static_cast<uint32_t>(std::max<int64_t>(0, K_max));
    p.K_alloc = static_cast<uint32_t>(K_alloc);
    p.stream = B > K_alloc;
    p.is_rm = s.is_rm;
    p.has_gamma = in.has_gamma;
    p.has_beta = in.has_beta;
    p.gamma_one = in.gamma_one;
    p.grid_x = in.grid_x;
    p.grid_y = in.grid_y;
    p.l1_budget = static_cast<uint64_t>(l1_budget);
    p.footprint = static_cast<uint64_t>(footprint);
    p.sharded = true;
    p.in_place = in.in_place;
    p.map_period = static_cast<uint32_t>(s.sw);
    p.NU = static_cast<uint32_t>(s.NU);
    p.NSEG = static_cast<uint32_t>(s.NSEG);
    p.ops_path = ops_path;
    p.stage_pages = ops_path ? static_cast<uint32_t>(stage_pages) : 0;
    p.col_mask = col_mask;
    p.mcast_row_major = s.split_cols ? s.lrow_along_x : !s.lrow_along_x;
    p.ring_pages = (s.is_rm && ops_path) ? static_cast<uint32_t>(max_ring_rows * s.W) : 0;
    p.pilot_cols = static_cast<uint32_t>(s.cl_cols);
    p.fmt = fmt;
    p.gather_rows = static_cast<uint32_t>(gather_rows);
    p.map_aliased = map_aliased;
    return p;
}

Plan plan_for(const PlanInputs& in, int64_t gather_rows, int64_t in_depth, bool sfpu_shift, bool map_aliased) {
    if (in.sharded) {
        TT_FATAL(!in.out_l1, "group_norm: a sharded input's output keeps the input's shard spec");
        // The output shard and the RM sticks are sized from the element bytes, which bfloat8_b does not have.
        TT_FATAL(
            in.fmt.in_elem > 0,
            "group_norm: a sharded input must be bfloat16 or float32 (bfloat8_b is TILE interleaved only)");
        TT_FATAL(!in.stats, "group_norm: mean / rstd run on an interleaved copy of a sharded input");
        return plan_sharded(in, gather_rows, sfpu_shift, map_aliased);
    }
    TT_FATAL(!map_aliased, "group_norm: the group map is aliased on sharded inputs only");
    return plan_interleaved(in, gather_rows, in_depth, sfpu_shift);
}

// Plan::map_aliased needs a gamma / beta map to share and exactly one collapse before the reader builds that map: a
// sharded core with one image segment. A geometry the sharded solve refuses is not eligible (the solve raises it).
bool map_alias_eligible(const PlanInputs& in) {
    if (!in.sharded || !in.has_gamma) {
        return false;
    }
    try {
        return shard_geom(in).NSEG == 1;
    } catch (const PlanNotImplemented&) {
        return false;
    }
}

Plan solve_uncached(const PlanInputs& in) {
    check_inputs(in);
    // The hi / lo moment combine runs for every input dtype: var = Q2/n - mean'^2 cancels by (var + mean'^2) / var,
    // and the pilot k is one sample, which can sit tens of std from its group's mean (conv outputs: image row 0 is
    // the border), so a tf32 combine leaves a bf16 group's variance ~2^-10 * mean'^2 / var off, or negative. Its
    // gathered pair (2 rows per unit core) falls back to 1 row when the pair does not fit.
    const bool exact = true;
    const std::vector<int64_t> choices{2, 1};
    // A TILE interleaved slice is never split below its span of whole groups, so a wide span (G = 2, C = 1760: one
    // 55-tile slice) can miss L1 at the minimum chunk with a double-buffered input stream. A single stream chunk
    // still runs: the ring is a FIFO the reader fills only as compute frees it, so it just stops overlapping the
    // DRAM read with compute. It is tried after every gather-rows choice at D_IN, so any shape that plans at D_IN
    // keeps that plan. RM streams through cb_input_rm (one ring chunk already) and a TILE shard has no ring.
    const std::vector<int64_t> depths =
        (in.sharded || in.is_rm) ? std::vector<int64_t>{D_IN} : std::vector<int64_t>{D_IN, D_IN_MIN};
    // A Float32 input takes the SFPU shift where some plan fits it, else the FPU shift: the SFPU shift's Float32
    // pilot rows add W * 2 KB, which pushes some wide slices (WH: C = 1400 G = 10, C = 2240 G = 2, ROW_MAJOR) off
    // every plan. The FPU shift is less accurate at a large mean, but refusing the shape would be worse. A sharded
    // Float32 input always takes the SFPU shift: the sharded kernels have no Float32 FPU-shift path.
    std::vector<bool> shifts{false};
    if (in.fmt.in_dtype == DataType::FLOAT32) {
        shifts = in.sharded ? std::vector<bool>{true} : std::vector<bool>{true, false};
    }
    // Last resort, after every choice above: the group map aliased onto cb_gamma_rows saves W bf16 tiles, at the cost
    // of building the gamma / beta maps only after the collapse. Shapes that plan without it keep their plan;
    // ineligible shapes raise the same refusal as without it.
    std::vector<bool> aliases{false};
    if (map_alias_eligible(in)) {
        aliases.push_back(true);
    }
    for (size_t a = 0; a < aliases.size(); ++a) {
        for (size_t s = 0; s < shifts.size(); ++s) {
            for (size_t d = 0; d < depths.size(); ++d) {
                for (size_t i = 0; i < choices.size(); ++i) {
                    try {
                        Plan p = plan_for(in, choices[i], depths[d], shifts[s], aliases[a]);
                        p.exact_moments = exact;
                        p.sfpu_shift = shifts[s];
                        return p;
                    } catch (const PlanNotImplemented&) {
                        if (a + 1 == aliases.size() && s + 1 == shifts.size() && d + 1 == depths.size() &&
                            i + 1 == choices.size()) {
                            throw;
                        }
                    }
                }
            }
        }
    }
    TT_THROW("group_norm: no gather-rows choice");
}

}  // namespace

uint64_t l1_cb_budget(const tt::tt_metal::IDevice* device, const tt::tt_metal::Buffer* exclude) {
    const auto& allocator = device->allocator();
    // The memory view's lowest allocated L1 block, which the allocator keeps without building the block table
    // (this runs on every op call): an absolute address, the view's offsets are from the base.
    const std::optional<tt::tt_metal::DeviceAddr> lowest = device->lowest_occupied_compute_l1_address();
    if (!lowest.has_value()) {
        return allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocatable_size_bytes;
    }
    const uint64_t base = allocator->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint64_t lowest_offset = *lowest > base ? *lowest - base : 0;
    const uint64_t excluded = exclude != nullptr ? exclude->address() : 0;  // smuggled-rta-ok: CB budget only
    if (exclude == nullptr || excluded != *lowest) {
        return lowest_offset;
    }
    // The excluded buffer is the lowest one: the next one up comes from the block table.
    const auto view = tt::tt_metal::detail::GetMemoryView(device, tt::tt_metal::BufferType::L1);
    uint64_t budget = view.total_bytes_per_bank;
    for (const auto& blk : view.block_table) {
        const auto allocated = blk.find("allocated");
        const auto address = blk.find("address");
        if (allocated == blk.end() || allocated->second != "yes" || address == blk.end()) {
            continue;
        }
        const uint64_t offset = std::stoull(address->second);
        if (offset == lowest_offset) {
            continue;
        }
        budget = std::min(budget, offset);
    }
    return budget;
}

namespace {

// A warm-up's solve: the budget it ran under and the free L1 its plan occupies.
struct BudgetSample {
    uint64_t budget = 0;
    uint64_t need = 0;
};

struct BudgetSignature {
    PlanInputs inputs;  // l1_budget zeroed
    uint64_t device_id = 0;
    std::vector<BudgetSample> samples;  // least recently compiled first
};

constexpr size_t MAX_SAMPLES_PER_SIGNATURE = 8;
constexpr size_t MAX_SIGNATURES = 64;

std::mutex& budget_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Most recently compiled first: only a compile records a budget (a program-cache hit does not), so a signature that
// keeps hitting the cache can still be evicted. Its capture then falls back to the live budget's cached program.
std::list<BudgetSignature>& budget_store() {
    static std::list<BudgetSignature> store;
    return store;
}

PlanInputs signature_of(const PlanInputs& in) {
    PlanInputs key = in;
    key.l1_budget = 0;
    key.out_l1 = false;
    key.in_place = false;
    key.output_allocated = false;
    key.l1_num_banks = 0;
    key.l1_alignment = 0;
    key.sharded = key.height_sharded = key.col_major = key.shard_in_l1 = false;
    key.shard_h = key.shard_w = key.shard_x0 = key.shard_y0 = 0;
    key.shard_bw = key.shard_bh = key.shard_num_cores = 0;
    return key;
}

std::list<BudgetSignature>::iterator find_signature(
    std::list<BudgetSignature>& store, const PlanInputs& key, uint64_t device_id) {
    return std::find_if(store.begin(), store.end(), [&](const BudgetSignature& s) {
        return s.device_id == device_id && s.inputs == key;
    });
}

}  // namespace

uint64_t plan_need(uint64_t budget, const Plan& plan) {
    const uint64_t taken_by_output = budget > plan.l1_budget ? budget - plan.l1_budget : 0;
    return plan.footprint + taken_by_output;
}

void record_budget(const PlanInputs& solved, uint64_t device_id, const Plan& plan, bool capturing) {
    if (capturing) {
        return;
    }
    const PlanInputs key = signature_of(solved);
    const BudgetSample sample{solved.l1_budget, plan_need(solved.l1_budget, plan)};
    const std::lock_guard<std::mutex> lock(budget_mutex());
    auto& store = budget_store();
    auto it = find_signature(store, key, device_id);
    if (it == store.end()) {
        store.push_front(BudgetSignature{key, device_id, {sample}});
        if (store.size() > MAX_SIGNATURES) {
            store.pop_back();
        }
        return;
    }
    store.splice(store.begin(), store, it);
    auto& samples = store.front().samples;
    const auto same =
        std::find_if(samples.begin(), samples.end(), [&](const BudgetSample& s) { return s.budget == sample.budget; });
    if (same != samples.end()) {
        // Programs that differ only in output placement share a budget. The budget is a candidate while any of them
        // fits: resolve_call then checks the need and the cached program of the variant it resolved.
        same->need = std::min(same->need, sample.need);
        std::rotate(same, same + 1, samples.end());
        return;
    }
    samples.push_back(sample);
    if (samples.size() > MAX_SAMPLES_PER_SIGNATURE) {
        samples.erase(samples.begin());
    }
}

StableBudget stable_budget(const PlanInputs& live, bool capturing, uint64_t device_id, uint32_t rank) {
    if (!capturing) {
        return {live.l1_budget, false, false, {}};
    }
    const PlanInputs key = signature_of(live);
    std::vector<BudgetSample> samples;
    {
        const std::lock_guard<std::mutex> lock(budget_mutex());
        auto& store = budget_store();
        const auto it = find_signature(store, key, device_id);
        if (it != store.end()) {
            samples = it->samples;
        }
    }
    if (samples.empty()) {
        // Nothing to hold steady: the caller tries the live budget, whose program must be in the program cache.
        return {
            live.l1_budget,
            false,
            true,
            fmt::format(
                "group_norm: no warm-up of this call was recorded before the trace capture and the program for the "
                "free L1 in the capture ({} B) is not in the program cache; run the call once outside the capture "
                "under the L1 occupancy the capture will see",
                live.l1_budget)};
    }
    uint64_t least_need = samples.front().need;
    std::vector<uint64_t> fitting;
    for (const BudgetSample& s : samples) {
        least_need = std::min(least_need, s.need);
        if (s.need <= live.l1_budget) {
            fitting.push_back(s.budget);
        }
    }
    std::sort(fitting.begin(), fitting.end(), std::greater<>());
    if (fitting.empty()) {
        return {
            live.l1_budget,
            false,
            true,
            fmt::format(
                "group_norm: free L1 in trace capture ({} B) is below the warmed plan's need ({} B); warm up under "
                "the L1 occupancy the capture will see",
                live.l1_budget,
                least_need)};
    }
    if (rank >= fitting.size()) {
        return {
            live.l1_budget,
            false,
            true,
            fmt::format(
                "group_norm: free L1 in trace capture ({} B) has no warmed plan whose program is in the program "
                "cache; warm up under the L1 occupancy the capture will see",
                live.l1_budget)};
    }
    return {fitting[rank], true, false, {}};
}

void reset_budget_store() {
    const std::lock_guard<std::mutex> lock(budget_mutex());
    budget_store().clear();
}

Formats formats_of(const Tensor& input, const std::optional<Tensor>& gamma, const std::optional<Tensor>& beta) {
    const std::optional<Tensor>& ref = gamma.has_value() ? gamma : beta;
    Formats f;
    f.in_dtype = input.dtype();
    f.aff_dtype = ref.has_value() ? ref->dtype() : DataType::BFLOAT16;
    f.aff_tile = ref.has_value() && ref->layout() == tt::tt_metal::Layout::TILE;
    f.in_bfp8 = f.in_dtype == DataType::BFLOAT8_B;
    f.aff_bfp8 = f.aff_dtype == DataType::BFLOAT8_B;
    f.in_tile = tt::tt_metal::tile_size(f.in_dtype);
    auto elem = [](DataType d) -> uint32_t {
        if (d == DataType::BFLOAT16) {
            return 2;
        }
        if (d == DataType::FLOAT32) {
            return 4;
        }
        return 0;
    };
    f.in_elem = elem(f.in_dtype);
    f.amap_dtype = f.aff_bfp8 ? DataType::BFLOAT16 : f.aff_dtype;
    f.amap_tile = tt::tt_metal::tile_size(f.amap_dtype);
    f.aff_elem = elem(f.amap_dtype);
    f.pilot_tile_stage = args::tile_stage_bytes(f.in_bfp8);
    f.aff_tile_stage = args::tile_stage_bytes(f.aff_bfp8);
    return f;
}

Plan solve_plan(const PlanInputs& inputs) {
    // Memo of solved plans, most recently used first, so a steady loop finds its plan at the front. The key holds the
    // free-L1 budget in bytes, which moves with every allocation pattern, so a long process meets an open-ended set of
    // keys: past MEMO_CAP the least recently used entry goes (a re-solve recomputes the same plan). Plans are returned
    // by value, so eviction never invalidates a caller's plan. The solve is scalar: no work split, core range or CB.
    constexpr size_t MEMO_CAP = 64;
    static std::mutex mutex;
    static std::list<std::pair<PlanInputs, Plan>> memo;
    const auto find_and_promote = [&]() -> const Plan* {
        for (auto it = memo.begin(); it != memo.end(); ++it) {
            if (it->first == inputs) {
                memo.splice(memo.begin(), memo, it);
                return &memo.front().second;
            }
        }
        return nullptr;
    };
    {
        const std::lock_guard<std::mutex> lock(mutex);
        if (const Plan* cached = find_and_promote(); cached != nullptr) {
            return *cached;
        }
    }
    Plan plan = solve_uncached(inputs);

    const std::lock_guard<std::mutex> lock(mutex);
    if (const Plan* cached = find_and_promote(); cached != nullptr) {
        return *cached;
    }
    memo.emplace_front(inputs, plan);
    if (memo.size() > MEMO_CAP) {
        memo.pop_back();
    }
    return plan;
}

std::optional<Plan> try_solve_plan(const PlanInputs& inputs) {
    try {
        return solve_plan(inputs);
    } catch (const PlanNotImplemented&) {
        return std::nullopt;
    }
}

bool sharded_lanes_exceed(const PlanInputs& inputs) {
    return inputs.sharded && shard_geom(inputs, /*stop_at_lanes=*/true).lanes_max > MAX_GROUP_LANES;
}

std::vector<CoreWork> distribute_work(const Plan& plan, const PlanInputs& inputs) {
    std::vector<CoreWork> work;
    if (!plan.sharded) {
        const uint32_t grid_x = plan.grid_x;
        auto coord = [grid_x](uint32_t c) { return CoreCoord(c % grid_x, c / grid_x); };
        const uint32_t U = plan.U, P = plan.P, cpi = plan.cpi, Ht = plan.Ht;
        if (U < P) {
            const uint32_t q = Ht / cpi, rem = Ht % cpi;
            work.reserve(static_cast<size_t>(U) * cpi);
            for (uint32_t c = 0; c < U * cpi; ++c) {
                const uint32_t unit = c / cpi, slot = c % cpi;
                CoreWork w;
                w.core = coord(c);
                w.unit_start = unit;
                w.num_blocks = 1;
                w.row_start = (slot * q) + std::min(slot, rem);
                w.rows_core = q + (slot < rem ? 1 : 0);
                w.is_root = slot == 0;
                w.slot = slot;
                w.root = coord(unit * cpi);
                work.push_back(std::move(w));
            }
        } else {
            const uint32_t base = U / P, extra = U % P;
            work.reserve(P);
            for (uint32_t c = 0; c < P; ++c) {
                CoreWork w;
                w.core = coord(c);
                w.unit_start = (c * base) + std::min(c, extra);
                w.num_blocks = base + (c < extra ? 1 : 0);
                w.row_start = 0;
                w.rows_core = Ht;
                w.is_root = true;
                w.slot = 0;
                w.root = coord(c);
                work.push_back(std::move(w));
            }
        }
        return work;
    }

    const ShardGeom s = shard_geom(inputs);
    const auto W = static_cast<int64_t>(plan.W);
    const int64_t h_ops = plan.is_rm ? tt::div_up(s.sh, s.tr) : 0;
    work.reserve(static_cast<size_t>(s.gx * s.gy));
    for (int64_t y = 0; y < s.gy; ++y) {
        const int64_t yb = y - (y % s.bh);
        const auto [n_first, n_img] = s.band_images(y);
        const auto& segs = s.seg_rows[y];
        std::vector<uint32_t> ops;
        std::vector<std::array<uint32_t, 3>> staged;
        uint32_t rm_credit_pages = 0;
        if (s.is_rm) {
            auto pieces = rm_core_ops(segs, s.tr, h_ops);
            int64_t full_rows = 0, skips = 0;
            for (const uint32_t op : pieces.ops) {
                if ((op & (args::OP_STAGED | args::OP_SKIP)) == 0) {
                    full_rows += op & args::OP_ROWS;
                }
                if ((op & args::OP_SKIP) != 0) {
                    ++skips;
                }
            }
            rm_credit_pages = static_cast<uint32_t>((full_rows + skips) * W);
            ops = std::move(pieces.ops);
            staged = std::move(pieces.staged);
        } else {
            // OP_PAD_END on the segment holding its image's last tile row (pad rows HW % 32..31): an image that
            // straddles cores is flagged on the core that ends it only.
            const int64_t r0 = y * s.sh;
            for (const auto& sg : segs) {
                const bool pad_end = plan.pad_hr != 0 && r0 + sg.b == (sg.image + 1) * s.HWp;
                ops.push_back(
                    static_cast<uint32_t>((sg.b - sg.a) / GN_TILE_DIM) | args::OP_SEG_END |
                    (pad_end ? args::OP_PAD_END : 0u));
            }
        }
        const int64_t rows_full = s.vrows[y] / s.tr;
        for (int64_t x = 0; x < s.gx; ++x) {
            const int64_t cx0 = s.split_cols ? x : 0;
            const int64_t xs = x * s.sw;
            const int64_t g_lo = (cx0 * s.sw) / s.Cg;
            int64_t last_ch = cx0 * s.sw;
            for (int64_t c = cx0; c < cx0 + s.cl_cols; ++c) {
                last_ch += s.vcols[c];
            }
            const int64_t slot = s.split_cols ? (y - yb) : ((y - yb) * s.gx) + x;
            CoreWork w;
            w.core = s.core_of(x, y);
            w.unit_start = static_cast<uint32_t>((segs[0].image * s.gx) + x);
            w.num_blocks = 1;
            w.row_start = 0;
            w.rows_core = static_cast<uint32_t>(rows_full);
            w.is_root = slot == 0;
            w.slot = static_cast<uint32_t>(slot);
            w.root = s.core_of(cx0, yb);
            w.xs = static_cast<uint32_t>(xs);
            w.vc = static_cast<uint32_t>(s.vcols[x]);
            w.l0 = static_cast<uint32_t>((xs / s.Cg) - g_lo);
            w.off0 = static_cast<uint32_t>(xs % s.Cg);
            w.g_unit = static_cast<uint32_t>(tt::div_up(last_ch, s.Cg) - g_lo);
            w.n_img = static_cast<uint32_t>(n_img);
            w.n_seg = static_cast<uint32_t>(segs.size());
            w.seg_img0 = static_cast<uint32_t>(segs[0].image - n_first);
            w.ops = ops;
            w.staged = staged;
            w.rm_credit_pages = rm_credit_pages;
            for (int64_t c = cx0; c < cx0 + s.cl_cols; ++c) {
                w.pilot_cores.push_back(s.core_of(c, yb));
            }
            w.w_valid = static_cast<uint32_t>(s.is_rm ? W : s.vcols[x] / GN_TILE_DIM);
            work.push_back(std::move(w));
        }
    }
    return work;
}

CoreRangeSet used_cores(const Plan& plan, const PlanInputs& inputs, size_t num_work) {
    if (plan.sharded) {
        return CoreRangeSet(CoreRange(
            CoreCoord(inputs.shard_x0, inputs.shard_y0),
            CoreCoord(inputs.shard_x0 + inputs.shard_bw - 1, inputs.shard_y0 + inputs.shard_bh - 1)));
    }
    std::vector<CoreRange> ranges;
    const size_t grid_x = plan.grid_x;
    const size_t full_rows = num_work / grid_x, rem = num_work % grid_x;
    if (full_rows > 0) {
        ranges.emplace_back(CoreCoord(0, 0), CoreCoord(grid_x - 1, full_rows - 1));
    }
    if (rem > 0) {
        ranges.emplace_back(CoreCoord(0, full_rows), CoreCoord(rem - 1, full_rows));
    }
    return CoreRangeSet(ranges).merge_ranges();
}

uint32_t staging_bytes(const Plan& plan) {
    const int64_t n_affine = (plan.has_gamma ? 1 : 0) + (plan.has_beta ? 1 : 0);
    return static_cast<uint32_t>(
        gn_staging_bytes(plan.W, plan.map_period, plan.is_rm, n_affine, plan.fmt, plan.sharded, plan.pilot_cols));
}

uint32_t input_ring_pages(const Plan& plan) {
    if (plan.ring_pages != 0) {
        return plan.ring_pages;
    }
    return static_cast<uint32_t>(gn_input_ring_pages(plan.T, plan.K_alloc, plan.stream, plan.is_rm, plan.in_depth));
}

}  // namespace ttnn::operations::normalization::group_norm::planner
