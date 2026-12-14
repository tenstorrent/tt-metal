// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm_planner.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <set>
#include <tuple>

#include <tt_stl/assert.hpp>
#include <tt-metalium/constants.hpp>

// aten_mm_program_descriptor.py's planner, branch for branch and with its arithmetic (Python floats are doubles).
namespace ttnn::operations::aten_mm::planner {

namespace {

using i64 = int64_t;

constexpr i64 TILE = tt::constants::TILE_HEIGHT;

// ---- Knobs of aten_mm_program_descriptor.py that only the planner reads ----
constexpr i64 K_CHUNK_TILES_MAX = 8;
constexpr i64 STRIDED_BUSIEST_PERCENT = 60;  // the blocking key's weight of a bank-strided block's tiles (see its use)
constexpr i64 STREAM_BYTES_MAX = 512 * 1024;
constexpr i64 OUT_BLOCK_TILES_MAX = 64;
constexpr i64 A_PANEL_BYTES_MAX = 256 * 1024;
constexpr i64 A_MCAST_MIN_SAVED_BYTES = 1024 * 1024;
constexpr i64 A_MCAST_SLICE_BYTES_MIN = 32 * 1024;
constexpr i64 A_PANEL_2D_BYTES_MAX = 512 * 1024;
constexpr i64 B_PANEL_BYTES_MAX = 384 * 1024;
constexpr i64 MCAST_2D_L1_BYTES_MAX = 1152 * 1024;
constexpr i64 OUT_BLOCK_2D_TILES_MAX = 128;
constexpr i64 B_MCAST_SLICES_MAX = 4;
constexpr i64 A_MCAST_2D_SLICES_MAX = 8;
constexpr i64 B_MCAST_MIN_SAVED_BYTES = 1024 * 1024;
constexpr double A_INJECTOR_BYTES_PER_NS = 30.0;
constexpr i64 A_STREAM_SLICE_BYTES = 96 * 1024;
constexpr i64 A_STREAM_DEPTH = 3;
constexpr i64 B_PANEL_STREAM_BYTES_MAX = 768 * 1024;
constexpr i64 MCAST_2D_GRID_DIM_MAX = 16;
constexpr i64 K_STREAM_WINDOW_TILES_MAX = 8;
constexpr i64 K_STREAM_A_DEPTH = 3;
constexpr i64 K_STREAM_B_DEPTH = 3;
constexpr i64 K_STREAM_N_SUBBLOCKS_MAX = 64;
constexpr i64 K_STREAM_M_SUBBLOCKS_MAX = 64;
// The K-streamed map's time model (kstream_time_ns), calibrated on bh p150b (2026-12-13; bfloat16 HiFi3 and bfloat4_b
// LoFi blockings, within ~10%): per K tile of a block, the slowest of the core's matmul (a tile product
// K_STREAM_TILE_PRODUCT_NS by fidelity: HiFi3 40 ns, 89% of the matrix unit's peak), its intake of the block's A and B
// tiles (K_STREAM_RX_TILE_NS + K_STREAM_RX_NS_PER_BYTE per tile), its block-row's A injector and its block-column's B
// injector (each reads its window from DRAM and multicasts it at K_STREAM_INJECT_BYTES_PER_NS); plus each K window's
// ring handshakes and each block's downcast.
constexpr double K_STREAM_TILE_PRODUCT_NS[4] = {15.0, 27.0, 40.0, 53.0};  // LoFi, HiFi2, HiFi3, HiFi4
constexpr double K_STREAM_RX_TILE_NS = 20.0;
constexpr double K_STREAM_RX_NS_PER_BYTE = 0.037;
constexpr double K_STREAM_INJECT_BYTES_PER_NS = 14.5;
constexpr double K_STREAM_BLOCK_TILE_NS = 60.0;
constexpr double K_STREAM_WINDOW_NS = 1000.0;
constexpr double K_STREAM_WRITER_BLOCK_TILE_NS = 400.0;  // the writer B ring's per-block output store
constexpr double K_STREAM_WRITER_RX_FACTOR = 1.15;       // the writer's B intake next to its output stores
constexpr double K_STREAM_WINDOW_MIN_NS = 3400.0;        // the writer B ring's shortest window cycle
constexpr double K_STREAM_DRAM_BYTES_PER_NS = 450.0;
// bfloat16 B (tile_b == tile_a) has its own calibration (bh p150b, 2026-12-13: 12 bfloat16 shapes x HiFi3 / HiFi2, the
// model's top 4 blockings x both B-ring placements; its pick is within 7% of the measured best, 0.4% on average): both
// rings on the reader share their injection over the ring slots' senders (a core injecting both does so in turn), the
// writer's B intake is K_STREAM_BF16_WRITER_RX_FACTOR slower and its output stores cost less than block-float's, a
// window costs K_STREAM_BF16_WINDOW_NS, and the last wave's output store follows its compute.
constexpr double K_STREAM_BF16_WRITER_RX_FACTOR = 1.2;
constexpr double K_STREAM_BF16_WRITER_BLOCK_TILE_NS = 200.0;
constexpr double K_STREAM_BF16_WINDOW_NS = 500.0;
constexpr double K_STREAM_STORE_BYTES_PER_NS = 340.0;  // every core storing its block at once
// The 1D A ring's intake: every core receives its block-row's whole A panel, bm tiles a K step, at about this many ns
// a bfloat16 tile (16-row blocks at 512 rows, us / A tiles a core: bfloat4_b K 5120 in_proj_qkv 299.5 / 2560, q 307.6
// / 2560; bfloat16 Llama-3.2-3B o 184 / 1536, down 504 / 4096).
constexpr double A_RING_1D_A_TILE_NS = 120.0;
constexpr double BLOCKING_TILE_PRODUCT_NS = 44.0;
constexpr double BLOCKING_DRAM_BYTES_PER_NS = 470.0;
constexpr double DRAM_AWARE_MIN_GAIN = 1.1;
constexpr double DRAM_AWARE_MIN_NS = 20000.0;
constexpr i64 K_SLICE_MIN_TILES = 8;
constexpr i64 GATHER_TILES_MAX = 64;
constexpr i64 DEST_TILES_FP32_HALF_SYNC = 4;
constexpr i64 DEST_TILES_FP32_FULL_SYNC = 8;
constexpr double FP32_TILE_FIXED_US = 0.26;
constexpr i64 FP32_GATHER_TILES_MAX = 128;
constexpr double FP32_SPLIT_MIN_GAIN = 1.1;
constexpr i64 FP32_FAN_IN_MAX = 16;
constexpr double FP32_FOLD_US = 0.12;
constexpr double FP32_HOP_US = 0.5;
constexpr double FP32_INCAST_BYTES_PER_US = 90000.0;
constexpr double FP32_PACK_STORE_US = 2.0;
constexpr double FP32_STREAM_TILE_US = 0.7;
constexpr double FP32_DRAM_BYTES_PER_US = 350000.0;
constexpr double FP32_A_MCAST_US = 4.0;
constexpr i64 FP32_SPLIT_K_CHUNK_TILES_MAX = 1;
constexpr i64 FP32_B_WINDOW_TILES = 4;
constexpr double FP32_SEGMENT_US = 1.0;
constexpr double FP32_STREAM_K_STARTUP_US = 3.0;
constexpr double FP32_ROW_SPLIT_MIN_GAIN = 1.1;
constexpr i64 FP32_BYTES_PER_DATUM = 4;

// FP32_SFPU_TILE_COST: us per tile product by bn (the SFPU kernel the block selects).
double fp32_sfpu_tile_cost(i64 bn) {
    switch (bn) {
        case 1: return 6.1;
        case 2: return 3.8;
        case 3: return 4.6;
        default: return 2.7;
    }
}

i64 ceil_div(i64 n, i64 d) { return (n + d - 1) / d; }

// The Python's MatmulGeometry over PlanInputs.
struct Geometry {
    const PlanInputs& in;
    i64 kt() const { return in.tensor_k_tiles; }
    i64 nt() const { return in.tensor_n_tiles; }
    i64 mt() const { return in.group_m_tiles(); }
    i64 groups() const { return in.batch_groups(); }
    i64 m_tile_rows(i64 m) const {
        if (m >= mt()) {
            return 0;
        }
        const i64 per_image = in.m_tiles_per_image;
        return m % per_image == per_image - 1 ? static_cast<i64>(in.m_rows_last) : TILE;
    }
    i64 max_block_rows(i64 bm) const {
        const i64 num_blocks_m = ceil_div(mt(), bm);
        const i64 per_image = in.m_tiles_per_image;
        const i64 period = per_image / std::gcd(bm, per_image);
        std::set<i64> candidates;
        for (i64 mb = 0; mb < std::min(num_blocks_m, period + 1); ++mb) {
            candidates.insert(mb);
        }
        candidates.insert(num_blocks_m - 1);
        i64 best = 0;
        for (const i64 mb : candidates) {
            i64 rows = 0;
            for (i64 i = 0; i < bm; ++i) {
                rows += m_tile_rows(mb * bm + i);
            }
            best = std::max(best, rows);
        }
        return best;
    }
};

bool block_fits(Regime regime, i64 bm, i64 bn, i64 dest_tiles) {
    if (regime == Regime::Fp32SfpuRank1) {
        return bn * (bm + 1) <= dest_tiles;
    }
    return bm * bn <= OUT_BLOCK_TILES_MAX;
}

struct KChunking {
    i64 k_chunk_tiles, num_k_chunks, last_k_chunk_tiles;
};

// k_chunk_max 0: K_CHUNK_TILES_MAX (the Python's None).
KChunking choose_k_chunking(i64 core_k_tiles, i64 bm, i64 bn, i64 tile_a, i64 tile_b, i64 k_chunk_max) {
    const i64 window_bytes_per_k_tile = (A_CHUNK_DEPTH * bm * tile_a) + (B_CHUNK_DEPTH * bn * tile_b);
    const i64 cap_max = k_chunk_max == 0 ? K_CHUNK_TILES_MAX : k_chunk_max;
    const i64 k_chunk_cap = std::max<i64>(1, std::min(cap_max, STREAM_BYTES_MAX / window_bytes_per_k_tile));
    const i64 num_k_chunks = ceil_div(core_k_tiles, k_chunk_cap);
    const i64 k_chunk_tiles = ceil_div(core_k_tiles, num_k_chunks);
    const i64 windows = ceil_div(core_k_tiles, k_chunk_tiles);
    return {k_chunk_tiles, num_k_chunks, core_k_tiles - ((windows - 1) * k_chunk_tiles)};
}

i64 a_panel_bytes(i64 bm, i64 core_k_tiles, i64 bn, i64 tile_a, i64 tile_b, i64 k_chunk_max) {
    const KChunking c = choose_k_chunking(core_k_tiles, bm, bn, tile_a, tile_b, k_chunk_max);
    return c.num_k_chunks * bm * c.k_chunk_tiles * tile_a;
}

bool a_mcast_applies(i64 num_blocks, i64 num_grid_cores, i64 num_blocks_n, i64 panel_bytes) {
    const i64 num_block_rows = num_blocks / num_blocks_n;
    const i64 saved_bytes = num_block_rows * (num_blocks_n - 1) * panel_bytes;
    return num_blocks <= num_grid_cores && num_blocks_n > 1 && panel_bytes <= A_PANEL_BYTES_MAX &&
           saved_bytes >= A_MCAST_MIN_SAVED_BYTES;
}

i64 a_mcast_slices(i64 num_k_chunks, i64 panel_bytes, i64 slices_max) {
    return std::max<i64>(1, std::min({slices_max, num_k_chunks, panel_bytes / A_MCAST_SLICE_BYTES_MIN}));
}

Orientation mcast_2d_orientation(i64 num_blocks_m, i64 num_blocks_n, i64 grid_x, i64 grid_y) {
    if (num_blocks_n <= grid_x && num_blocks_m <= grid_y) {
        return Orientation::NM;
    }
    if (num_blocks_m <= grid_x && num_blocks_n <= grid_y) {
        return Orientation::MN;
    }
    return Orientation::None;
}

bool mcast_2d_topology(i64 batch_groups, i64 num_blocks_m, i64 num_blocks_n, i64 grid_x, i64 grid_y, i64 b_panel) {
    return batch_groups == 1 && num_blocks_m > 1 && num_blocks_n > 1 &&
           mcast_2d_orientation(num_blocks_m, num_blocks_n, grid_x, grid_y) != Orientation::None &&
           num_blocks_n * (num_blocks_m - 1) * b_panel >= B_MCAST_MIN_SAVED_BYTES;
}

bool mcast_2d_applies(
    i64 batch_groups,
    i64 num_blocks_m,
    i64 num_blocks_n,
    i64 grid_x,
    i64 grid_y,
    i64 a_panel,
    i64 b_panel,
    i64 block_bytes) {
    return mcast_2d_topology(batch_groups, num_blocks_m, num_blocks_n, grid_x, grid_y, b_panel) &&
           a_panel <= A_PANEL_2D_BYTES_MAX && b_panel <= B_PANEL_BYTES_MAX &&
           a_panel + b_panel + block_bytes <= MCAST_2D_L1_BYTES_MAX;
}

struct StreamPlan {
    i64 slice_rows, depth;
};

std::optional<StreamPlan> mcast_2d_stream_plan(
    i64 bm,
    i64 bn,
    i64 kt,
    i64 out_subblock_h,
    i64 tile_a,
    i64 tile_b,
    i64 tile_out,
    i64 tile_fp32,
    i64 bias_tile_bytes) {
    const i64 b_panel = kt * bn * tile_b;
    if (b_panel > B_PANEL_STREAM_BYTES_MAX) {
        return std::nullopt;
    }
    const i64 row_bytes = kt * tile_a;
    const i64 target_rows =
        std::min(bm, out_subblock_h * std::max<i64>(1, A_STREAM_SLICE_BYTES / (out_subblock_h * row_bytes)));
    // A_STREAM_DEPTH_FIRST: depth outer, slice rows inner (no re-sort).
    for (i64 depth = std::max<i64>(2, A_STREAM_DEPTH); depth > 1; --depth) {
        for (i64 slice_rows = target_rows; slice_rows > 0; slice_rows -= out_subblock_h) {
            i64 fixed = b_panel + (OUT_STREAM_DEPTH_SLICES * slice_rows * bn * tile_out);
            if (bias_tile_bytes != 0) {
                fixed += (slice_rows * bn * tile_fp32) + (bn * bias_tile_bytes);
            }
            if (fixed + (depth * slice_rows * row_bytes) <= MCAST_2D_L1_BYTES_MAX) {
                return StreamPlan{slice_rows, depth};
            }
        }
    }
    return std::nullopt;
}

struct KStreamPlan {
    i64 k_chunk_tiles, a_depth, b_depth, n_subblocks, m_subblocks = 1;
    Orientation orientation = Orientation::None;
};

std::optional<KStreamPlan> mcast_2d_kstream_plan(
    i64 bm,
    i64 bn,
    i64 kt,
    i64 tile_a,
    i64 tile_b,
    i64 tile_out,
    i64 tile_fp32,
    i64 bias_tile_bytes,
    i64 n_subblocks,
    i64 m_subblocks = 1) {
    if (bm * bn > OUT_BLOCK_TILES_MAX) {
        return std::nullopt;
    }
    const i64 bias_depth = n_subblocks * m_subblocks > 1 ? BIAS_DEPTH_BLOCKS : 1;
    const i64 fixed = (bm * bn * (tile_fp32 + (OUT_BLOCK_DEPTH * tile_out))) + (bias_depth * bn * bias_tile_bytes);
    const i64 per_k_tile = (K_STREAM_A_DEPTH * bm * tile_a) + (K_STREAM_B_DEPTH * bn * tile_b);
    const i64 room = MCAST_2D_L1_BYTES_MAX - fixed;
    // Python floor division (room may be negative).
    const i64 fit = room >= 0 ? room / per_k_tile : -ceil_div(-room, per_k_tile);
    const i64 k_cap = std::min({K_STREAM_WINDOW_TILES_MAX, kt, fit});
    if (k_cap < 1) {
        return std::nullopt;
    }
    return KStreamPlan{
        ceil_div(kt, ceil_div(kt, k_cap)), K_STREAM_A_DEPTH, K_STREAM_B_DEPTH, n_subblocks, m_subblocks};
}

i64 mcast_2d_chunk_rows(i64 bm, i64 out_subblock_h, i64 num_slices) {
    const i64 units = bm / out_subblock_h;
    i64 best = 0;
    for (i64 s = 0; s < num_slices; ++s) {
        best = std::max(best, ((s + 1) * units / num_slices) - (s * units / num_slices));
    }
    return best * out_subblock_h;
}

std::pair<i64, i64> choose_subblock(i64 bm, i64 bn, i64 dest_tiles) {
    std::pair<i64, i64> best{1, 1};
    for (i64 h = 1; h <= bm; ++h) {
        if (bm % h != 0) {
            continue;
        }
        for (i64 w = 1; w <= bn; ++w) {
            if (bn % w != 0 || h * w > dest_tiles) {
                continue;
            }
            if (std::make_pair(h * w, w) > std::make_pair(best.first * best.second, best.second)) {
                best = {h, w};
            }
        }
    }
    return best;
}

double fidelity_phases(tt::tt_metal::MathFidelity math_fidelity) {
    switch (math_fidelity) {  // MATH_FIDELITY_PHASES, HiFi4 for anything else
        case tt::tt_metal::MathFidelity::LoFi: return 1.0;
        case tt::tt_metal::MathFidelity::HiFi2: return 2.0;
        case tt::tt_metal::MathFidelity::HiFi3: return 3.0;
        default: return 4.0;
    }
}

double block_compute_ns(i64 block_tiles, i64 tensor_k_tiles, tt::tt_metal::MathFidelity math_fidelity) {
    return static_cast<double>(block_tiles * tensor_k_tiles) * BLOCKING_TILE_PRODUCT_NS *
           fidelity_phases(math_fidelity) / 4.0;
}

// dram_crossing_bytes: every operand tile that crosses DRAM, at its own page size (A, B and the output tiles are all
// the same size in bfloat16 and float32; a block-float B's are smaller).
double blocking_cost_ns(i64 busiest_tiles, i64 tensor_k_tiles, i64 dram_crossing_bytes) {
    return (static_cast<double>(busiest_tiles * tensor_k_tiles) * BLOCKING_TILE_PRODUCT_NS) +
           (static_cast<double>(dram_crossing_bytes) / BLOCKING_DRAM_BYTES_PER_NS);
}

double fp32_tile_us(const Geometry& g, i64 bm, i64 bn) {
    const double row_share = static_cast<double>(g.max_block_rows(bm)) / static_cast<double>(bm * TILE);
    return (fp32_sfpu_tile_cost(bn) * row_share) + (FP32_TILE_FIXED_US * (1.0 - row_share));
}

double fp32_split_us(
    i64 num_k_slices, i64 fan_in, i64 k_slice_tiles, i64 tensor_k_tiles, i64 block_tiles, double block_ktile_us) {
    const CombineTree& tree = combine_tree(static_cast<uint32_t>(num_k_slices), static_cast<uint32_t>(fan_in));
    const double partial_bytes = static_cast<double>(block_tiles * TILE * TILE * FP32_BYTES_PER_DATUM);
    std::vector<double> finish(num_k_slices, 0.0);
    for (i64 s = 0; s < num_k_slices; ++s) {
        const i64 tiles = s < num_k_slices - 1 ? k_slice_tiles : tensor_k_tiles - ((num_k_slices - 1) * k_slice_tiles);
        double t = static_cast<double>(tiles) * block_ktile_us;
        const auto& children = tree.children[s];
        if (!children.empty()) {
            const auto n = static_cast<double>(children.size());
            double slowest = finish[children.front()];
            for (const uint32_t c : children) {
                slowest = std::max(slowest, finish[c]);
            }
            const double landed = slowest + FP32_HOP_US + (n * partial_bytes / FP32_INCAST_BYTES_PER_US);
            t = std::max(t, landed) + (n * static_cast<double>(block_tiles) * FP32_FOLD_US);
        }
        finish[s] = t;
    }
    return finish.back() + FP32_PACK_STORE_US;
}

struct StreamKCost {
    double finish_us;
    i64 busiest_units;
    i64 max_children;
};

StreamKCost fp32_stream_k_us(i64 num_blocks, i64 kt, i64 num_grid_cores, i64 block_tiles, double block_ktile_us) {
    const auto runs = stream_k_runs(static_cast<uint32_t>(num_blocks * kt), static_cast<uint32_t>(num_grid_cores));
    std::map<std::pair<uint32_t, uint32_t>, double> seg_end;
    std::vector<double> finish;
    finish.reserve(runs.size());
    for (uint32_t rank = 0; rank < runs.size(); ++rank) {
        double t = 0.0;
        const auto segs = stream_k_segments(runs[rank].first, runs[rank].second, static_cast<uint32_t>(kt));
        for (uint32_t i = 0; i < segs.size(); ++i) {
            const auto [blk, k0, k1] = segs[i];
            t += (static_cast<double>(k1 - k0) * block_ktile_us) + (i > 0 ? FP32_SEGMENT_US : 0.0);
            seg_end[{rank, i}] = t;
        }
        finish.push_back(t);
    }
    const double partial_bytes = static_cast<double>(block_tiles * TILE * TILE * FP32_BYTES_PER_DATUM);
    i64 max_children = 0;
    for (const auto& [blk, ps] : stream_k_pieces(runs, static_cast<uint32_t>(kt))) {
        if (ps.size() < 2) {
            continue;
        }
        const auto [r_k0, r_k1, root, root_seg] = ps.front();
        const auto n = static_cast<i64>(ps.size() - 1);
        max_children = std::max(max_children, n);
        double latest = 0.0;
        bool first = true;
        for (size_t j = 1; j < ps.size(); ++j) {
            const auto [c_k0, c_k1, c_rank, c_seg] = ps[j];
            const double e = seg_end.at({c_rank, c_seg});
            latest = first ? e : std::max(latest, e);
            first = false;
        }
        const double landed =
            latest + FP32_HOP_US + (static_cast<double>(n) * partial_bytes / FP32_INCAST_BYTES_PER_US);
        finish[root] = std::max(
            finish[root],
            std::max(seg_end.at({root, root_seg}), landed) + (static_cast<double>(n * block_tiles) * FP32_FOLD_US));
    }
    i64 busiest = 0;
    for (const auto& run : runs) {
        busiest = std::max<i64>(busiest, run.second);
    }
    return {
        *std::max_element(finish.begin(), finish.end()) + FP32_STREAM_K_STARTUP_US + FP32_PACK_STORE_US,
        busiest,
        max_children};
}

double fp32_dram_us(const Geometry& g, i64 bm, i64 bn, bool a_shared, i64 tile_bytes) {
    const i64 num_blocks_m = ceil_div(g.mt(), bm);
    const i64 num_blocks_n = ceil_div(g.nt(), bn);
    const i64 a_tiles = g.mt() * g.kt() * (a_shared ? 1 : num_blocks_n);
    const i64 b_tiles = num_blocks_m * g.kt() * g.nt();
    const i64 c_tiles = g.mt() * g.nt();
    return static_cast<double>(g.groups() * (a_tiles + b_tiles + c_tiles) * tile_bytes) / FP32_DRAM_BYTES_PER_US;
}

double fp32_plan_us(double compute_us, i64 core_b_tiles, double dram_us, bool a_shared) {
    return std::max(
        {compute_us + (a_shared ? FP32_A_MCAST_US : 0.0),
         static_cast<double>(core_b_tiles) * FP32_STREAM_TILE_US,
         dram_us});
}

i64 fp32_k_chunk_max(i64 bn, bool split) {
    if (split) {
        return FP32_SPLIT_K_CHUNK_TILES_MAX;
    }
    return std::max<i64>(1, FP32_B_WINDOW_TILES / bn);
}

double fp32_first_window_us(
    i64 num_units, i64 units_per_core, double a_tiles_per_window, i64 b_tiles_per_window, i64 tile_bytes) {
    const i64 cores = ceil_div(num_units, units_per_core);
    return static_cast<double>(cores) * (a_tiles_per_window + static_cast<double>(b_tiles_per_window)) *
           static_cast<double>(tile_bytes) / FP32_DRAM_BYTES_PER_US;
}

i64 fp32_row_align(i64 bn) { return bn == 4 ? 1 : (bn == 2 ? 2 : 4); }

i64 slab_valid_rows(const std::vector<i64>& tile_rows, i64 lo, i64 hi) {
    i64 total = 0;
    for (size_t i = 0; i < tile_rows.size(); ++i) {
        const i64 base = static_cast<i64>(i) * TILE;
        total += std::max<i64>(0, std::min(hi - base, tile_rows[i]) - std::max<i64>(lo - base, 0));
    }
    return total;
}

i64 slab_a_tiles(const std::vector<i64>& tile_rows, i64 lo, i64 hi) {
    i64 count = 0;
    for (size_t i = 0; i < tile_rows.size(); ++i) {
        const i64 base = static_cast<i64>(i) * TILE;
        if (tile_rows[i] > 0 && lo < base + TILE && hi > base) {
            ++count;
        }
    }
    return count;
}

std::optional<std::vector<i64>> slab_bounds(const std::vector<i64>& tile_rows, i64 num_slabs, i64 align) {
    const i64 total = std::accumulate(tile_rows.begin(), tile_rows.end(), i64{0});
    std::vector<i64> bounds{0};
    for (i64 s = 1; s < num_slabs; ++s) {
        const i64 target = ((2 * s * total) + num_slabs) / (2 * num_slabs);
        i64 acc = 0;
        bool placed = false;
        for (size_t i = 0; i < tile_rows.size(); ++i) {
            const i64 v = tile_rows[i];
            if (target < acc + v) {
                const i64 nearest = ((2 * (target - acc)) + align) / (2 * align) * align;
                bounds.push_back((static_cast<i64>(i) * TILE) + std::min(nearest, v));
                placed = true;
                break;
            }
            acc += v;
        }
        if (!placed) {
            return std::nullopt;
        }
    }
    bounds.push_back(static_cast<i64>(tile_rows.size()) * TILE);
    i64 present = 0;
    for (const i64 v : tile_rows) {
        present += v > 0 ? 1 : 0;
    }
    const i64 present_end = TILE * present;
    for (size_t j = 0; j + 1 < bounds.size(); ++j) {
        const i64 lo = bounds[j];
        const i64 hi = bounds[j + 1];
        if (slab_valid_rows(tile_rows, lo, hi) == 0 || std::min(hi, present_end) - lo > TILE) {
            return std::nullopt;
        }
    }
    return bounds;
}

struct RowSplitPriced {
    double cost, compute;
    std::vector<std::vector<uint32_t>> bounds;
};

std::optional<RowSplitPriced> fp32_row_split_plan(const Geometry& g, i64 bm, i64 bn, i64 num_slabs, i64 tile_bytes) {
    const i64 kt = g.kt();
    const i64 num_blocks_m = ceil_div(g.mt(), bm);
    const i64 num_blocks_n = ceil_div(g.nt(), bn);
    const i64 align = fp32_row_align(bn);
    RowSplitPriced out{};
    i64 rows_max = 0;
    i64 a_tiles = 0;
    for (i64 m_block = 0; m_block < num_blocks_m; ++m_block) {
        std::vector<i64> tile_rows(bm);
        for (i64 i = 0; i < bm; ++i) {
            tile_rows[i] = g.m_tile_rows((m_block * bm) + i);
        }
        const auto b = slab_bounds(tile_rows, num_slabs, align);
        if (!b.has_value()) {
            return std::nullopt;
        }
        for (size_t j = 0; j + 1 < b->size(); ++j) {
            rows_max = std::max(rows_max, slab_valid_rows(tile_rows, (*b)[j], (*b)[j + 1]));
            a_tiles += slab_a_tiles(tile_rows, (*b)[j], (*b)[j + 1]);
        }
        out.bounds.emplace_back(b->begin(), b->end());
    }
    out.compute = static_cast<double>(kt * bn) *
                  (FP32_TILE_FIXED_US + (static_cast<double>(rows_max) / static_cast<double>(TILE) *
                                         (fp32_sfpu_tile_cost(bn) - FP32_TILE_FIXED_US)));
    const i64 dram_tiles =
        (g.groups() * num_blocks_n * kt * (a_tiles + (num_blocks_m * num_slabs * bn))) + (g.groups() * g.mt() * g.nt());
    const double dram = static_cast<double>(dram_tiles * tile_bytes) / FP32_DRAM_BYTES_PER_US;
    const i64 k_chunk = std::min(kt, fp32_k_chunk_max(bn, false));
    const i64 num_units = g.groups() * num_blocks_n * num_blocks_m * num_slabs;
    const double fill = fp32_first_window_us(
        num_units,
        1,
        static_cast<double>(k_chunk * a_tiles) / static_cast<double>(num_blocks_m * num_slabs),
        k_chunk * bn,
        tile_bytes);
    out.cost = fill + FP32_PACK_STORE_US + fp32_plan_us(out.compute, kt * bn, dram, false);
    return out;
}

// choose_fp32_plan's pick: (bm, bn, Gk, k_slice_tiles, fan_in, stream_k).
struct Fp32Plan {
    i64 bm, bn, gk, slice_tiles, fan_in;
    bool stream_k;
};

// The fp32 planner's a_shared: whether the A multicast serves a plan.
struct Fp32AShared {
    const Geometry& g;
    i64 num_grid_cores, tile_a, tile_b;
    bool operator()(i64 bm, i64 bn, i64 units, i64 core_k_tiles) const {
        const i64 panel =
            a_panel_bytes(bm, core_k_tiles, bn, tile_a, tile_b, fp32_k_chunk_max(bn, core_k_tiles < g.kt()));
        return a_mcast_applies(units, num_grid_cores, ceil_div(g.nt(), bn), panel);
    }
};

Fp32Plan choose_fp32_plan(
    const Geometry& g,
    i64 num_grid_cores,
    i64 dest_tiles,
    std::pair<i64, i64> unsplit_block,
    const Fp32AShared& a_shared,
    i64 tile_bytes) {
    const i64 kt = g.kt();
    const i64 mt = g.mt();
    const i64 nt = g.nt();
    auto blocks = [&](i64 bm, i64 bn) { return g.groups() * ceil_div(mt, bm) * ceil_div(nt, bn); };
    const auto [bm0, bn0] = unsplit_block;
    const i64 nb0 = blocks(bm0, bn0);
    const i64 waves0 = ceil_div(nb0, num_grid_cores);
    const bool shared0 = a_shared(bm0, bn0, nb0, kt);
    const double unsplit_us = fp32_plan_us(
        static_cast<double>(waves0 * bm0 * bn0 * kt) * fp32_tile_us(g, bm0, bn0),
        waves0 * kt * bn0,
        fp32_dram_us(g, bm0, bn0, shared0, tile_bytes),
        shared0);
    using Key = std::tuple<double, double, i64, i64, i64, i64>;
    std::optional<std::pair<Key, Fp32Plan>> best;
    for (i64 bm = 1; bm <= mt; ++bm) {
        for (i64 bn = 1; bn <= nt; ++bn) {
            if (!block_fits(Regime::Fp32SfpuRank1, bm, bn, dest_tiles)) {
                continue;
            }
            const i64 nb = blocks(bm, bn);
            if (2 * nb > num_grid_cores) {
                continue;
            }
            const double block_us = static_cast<double>(bm * bn) * fp32_tile_us(g, bm, bn);
            std::set<i64> seen;
            for (i64 gk_try = 2; gk_try <= std::min(num_grid_cores / nb, kt); ++gk_try) {
                const i64 slice_tiles = ceil_div(kt, gk_try);
                const i64 gk = ceil_div(kt, slice_tiles);
                if (gk < 2 || seen.contains(gk)) {
                    continue;
                }
                seen.insert(gk);
                const bool shared = a_shared(bm, bn, nb * gk, slice_tiles);
                const double dram_us = fp32_dram_us(g, bm, bn, shared, tile_bytes);
                std::vector<i64> fan_ins{gk};
                for (i64 f = 2; f <= FP32_FAN_IN_MAX; ++f) {
                    if (f < gk) {
                        fan_ins.push_back(f);
                    }
                }
                for (const i64 fan_in : fan_ins) {
                    const CombineTree& tree = combine_tree(static_cast<uint32_t>(gk), static_cast<uint32_t>(fan_in));
                    size_t widest = 0;
                    for (const auto& c : tree.children) {
                        widest = std::max(widest, c.size());
                    }
                    if (static_cast<i64>(widest) * bm * bn > FP32_GATHER_TILES_MAX) {
                        continue;
                    }
                    const double compute = fp32_split_us(gk, fan_in, slice_tiles, kt, bm * bn, block_us);
                    const double cost = fp32_plan_us(compute, slice_tiles * bn, dram_us, shared);
                    const Key key{cost, compute, slice_tiles * bn, std::abs(bm - bn), -bn, fan_in};
                    if (!best.has_value() || key < best->first) {
                        best = {key, Fp32Plan{bm, bn, gk, slice_tiles, fan_in, false}};
                    }
                }
            }
        }
    }
    for (i64 bm = 1; bm <= mt; ++bm) {
        for (i64 bn = 1; bn <= nt; ++bn) {
            if (!block_fits(Regime::Fp32SfpuRank1, bm, bn, dest_tiles)) {
                continue;
            }
            const i64 nb = blocks(bm, bn);
            if (nb * kt < num_grid_cores || ceil_div(nb * kt, num_grid_cores) >= kt * ceil_div(nb, num_grid_cores)) {
                continue;
            }
            const StreamKCost sk = fp32_stream_k_us(
                nb, kt, num_grid_cores, bm * bn, static_cast<double>(bm * bn) * fp32_tile_us(g, bm, bn));
            if (sk.max_children * bm * bn > FP32_GATHER_TILES_MAX) {
                continue;
            }
            const double dram_us = fp32_dram_us(g, bm, bn, false, tile_bytes);
            const double cost = fp32_plan_us(sk.finish_us, sk.busiest_units * bn, dram_us, false);
            const Key key{cost, sk.finish_us, sk.busiest_units * bn, std::abs(bm - bn), -bn, FP32_FAN_IN_MAX + 1};
            if (!best.has_value() || key < best->first) {
                best = {key, Fp32Plan{bm, bn, 0, kt, 0, true}};
            }
        }
    }
    if (best.has_value() && std::get<0>(best->first) * FP32_SPLIT_MIN_GAIN < unsplit_us) {
        return best->second;
    }
    return Fp32Plan{bm0, bn0, 1, kt, 1, false};
}

double fp32_chosen_plan_us(
    const Geometry& g, i64 num_grid_cores, const Fp32Plan& plan, const Fp32AShared& a_shared, i64 tile_bytes) {
    const i64 kt = g.kt();
    const i64 bm = plan.bm;
    const i64 bn = plan.bn;
    const i64 nb = g.groups() * ceil_div(g.mt(), bm) * ceil_div(g.nt(), bn);
    const double block_us = static_cast<double>(bm * bn) * fp32_tile_us(g, bm, bn);
    if (plan.stream_k) {
        const i64 k_chunk = std::min(kt, fp32_k_chunk_max(bn, false));
        const StreamKCost sk = fp32_stream_k_us(nb, kt, num_grid_cores, bm * bn, block_us);
        const double fill = fp32_first_window_us(
            std::min(nb * kt, num_grid_cores), 1, static_cast<double>(bm * k_chunk), k_chunk * bn, tile_bytes);
        return fill +
               fp32_plan_us(sk.finish_us, sk.busiest_units * bn, fp32_dram_us(g, bm, bn, false, tile_bytes), false);
    }
    const i64 k_chunk = std::min(plan.slice_tiles, fp32_k_chunk_max(bn, plan.gk > 1));
    if (plan.gk == 1) {
        const i64 waves = ceil_div(nb, num_grid_cores);
        const bool shared = a_shared(bm, bn, nb, kt);
        const double fill =
            fp32_first_window_us(nb, waves, shared ? 0.0 : static_cast<double>(bm * k_chunk), k_chunk * bn, tile_bytes);
        return fill + FP32_PACK_STORE_US +
               fp32_plan_us(
                   static_cast<double>(waves * kt) * block_us,
                   waves * kt * bn,
                   fp32_dram_us(g, bm, bn, shared, tile_bytes),
                   shared);
    }
    const bool shared = a_shared(bm, bn, nb * plan.gk, plan.slice_tiles);
    const double fill = fp32_first_window_us(
        nb * plan.gk, 1, shared ? 0.0 : static_cast<double>(bm * k_chunk), k_chunk * bn, tile_bytes);
    const double compute = fp32_split_us(plan.gk, plan.fan_in, plan.slice_tiles, kt, bm * bn, block_us);
    return fill + fp32_plan_us(compute, plan.slice_tiles * bn, fp32_dram_us(g, bm, bn, shared, tile_bytes), shared);
}

struct RowSplit {
    i64 bm, bn;
    std::vector<std::vector<uint32_t>> bounds;
};

std::optional<RowSplit> choose_fp32_row_split(
    const Geometry& g,
    i64 num_grid_cores,
    i64 dest_tiles,
    const Fp32Plan& plan,
    const Fp32AShared& a_shared,
    i64 tile_bytes) {
    using Key = std::tuple<double, double, i64, i64>;
    std::optional<std::pair<Key, RowSplit>> best;
    for (i64 bn = 1; bn <= std::min<i64>(g.nt(), 4); ++bn) {
        if (!block_fits(Regime::Fp32SfpuRank1, 1, bn, dest_tiles)) {
            continue;
        }
        for (i64 bm = 1; bm <= g.mt(); ++bm) {
            const i64 nb = g.groups() * ceil_div(g.mt(), bm) * ceil_div(g.nt(), bn);
            for (i64 num_slabs = std::max<i64>(2, bm); num_slabs <= num_grid_cores / nb; ++num_slabs) {
                auto priced = fp32_row_split_plan(g, bm, bn, num_slabs, tile_bytes);
                if (!priced.has_value()) {
                    continue;
                }
                const Key key{priced->cost, priced->compute, bm, -bn};
                if (!best.has_value() || key < best->first) {
                    best = {key, RowSplit{bm, bn, std::move(priced->bounds)}};
                }
            }
        }
    }
    if (!best.has_value()) {
        return std::nullopt;
    }
    const double chosen_us = fp32_chosen_plan_us(g, num_grid_cores, plan, a_shared, tile_bytes);
    if (std::get<0>(best->first) * FP32_ROW_SPLIT_MIN_GAIN < chosen_us) {
        return std::move(best->second);
    }
    return std::nullopt;
}

// The solve's context: the inputs and what every blocking callback reads.
struct Solver {
    const PlanInputs& in;
    Geometry g;
    i64 grid_x, grid_y, num_grid_cores;
    i64 tile_a, tile_b, tile_out, tile_fp32, bias_bytes;
    i64 dest_tiles;
    bool transpose_a_in_l1;
    i64 a_trim_tile;  // bytes a trimmed A tile read moves (decode); tile_a when A is read whole

    // The 1D A ring would serve a 1D blocking with these block counts (solve() places it: one unit per core, a
    // block-row of at least A_RING_1D_MIN_GROUP cores, the pipelined window stream's conditions), so its A crosses
    // DRAM once, as a resident panel's would.
    bool ring_1d_applies(i64 num_blocks, i64 num_blocks_n, i64 bm, i64 bn) const {
        return !in.fp32 && num_blocks <= num_grid_cores && num_blocks_n >= A_RING_1D_MIN_GROUP && in.k_pad_valid == 0 &&
               !in.transpose_a && ring_k_chunk_max(bm, bn) >= A_RING_1D_MIN_K_CHUNK_TILES;
    }

    // Bank-strided B columns (Plan::b_stride_banks) for a 1D blocking (bm, bn) served by the 1D A ring: its n-blocks
    // (S residues x their runs of bn columns, S = the DRAM banks), or 0 where they do not apply (B transposed, nt % S
    // != 0, bn < 2, no ring for those block counts, or a resident A panel instead).
    i64 strided_num_blocks_n(i64 bm, i64 bn) const {
        const i64 banks = in.num_dram_banks;
        const i64 nt = g.nt();
        if (in.fp32 || in.transpose_b || banks < 2 || nt % banks != 0 || bn < 2) {
            return 0;
        }
        const i64 nbn = banks * ceil_div(nt / banks, bn);
        const i64 nbm = ceil_div(g.mt(), bm);
        const i64 units = g.groups() * nbm * nbn;
        if (!ring_1d_applies(units, nbn, bm, bn) ||
            a_mcast_applies(units, num_grid_cores, nbn, a_panel_bytes(bm, g.kt(), bn, tile_a, tile_b, 0))) {
            return 0;
        }
        return nbn;
    }

    // The 1D A ring's largest K window (0: none fits): its A_RING_1D_DEPTH A slots (whole tiles in L1, trimmed or not)
    // and A_RING_1D_B_SLOTS B slots within A_RING_1D_L1_BYTES, at most A_RING_1D_WINDOW_READS reads of A (up to three
    // per trimmed tile) and of B per window, at most K_CHUNK_TILES_MAX tiles.
    i64 ring_k_chunk_max(i64 bm, i64 bn) const {
        const i64 a_reads_per_tile = a_trim_tile == tile_a ? 1 : 3;
        // A long K takes wider windows: fewer ring rounds (bfloat4_b decode 17408x5120: 68 rounds of 8 160 us, 34 of
        // 16 147 us; at K = 5120 the 8-tile windows are as fast or faster).
        const i64 cap = g.kt() > A_RING_1D_LONG_K_TILES ? A_RING_1D_LONG_K_CHUNK_TILES : K_CHUNK_TILES_MAX;
        for (i64 kc = cap; kc >= 1; --kc) {
            const i64 bytes = (A_RING_1D_DEPTH * bm * kc * tile_a) + (A_RING_1D_B_SLOTS * kc * bn * tile_b);
            if (bytes <= A_RING_1D_L1_BYTES && bm * kc * a_reads_per_tile <= A_RING_1D_WINDOW_READS &&
                kc * bn <= A_RING_1D_WINDOW_READS) {
                return kc;
            }
        }
        return 0;
    }

    bool mcast_2d_resident_fits(i64 bm, i64 bn) const {
        if (bm * bn > OUT_BLOCK_2D_TILES_MAX) {
            return false;
        }
        const i64 kt = g.kt();
        const i64 h = choose_subblock(bm, bn, dest_tiles).first;
        const i64 chunk_rows =
            mcast_2d_chunk_rows(bm, h, a_mcast_slices(bm / h, bm * kt * tile_a, A_MCAST_2D_SLICES_MAX));
        return mcast_2d_applies(
            g.groups(),
            ceil_div(g.mt(), bm),
            ceil_div(g.nt(), bn),
            grid_x,
            grid_y,
            bm * kt * tile_a,
            kt * bn * tile_b,
            (OUT_BLOCK_DEPTH * bm * bn * tile_out) + (chunk_rows * bn * tile_fp32) +
                (in.has_bias ? BIAS_DEPTH_BLOCKS * bn * bias_bytes : 0));
    }

    std::optional<StreamPlan> mcast_2d_stream(i64 bm, i64 bn) const {
        if (transpose_a_in_l1) {
            return std::nullopt;
        }
        const i64 kt = g.kt();
        if (!mcast_2d_topology(
                g.groups(), ceil_div(g.mt(), bm), ceil_div(g.nt(), bn), grid_x, grid_y, kt * bn * tile_b)) {
            return std::nullopt;
        }
        const i64 h = choose_subblock(bm, bn, dest_tiles).first;
        return mcast_2d_stream_plan(bm, bn, kt, h, tile_a, tile_b, tile_out, tile_fp32, in.has_bias ? bias_bytes : 0);
    }

    // The K-streamed map's grid for blocking (bm, bn): s_m x s_n blocks per core, on ceil(nbm / s_m) block-rows x
    // ceil(nbn / s_n) block-columns in either orientation (a ragged edge's trailing blocks are empty: every core of a
    // block-row / block-column still steps through the same windows). Fewest blocks per core first (the most cores),
    // then the fewest DRAM bytes (A crosses s_n times, B s_m times), then the fewest block-rows per core.
    std::optional<KStreamPlan> mcast_2d_kstream(i64 bm, i64 bn) const {
        const i64 kt = g.kt();
        const i64 nbm = ceil_div(g.mt(), bm);
        const i64 nbn = ceil_div(g.nt(), bn);
        if (g.groups() != 1) {
            return std::nullopt;
        }
        const i64 b_panel = kt * bn * tile_b;
        const i64 a_bytes = g.mt() * kt * tile_a;
        const i64 b_bytes = kt * g.nt() * tile_b;
        std::optional<std::tuple<i64, i64, i64, i64, Orientation>> best;  // (waves, dram, s_m, s_n, orientation)
        for (i64 s_n = 1; s_n <= std::min(K_STREAM_N_SUBBLOCKS_MAX, nbn); ++s_n) {
            const i64 cols = ceil_div(nbn, s_n);
            if (s_n > 1 && ceil_div(nbn, s_n - 1) == cols) {
                continue;  // the same block-columns with fewer blocks per core
            }
            for (i64 s_m = 1; s_m <= std::min(K_STREAM_M_SUBBLOCKS_MAX, nbm); ++s_m) {
                const i64 rows = ceil_div(nbm, s_m);
                if (s_m > 1 && ceil_div(nbm, s_m - 1) == rows) {
                    continue;
                }
                const Orientation o = mcast_2d_orientation(rows, cols, grid_x, grid_y);
                if (rows < 2 || cols < 2 || o == Orientation::None ||
                    cols * (rows - 1) * b_panel < B_MCAST_MIN_SAVED_BYTES) {
                    continue;
                }
                const auto key = std::make_tuple(s_m * s_n, (s_n * a_bytes) + (s_m * b_bytes), s_m, s_n, o);
                if (!best.has_value() || key < *best) {
                    best = key;
                }
            }
        }
        if (!best.has_value()) {
            return std::nullopt;
        }
        const auto [waves, dram, s_m, s_n, o] = *best;
        auto plan = mcast_2d_kstream_plan(
            bm, bn, kt, tile_a, tile_b, tile_out, tile_fp32, in.has_bias ? bias_bytes : 0, s_n, s_m);
        if (plan.has_value()) {
            plan->orientation = o;
        }
        return plan;
    }

    // The K-streamed map's time for blocking (bm, bn) with its grid (kp) and its B ring on the writer or the reader:
    // per K tile of each of the core's blocks the slowest of its matmul, its intake and its rings' injection (the K
    // window cancels out), plus each block's downcast; or the DRAM traffic (A crosses s_n times, B s_m times), if
    // slower. Each ring's slots are injected by up to its depth cores of the block-row / block-column (sender_stride).
    double kstream_time_ns(i64 bm, i64 bn, const KStreamPlan& kp, bool b_ring_on_writer) const {
        const bool bf16_b = tile_b == tile_a && !in.fp32;
        const double tp = K_STREAM_TILE_PRODUCT_NS[static_cast<int>(fidelity_phases(in.math_fidelity)) - 1];
        auto rx = [](i64 tile_bytes) { return K_STREAM_RX_TILE_NS + (K_STREAM_RX_NS_PER_BYTE * tile_bytes); };
        // A transposed B's window reads min(k_chunk_tiles, banks) DRAM banks when its K tiles are a multiple of the
        // bank count (tile (n, k) is page n * K + k), and every block-column reads the same K range at once: a shorter
        // window takes its B at that share of the banks (bfloat16 512 x 4096 x 14336: (2, 21) with 5-tile windows
        // 696 us, (2, 14) with 8-tile windows 557).
        double b_spread = 1.0;
        if (bf16_b && in.transpose_b && in.num_dram_banks > 0 && g.kt() % in.num_dram_banks == 0 &&
            kp.k_chunk_tiles < in.num_dram_banks) {
            b_spread = static_cast<double>(in.num_dram_banks) / static_cast<double>(kp.k_chunk_tiles);
        }
        const double compute = static_cast<double>(bm * bn) * tp;
        const double rx_a = static_cast<double>(bm) * rx(tile_a);
        const double rx_b = static_cast<double>(bn) * rx(tile_b) * b_spread;
        const double a_inj = static_cast<double>(bm * tile_a) / K_STREAM_INJECT_BYTES_PER_NS;
        const double b_inj = static_cast<double>(bn * tile_b) * b_spread / K_STREAM_INJECT_BYTES_PER_NS;
        const double rows = static_cast<double>(ceil_div(ceil_div(g.mt(), bm), kp.m_subblocks));
        const double cols = static_cast<double>(ceil_div(ceil_div(g.nt(), bn), kp.n_subblocks));
        const double n_a = std::min(static_cast<double>(kp.a_depth), cols);
        const double n_b = std::min(static_cast<double>(kp.b_depth), rows);
        double per_k = 0.0;
        double block_tile_ns = K_STREAM_BLOCK_TILE_NS;
        double window_min_ns = 0.0;
        if (b_ring_on_writer) {
            // The B ring on the writer (NoC1): the two rings take their windows on their own RISCs and NoCs; the
            // writer's B intake is slower, and it also stores the block's output between its B windows. Block-float
            // B: calibrated on bfloat4_b LoFi, 2048 x 5120 x 17408: (6, 8) 905 us, (3, 19) 1022; a window's two rings
            // cycle in no less than K_STREAM_WINDOW_MIN_NS (bfloat4_b LoFi tournaments, 2048 rows: (6, 8) best on gate
            // / up and down).
            const double writer_rx = bf16_b ? K_STREAM_BF16_WRITER_RX_FACTOR : K_STREAM_WRITER_RX_FACTOR;
            per_k = std::max({compute, rx_a, writer_rx * rx_b, a_inj / n_a, b_inj / n_b});
            block_tile_ns = bf16_b ? K_STREAM_BF16_WRITER_BLOCK_TILE_NS : K_STREAM_WRITER_BLOCK_TILE_NS;
            window_min_ns = bf16_b ? 0.0 : K_STREAM_WINDOW_MIN_NS;
        } else if (bf16_b) {
            // Both rings on the reader: one intake, and a core injecting both rings' slots does so in turn.
            per_k = std::max({compute, rx_a + rx_b, (a_inj / n_a) + (b_inj / n_b)});
        } else {
            per_k = std::max({compute, rx_a + rx_b, a_inj, b_inj});
        }
        const double waves = static_cast<double>(kp.m_subblocks * kp.n_subblocks);
        const double windows = static_cast<double>(ceil_div(g.kt(), kp.k_chunk_tiles));
        const double window_ns = bf16_b ? K_STREAM_BF16_WINDOW_NS : K_STREAM_WINDOW_NS;
        const double k_time = std::max(static_cast<double>(g.kt()) * per_k, windows * window_min_ns);
        const double core = waves * (k_time + (windows * window_ns) + (static_cast<double>(bm * bn) * block_tile_ns));
        const double dram = static_cast<double>(
                                (kp.n_subblocks * g.mt() * g.kt() * tile_a) +
                                (kp.m_subblocks * g.kt() * g.nt() * tile_b) + (g.mt() * g.nt() * tile_out)) /
                            K_STREAM_DRAM_BYTES_PER_NS;
        // The last wave's output store after its compute (bfloat16: 4096 x 4096 x 1024's 8 MB, ~25 us after the last
        // tile product; more waves store the earlier ones meanwhile).
        const double tail =
            bf16_b ? static_cast<double>(g.mt() * g.nt() * tile_out) / waves / K_STREAM_STORE_BYTES_PER_NS : 0.0;
        return std::max(core, dram) + tail;
    }

    // The K-streamed B ring's placement for blocking (bm, bn) with its grid (kp): the writer (NoC1) for block-float B
    // (bfloat4_b decode-free prefill 2048 x 17408 x 5120: 1065 -> 749 us); for bfloat16 B whichever kstream_time_ns
    // finds faster (us reader -> writer, HiFi3 / HiFi2: 2 x 257 x 4096 x 1024 74 -> 48 / 45, 1500 x 5120 x 1280
    // 148 -> 143 / 147 -> 105, 512 x 8192 x 3072 277 -> 260 / 252, 4096 x 4096 x 1024 HiFi2 214 -> 173; it stays on
    // the reader where one intake is faster: 512 x 14336 x 4096 550 -> 614 / 571, 512 x 4096 x 14336 559 -> 637).
    bool kstream_b_ring_on_writer(i64 bm, i64 bn, const KStreamPlan& kp) const {
        // With a residual the ring stays on the reader unless the block packs its output in its last K window (the
        // factory's last_window_epilogue: single wave, LAST_WINDOW_EPILOGUE_MIN_TILES tiles or more): the writer's B
        // ring with the separate downcast's residual hangs (2026-12-14, bfloat16 [128, 4096] x [4096, 1024] with a
        // residual: (1, 3) on 4 x 11 with the ring on the writer; on the reader it runs, PCC 1.0), the last-window
        // epilogue's runs (BGE-M3's down projection at HiFi2, (13, 3), linear_add).
        if (in.has_residual &&
            !(kp.m_subblocks * kp.n_subblocks == 1 && bm * bn >= static_cast<i64>(LAST_WINDOW_EPILOGUE_MIN_TILES))) {
            return false;
        }
        if (tile_b < tile_a) {
            return true;
        }
        if (tile_b != tile_a || in.fp32) {
            return false;
        }
        return kstream_time_ns(bm, bn, kp, true) < kstream_time_ns(bm, bn, kp, false);
    }

    // The 2D maps' fit for blocking (bm, bn): blocks per core (0: none), the A / B DRAM crossings.
    struct Fit2D {
        i64 waves = 0, a_crossings = 0, b_crossings = 0;
    };
    // The K-streamed map serves one blocking: the fastest by kstream_time_ns among those no single-wave 2D map serves
    // (the waves-first blocking key would favour fewer, thinner blocks whose injectors bound them).
    mutable std::optional<std::optional<std::pair<i64, i64>>> best_kstream_memo;
    std::optional<std::pair<i64, i64>> best_kstream_blocking() const {
        if (best_kstream_memo.has_value()) {
            return *best_kstream_memo;
        }
        std::optional<std::pair<double, std::pair<i64, i64>>> best;
        for (i64 bm = 1; bm <= std::min(g.mt(), OUT_BLOCK_TILES_MAX); ++bm) {
            for (i64 bn = 1; bn <= std::min(g.nt(), OUT_BLOCK_TILES_MAX / bm); ++bn) {
                if (mcast_2d_resident_fits(bm, bn) || mcast_2d_stream(bm, bn).has_value()) {
                    continue;
                }
                const auto kp = mcast_2d_kstream(bm, bn);
                if (!kp.has_value()) {
                    continue;
                }
                const double t = kstream_time_ns(bm, bn, *kp, kstream_b_ring_on_writer(bm, bn, *kp));
                if (!best.has_value() || t < best->first) {
                    best = {t, {bm, bn}};
                }
            }
        }
        best_kstream_memo = best.has_value() ? std::optional<std::pair<i64, i64>>(best->second) : std::nullopt;
        return *best_kstream_memo;
    }
    Fit2D mcast_2d_fit(i64 bm, i64 bn) const {
        if (mcast_2d_resident_fits(bm, bn) || mcast_2d_stream(bm, bn).has_value()) {
            return {1, 1, 1};
        }
        const auto kplan = mcast_2d_kstream(bm, bn);
        if (!kplan.has_value()) {
            return {};
        }
        return {kplan->n_subblocks * kplan->m_subblocks, kplan->n_subblocks, kplan->m_subblocks};
    }
    // The blocking key picks the map family; a K-streamed pick takes the K-streamed map's fastest blocking.
    std::pair<i64, i64> kstream_refined(std::pair<i64, i64> pick) const {
        const auto [bm, bn] = pick;
        if (bm * bn > OUT_BLOCK_TILES_MAX || mcast_2d_resident_fits(bm, bn) || mcast_2d_stream(bm, bn).has_value() ||
            !mcast_2d_kstream(bm, bn).has_value()) {
            return pick;
        }
        const auto best = best_kstream_blocking();
        return best.has_value() ? *best : pick;
    }
    i64 mcast_2d_fits(i64 bm, i64 bn) const { return mcast_2d_fit(bm, bn).waves; }

    // A 1D A-ring pick against the K-streamed map's best blocking, by their times: the ring's busiest core (its A
    // intake, A_RING_1D_A_TILE_NS a tile, or its tile products) against kstream_time_ns. The waves-first key prefers
    // the ring's smaller blocks, but its tall blocks (bm rows of the whole K to every core) make it slower from ~512
    // rows with a long K: us, ring -> K-streamed, 512 rows: bfloat4_b LoFi Qwen3.8's in_proj_qkv 299.5 -> 234.7,
    // in_proj_z 247.1 -> 150.0; bfloat16 HiFi3 Llama-3.2-3B's o 184 -> 108, down 504 -> 274. Below that the ring stays
    // (256 rows: in_proj_qkv 173.7 ring, 214.1 K-streamed; 128 rows: 2-4x).
    std::pair<i64, i64> kstream_over_ring(std::pair<i64, i64> pick) const {
        const auto [bm, bn] = pick;
        if (bm * bn > OUT_BLOCK_TILES_MAX || mcast_2d_fit(bm, bn).waves != 0) {
            return pick;
        }
        const i64 strided_nbn = strided_num_blocks_n(bm, bn);
        const i64 nbn = strided_nbn != 0 ? strided_nbn : ceil_div(g.nt(), bn);
        const i64 num_blocks = g.groups() * ceil_div(g.mt(), bm) * nbn;
        if (!ring_1d_applies(num_blocks, nbn, bm, bn) ||
            a_mcast_applies(num_blocks, num_grid_cores, nbn, a_panel_bytes(bm, g.kt(), bn, tile_a, tile_b, 0))) {
            return pick;
        }
        const auto ks = best_kstream_blocking();
        if (!ks.has_value()) {
            return pick;
        }
        const auto kp = mcast_2d_kstream(ks->first, ks->second);
        if (!kp.has_value()) {
            return pick;
        }
        const double tp = K_STREAM_TILE_PRODUCT_NS[static_cast<int>(fidelity_phases(in.math_fidelity)) - 1];
        const double ring_ns =
            static_cast<double>(ceil_div(num_blocks, num_grid_cores) * g.kt()) *
            std::max(static_cast<double>(bm * bn) * tp, static_cast<double>(bm) * A_RING_1D_A_TILE_NS);
        const bool b_ring_on_writer = kstream_b_ring_on_writer(ks->first, ks->second, *kp);
        return kstream_time_ns(ks->first, ks->second, *kp, b_ring_on_writer) < ring_ns ? *ks : pick;
    }

    // choose_output_blocking with the arguments create_program_descriptor passes.
    std::pair<i64, i64> choose_output_blocking(Regime regime) const {
        const bool fp32 = regime == Regime::Fp32SfpuRank1;
        const bool with_2d = regime == Regime::Bf16Out2dDram;
        const bool priced = regime == Regime::Bf16Out2dDram;  // DRAM_AWARE_BLOCKING, no tile_cost
        const i64 mt = g.mt();
        const i64 nt = g.nt();
        const i64 kt = g.kt();
        const i64 groups = g.groups();
        const i64 output_tiles = groups * mt * nt;
        const i64 block_cap = with_2d ? OUT_BLOCK_2D_TILES_MAX : OUT_BLOCK_TILES_MAX;
        std::vector<std::pair<i64, i64>> candidates;
        for (i64 bm = 1; bm <= std::min(mt, block_cap); ++bm) {
            for (i64 bn = 1; bn <= std::min(nt, block_cap / bm); ++bn) {
                candidates.emplace_back(bm, bn);
            }
        }
        if (with_2d) {
            std::set<std::pair<i64, i64>> extra;
            for (i64 gm = 1; gm <= std::min(mt, MCAST_2D_GRID_DIM_MAX); ++gm) {
                for (i64 gn = 1; gn <= std::min({nt, MCAST_2D_GRID_DIM_MAX, num_grid_cores / gm}); ++gn) {
                    const i64 bm = ceil_div(mt, gm);
                    const i64 bn = ceil_div(nt, gn);
                    if (bm * bn > block_cap) {
                        extra.emplace(bm, bn);
                    }
                }
            }
            candidates.insert(candidates.end(), extra.begin(), extra.end());
        }
        // (waves | busiest compute, busiest | waves, dram tiles, |bm - bn|, -bn)
        using Key = std::tuple<double, i64, i64, i64, i64>;
        std::optional<std::pair<Key, std::pair<i64, i64>>> best;
        std::optional<std::pair<std::pair<double, Key>, std::pair<i64, i64>>> best_cost;
        std::map<std::pair<i64, i64>, double> cost_ns;
        for (const auto& [bm, bn] : candidates) {
            const Fit2D fit = with_2d ? mcast_2d_fit(bm, bn) : Fit2D{};
            const i64 both_shared = fit.waves;
            if (bm * bn > OUT_BLOCK_TILES_MAX && both_shared == 0) {
                continue;
            }
            if (bm * bn <= OUT_BLOCK_TILES_MAX && !block_fits(regime, bm, bn, dest_tiles)) {
                continue;
            }
            const i64 num_blocks_m = ceil_div(mt, bm);
            // A 1D blocking the 1D A ring serves takes bank-strided B columns where they apply (their own n-blocks).
            const i64 strided_nbn = with_2d && both_shared == 0 ? strided_num_blocks_n(bm, bn) : 0;
            const i64 num_blocks_n = strided_nbn != 0 ? strided_nbn : ceil_div(nt, bn);
            const i64 num_blocks = groups * num_blocks_m * num_blocks_n;
            const i64 waves = both_shared != 0 ? both_shared : ceil_div(num_blocks, num_grid_cores);
            // Bank-strided columns read a K row of a block in one burst instead of one request per tile: up to 4 tile
            // rows, with small B pages (bfloat4_b) or at 4 tile rows, they beat contiguous blocks on more cores, so
            // their busiest core counts STRIDED_BUSIEST_PERCENT of its tiles (bfloat4_b decode 5120x17408: strided 96
            // cores 119 us, contiguous 109 cores 130; 5120x10240 73 / 81; 128 rows 135 / 161; bfloat8_b decode:
            // contiguous 4-5% faster). Taller blocks keep their plain count (the 2D maps serve them better).
            const bool strided_cheaper = strided_nbn != 0 && mt <= 4 && (2 * tile_b <= tile_a || mt == 4);
            const i64 busiest = strided_cheaper ? waves * bm * bn * STRIDED_BUSIEST_PERCENT / 100 : waves * bm * bn;
            const bool a_shared =
                both_shared != 0 || strided_nbn != 0 ||
                a_mcast_applies(
                    num_blocks, num_grid_cores, num_blocks_n, a_panel_bytes(bm, kt, bn, tile_a, tile_b, 0)) ||
                (with_2d && ring_1d_applies(num_blocks, num_blocks_n, bm, bn));
            const i64 a_crossings = both_shared != 0 ? fit.a_crossings : (a_shared ? 1 : num_blocks_n);
            const i64 b_crossings = both_shared != 0 ? fit.b_crossings : num_blocks_m;
            const i64 dram_tiles = groups * ((a_crossings * mt * kt) + (b_crossings * kt * nt));
            // A read by every core of a block-row (no A multicast) may be trimmed to its valid rows (decode).
            const i64 a_cross_tile = a_shared ? tile_a : a_trim_tile;
            const i64 dram_bytes =
                (groups * ((a_crossings * mt * kt * a_cross_tile) + (b_crossings * kt * nt * tile_b))) +
                (output_tiles * tile_out);
            const Key key = fp32 ? Key{static_cast<double>(busiest) * fp32_tile_us(g, bm, bn),
                                       waves,
                                       dram_tiles,
                                       std::abs(bm - bn),
                                       -bn}
                                 : Key{static_cast<double>(waves), busiest, dram_tiles, std::abs(bm - bn), -bn};
            if (!best.has_value() || key < best->first) {
                best = {key, {bm, bn}};
            }
            if (priced) {
                const double c = blocking_cost_ns(busiest, kt, dram_bytes);
                cost_ns[{bm, bn}] = c;
                const std::pair<double, Key> cost_key{c, key};
                if (!best_cost.has_value() || cost_key < best_cost->first) {
                    best_cost = {cost_key, {bm, bn}};
                }
            }
        }
        TT_FATAL(best.has_value(), "aten_mm: no output blocking fits");
        if (priced && best_cost.has_value() && best_cost->second != best->second) {
            const double default_ns = cost_ns.at(best->second);
            if (default_ns >= DRAM_AWARE_MIN_NS && default_ns >= DRAM_AWARE_MIN_GAIN * cost_ns.at(best_cost->second)) {
                return with_2d ? kstream_over_ring(kstream_refined(best_cost->second)) : best_cost->second;
            }
        }
        return with_2d ? kstream_over_ring(kstream_refined(best->second)) : best->second;
    }

    Plan solve() const;
};

Plan Solver::solve() const {
    Plan p{};
    const i64 kt = g.kt();
    const bool fp32 = in.fp32;
    Regime regime = Regime::Bf16Out2dDram;
    if (fp32) {
        regime = Regime::Fp32SfpuRank1;
    } else if (2 * g.groups() * g.mt() * g.nt() <= num_grid_cores && kt >= 2 * K_SLICE_MIN_TILES) {
        regime = Regime::Bf16SplitKCombine;
    }
    p.regime = regime;
    p.full_sync = fp32 ? true : in.dst_full_sync_en;  // FP32_SFPU_FULL_SYNC
    p.dest_tiles = static_cast<uint32_t>(dest_tiles);

    auto [bm, bn] = choose_output_blocking(regime);

    i64 num_k_slices = 1;
    i64 k_slice_tiles = kt;
    i64 fan_in = 1;
    bool stream_k = false;
    std::vector<std::vector<uint32_t>> slab_bounds_by_m_block;
    if (fp32) {
        const Fp32AShared a_shared{g, num_grid_cores, tile_a, tile_b};
        const Fp32Plan plan = choose_fp32_plan(g, num_grid_cores, dest_tiles, {bm, bn}, a_shared, tile_a);
        bm = plan.bm;
        bn = plan.bn;
        num_k_slices = plan.gk;
        k_slice_tiles = plan.slice_tiles;
        fan_in = plan.fan_in;
        stream_k = plan.stream_k;
        auto row_split = choose_fp32_row_split(g, num_grid_cores, dest_tiles, plan, a_shared, tile_a);
        if (row_split.has_value()) {
            bm = row_split->bm;
            bn = row_split->bn;
            slab_bounds_by_m_block = std::move(row_split->bounds);
            num_k_slices = 1;
            k_slice_tiles = kt;
            fan_in = 1;
            stream_k = false;
        }
    }
    const i64 num_row_slabs =
        slab_bounds_by_m_block.empty() ? 1 : static_cast<i64>(slab_bounds_by_m_block.front().size()) - 1;
    const i64 num_blocks_m = ceil_div(g.mt(), bm);
    // Bank-strided B columns: the 1D A ring's blockings where they apply (the same test as the blocking's).
    const i64 strided_nbn = (!fp32 && regime == Regime::Bf16Out2dDram && num_row_slabs == 1 && !stream_k &&
                             num_k_slices == 1 && mcast_2d_fits(bm, bn) == 0)
                                ? strided_num_blocks_n(bm, bn)
                                : 0;
    const i64 num_blocks_n = strided_nbn != 0 ? strided_nbn : ceil_div(g.nt(), bn);
    const i64 num_blocks = g.groups() * num_blocks_m * num_blocks_n;
    const i64 block_tiles = bm * bn;
    i64 out_block_tiles = num_row_slabs > 1 ? bn : block_tiles;
    if (regime == Regime::Bf16SplitKCombine) {
        // choose_k_split
        num_k_slices = std::min(
            {num_grid_cores / num_blocks, ceil_div(kt, K_SLICE_MIN_TILES), 1 + (GATHER_TILES_MAX / block_tiles)});
        if (num_k_slices < 2) {
            num_k_slices = 1;
            k_slice_tiles = kt;
        } else {
            k_slice_tiles = ceil_div(kt, num_k_slices);
            num_k_slices = ceil_div(kt, k_slice_tiles);
        }
        fan_in = num_k_slices;
    }
    i64 num_units = 0;
    i64 max_children = 1;
    if (stream_k) {
        num_units = num_blocks * kt;
        const auto pieces = stream_k_pieces(
            stream_k_runs(static_cast<uint32_t>(num_units), static_cast<uint32_t>(num_grid_cores)),
            static_cast<uint32_t>(kt));
        i64 most = 0;
        for (const auto& [blk, ps] : pieces) {
            most = std::max<i64>(most, static_cast<i64>(ps.size()));
        }
        num_k_slices = std::max<i64>(2, most);
        max_children = std::max<i64>(1, most - 1);
    } else {
        num_units = num_blocks * num_k_slices * num_row_slabs;
        const CombineTree& tree = combine_tree(static_cast<uint32_t>(num_k_slices), static_cast<uint32_t>(fan_in));
        size_t widest = 0;
        for (const auto& c : tree.children) {
            widest = std::max(widest, c.size());
        }
        max_children = static_cast<i64>(widest);
    }

    // ---- 2D multicast map ----
    const bool mcast_2d_served = regime == Regime::Bf16Out2dDram && mcast_2d_fits(bm, bn) > 0;
    Orientation mcast_2d =
        mcast_2d_served ? mcast_2d_orientation(num_blocks_m, num_blocks_n, grid_x, grid_y) : Orientation::None;
    i64 a_stream_slice_rows = 0;
    i64 a_stream_depth = 0;
    i64 b_stream_depth = 0;
    i64 kstream_k_chunk_tiles = 0;
    bool kstream_b_writer = false;  // the K-streamed B ring on the writer (kstream_b_ring_on_writer)
    i64 n_subblocks = 1;
    i64 m_subblocks = 1;
    if (mcast_2d_served && !mcast_2d_resident_fits(bm, bn)) {
        const auto row_plan = mcast_2d_stream(bm, bn);
        if (row_plan.has_value()) {
            a_stream_slice_rows = row_plan->slice_rows;
            a_stream_depth = row_plan->depth;
        } else {
            const auto kplan = mcast_2d_kstream(bm, bn);
            TT_FATAL(kplan.has_value(), "aten_mm: the 2D map serves the blocking but no plan places it");
            kstream_k_chunk_tiles = kplan->k_chunk_tiles;
            kstream_b_writer = kstream_b_ring_on_writer(bm, bn, *kplan);
            a_stream_depth = kplan->a_depth;
            b_stream_depth = kplan->b_depth;
            n_subblocks = kplan->n_subblocks;
            m_subblocks = kplan->m_subblocks;
            mcast_2d = kplan->orientation;
        }
    }
    const bool on_2d = mcast_2d != Orientation::None;

    // 1D A ring: the bfloat16 engine's 1D map with one unit per core, no resident A panel (too large: a_mcast_applies)
    // and a block-row of at least A_RING_1D_MIN_GROUP cores (ring_1d_applies, whose K window bounds the windows below).
    const bool ring_1d =
        !fp32 && !on_2d && !stream_k && num_row_slabs == 1 && num_k_slices == 1 &&
        ring_1d_applies(num_units, num_blocks_n, bm, bn) &&
        !a_mcast_applies(
            num_units, num_grid_cores, num_blocks_n, a_panel_bytes(bm, k_slice_tiles, bn, tile_a, tile_b, 0));

    // ---- K windows ----
    const i64 k_chunk_max =
        fp32 ? fp32_k_chunk_max(bn, num_k_slices > 1 && !stream_k) : (ring_1d ? ring_k_chunk_max(bm, bn) : 0);
    i64 k_chunk_tiles = 0;
    i64 num_k_chunks = 0;
    i64 last_k_chunk_tiles = 0;
    if (b_stream_depth != 0) {
        k_chunk_tiles = kstream_k_chunk_tiles;
        num_k_chunks = ceil_div(k_slice_tiles, k_chunk_tiles);
        last_k_chunk_tiles = k_slice_tiles - ((num_k_chunks - 1) * k_chunk_tiles);
    } else if (on_2d) {
        k_chunk_tiles = k_slice_tiles;
        num_k_chunks = 1;
        last_k_chunk_tiles = k_slice_tiles;
    } else {
        const KChunking c = choose_k_chunking(k_slice_tiles, bm, bn, tile_a, tile_b, k_chunk_max);
        k_chunk_tiles = c.k_chunk_tiles;
        num_k_chunks = c.num_k_chunks;
        last_k_chunk_tiles = c.last_k_chunk_tiles;
    }
    const i64 core_cols = ceil_div(num_blocks_n, n_subblocks);
    const i64 core_rows = ceil_div(num_blocks_m, m_subblocks);

    // ---- A delivery ----
    i64 a_panel = a_panel_bytes(bm, k_slice_tiles, bn, tile_a, tile_b, k_chunk_max);
    i64 num_a_slices = a_mcast_slices(num_k_chunks, a_panel, A_MCAST_SLICES_MAX);
    const auto [out_subblock_h, out_subblock_w] = choose_subblock(bm, bn, dest_tiles);
    i64 a_slice_unit_rows = 0;
    if (on_2d && b_stream_depth == 0) {
        a_panel = bm * k_chunk_tiles * tile_a;
        a_slice_unit_rows = out_subblock_h;
        num_a_slices = a_mcast_slices(bm / out_subblock_h, a_panel, A_MCAST_2D_SLICES_MAX);
    }
    // A_MCAST_MULTI_INJECTOR / A_MCAST_2D_MULTI_INJECTOR are off: one injector per group.
    bool a_mcast_present = false;
    i64 num_b_slices = 0;
    if (on_2d) {
        // A single-window B panel (the resident and streamed-rows maps' whole K) is cut into slices of K rows, so its
        // slices can have their own injectors (sender_stride below) instead of one core reading the whole panel.
        num_b_slices = num_k_chunks == 1
                           ? a_mcast_slices(k_chunk_tiles, k_chunk_tiles * bn * tile_b, B_MCAST_SLICES_MAX)
                           : a_mcast_slices(num_k_chunks, k_chunk_tiles * bn * tile_b, B_MCAST_SLICES_MAX);
        const bool row_major_a = mcast_2d == Orientation::NM;
        // MCAST_2D_DIAGONAL: staggered senders; MCAST_2D_B_SHIFT: B's first sender half a column on.
        // The K-streamed map's rings spread their slots' senders over the block-row / block-column (sender_stride), so
        // up to a_stream_depth / b_stream_depth cores share each ring's DRAM reads and multicasts (one injector
        // multicasts ~14.5 GB/s, K_STREAM_INJECT_BYTES_PER_NS): the bfloat4_b prefill's A ring is no longer its bound;
        // bfloat16 rings run as fast as with round 2's single injector (their multicasts bound them).
        const bool kstream_rings = b_stream_depth != 0;
        // The K-streamed B ring on the writer (NoC1) or the reader: kstream_b_ring_on_writer.
        const bool b_ring_on_writer = kstream_rings && kstream_b_writer;
        McastPlan a_channels{
            .count = static_cast<uint32_t>(a_stream_depth != 0 ? a_stream_depth : num_a_slices),
            .noc1 = a_stream_depth == 0,
            .handshake = a_stream_depth > 0,
            .group_size = static_cast<uint32_t>(core_cols),
            .row_major = row_major_a,
            .staggered = true,
            .first_sender = 0,
            .sender_stride = kstream_rings ? static_cast<uint32_t>(std::max<i64>(1, core_cols / a_stream_depth)) : 0u,
        };
        // A resident panel's slices and the K-streamed ring's slots have their own injectors, spread over the
        // block-column.
        p.b_mcast = McastPlan{
            .count = static_cast<uint32_t>(b_stream_depth != 0 ? b_stream_depth : num_b_slices),
            .noc1 = b_ring_on_writer,  // the K-streamed B ring on the writer (NoC1), next to the reader's A ring
            .handshake = b_stream_depth > 0,
            .group_size = static_cast<uint32_t>(core_rows),
            .row_major = !row_major_a,
            .staggered = true,
            .first_sender = static_cast<uint32_t>(core_rows / 2),
            .sender_stride = kstream_rings      ? static_cast<uint32_t>(std::max<i64>(1, core_rows / b_stream_depth))
                             : num_b_slices > 1 ? static_cast<uint32_t>(std::max<i64>(1, core_rows / num_b_slices))
                                                : 0u,
        };
        if (a_stream_depth != 0) {
            p.a_stream_mcast = a_channels;
        } else {
            p.a_mcast = a_channels;
            a_mcast_present = true;
        }
        if (b_stream_depth != 0) {
            num_b_slices = 0;
        }
    } else if (!stream_k && num_row_slabs == 1) {
        p.a_mcast_candidate = a_mcast_applies(num_units, num_grid_cores, num_blocks_n, a_panel);
        if (p.a_mcast_candidate) {
            p.a_mcast = McastPlan{
                .count = static_cast<uint32_t>(num_a_slices),
                .noc1 = true,
                .handshake = false,
                .group_size = static_cast<uint32_t>(num_blocks_n),
                .row_major = true,
                .staggered = false,
                .first_sender = 0,
            };
            a_mcast_present = true;
        }
    }
    if (!a_mcast_present) {
        num_a_slices = 0;
        p.a_mcast = McastPlan{};
    }
    // 1D A ring (ring_1d above): the block-row's A crosses DRAM once (and the injectors' reads, not every core's, load
    // the DRAM banks holding it). Its injectors: one (the block-row's first core) for every slot while the block-row's
    // A panel is at most A_RING_1D_MULTI_INJECTOR_BYTES, else one per slot (members s * cores / slots), so one core's
    // reads do not bound the stream (bfloat4_b, M = 128: 17408x5120 326 -> 274 us, 6144x5120 119 -> 102; decode, small
    // panels: one is faster, 5120x17408 130 against 134 us; rotating senders would need rectangular groups). The
    // reader's pipelined window stream carries it: K tile-aligned, A not stored transposed (a row bias read per block).
    TT_FATAL(strided_nbn == 0 || (ring_1d && !a_mcast_present), "aten_mm: bank-strided B columns ride the 1D A ring");
    if (ring_1d && !a_mcast_present) {
        p.a_ring_1d = true;
        p.b_stride_banks = strided_nbn != 0 ? static_cast<uint32_t>(in.num_dram_banks) : 0u;
        p.a_stream_mcast = McastPlan{
            .count = A_RING_1D_DEPTH,
            .noc1 = false,
            .handshake = true,
            .group_size = static_cast<uint32_t>(num_blocks_n),
            .row_major = true,
            .staggered = false,
            .first_sender = 0,
            .sender_stride = bm * kt * tile_a > A_RING_1D_MULTI_INJECTOR_BYTES
                                 ? static_cast<uint32_t>(std::max<i64>(1, num_blocks_n / A_RING_1D_DEPTH))
                                 : 0u,
        };
    }
    const i64 num_a_read_slices = on_2d ? num_a_slices : 0;   // A_READ_ON_READER, one injector per group
    const i64 a_read_split = num_a_read_slices == 0 ? 0 : 1;  // A_READ_SPLIT_NOCS off
    const bool a_read_after_b = (num_a_read_slices > 0 || a_stream_slice_rows > 0) &&
                                block_compute_ns(bm * bn, kt, in.math_fidelity) >
                                    static_cast<double>(bm * k_chunk_tiles * tile_a) / A_INJECTOR_BYTES_PER_NS;

    // ---- CB pages ----
    const i64 a_window_tiles = bm * k_chunk_tiles;
    const i64 b_window_tiles = k_chunk_tiles * bn;
    const bool split_tree_quad = num_k_slices > 1 && !stream_k && bn == 4;
    const bool splat_words = fp32 && (bn == 2 || bn == 4) && !split_tree_quad;  // FP32_SPLAT_WORDS_BN
    const i64 a_chunk_depth =
        a_mcast_present ? num_k_chunks : (splat_words ? FP32_SPLAT_WORDS_A_CHUNK_DEPTH : A_CHUNK_DEPTH);
    i64 a_chunk_tiles = a_chunk_depth * a_window_tiles;
    if (b_stream_depth != 0) {
        a_chunk_tiles = a_stream_depth * a_window_tiles;
    } else if (a_stream_depth != 0) {
        a_chunk_tiles = a_stream_depth * a_stream_slice_rows * k_chunk_tiles;
        out_block_tiles = OUT_STREAM_DEPTH_SLICES * a_stream_slice_rows * bn;
    }
    const i64 b_chunk_depth = b_stream_depth != 0 ? b_stream_depth : (on_2d ? num_k_chunks : B_CHUNK_DEPTH);
    i64 partial_tiles = 0;
    if (!fp32) {
        if (a_stream_slice_rows != 0) {
            partial_tiles = in.has_bias ? a_stream_slice_rows * bn : 1;
        } else if (a_slice_unit_rows != 0) {
            partial_tiles = mcast_2d_chunk_rows(bm, out_subblock_h, num_a_slices) * bn;
        } else {
            partial_tiles = block_tiles;
        }
    }
    i64 bias_depth = 0;
    if (in.has_bias) {
        bias_depth = (a_stream_depth == 0 || n_subblocks * m_subblocks > 1) ? BIAS_DEPTH_BLOCKS : 1;
    }

    // ---- The plan ----
    auto u32 = [](i64 v) { return static_cast<uint32_t>(v); };
    p.bm = u32(bm);
    p.bn = u32(bn);
    p.num_k_slices = u32(num_k_slices);
    p.k_slice_tiles = u32(k_slice_tiles);
    p.fan_in = u32(fan_in);
    p.stream_k = stream_k;
    p.num_row_slabs = u32(num_row_slabs);
    if (num_row_slabs > 1) {
        p.slab_bounds_by_m_block = std::move(slab_bounds_by_m_block);
    }
    p.num_blocks_m = u32(num_blocks_m);
    p.num_blocks_n = u32(num_blocks_n);
    p.num_blocks = u32(num_blocks);
    p.num_units = u32(num_units);
    p.max_children = u32(max_children);
    p.mcast_2d = mcast_2d;
    p.a_stream_slice_rows = u32(a_stream_slice_rows);
    p.a_stream_depth = u32(a_stream_depth);
    p.b_stream_depth = u32(b_stream_depth);
    p.n_subblocks = u32(n_subblocks);
    p.m_subblocks = u32(m_subblocks);
    p.kstream_b_on_writer = on_2d && b_stream_depth != 0 && kstream_b_writer;
    p.core_cols = u32(core_cols);
    p.core_rows = u32(core_rows);
    p.k_chunk_tiles = u32(k_chunk_tiles);
    p.num_k_chunks = u32(num_k_chunks);
    p.last_k_chunk_tiles = u32(last_k_chunk_tiles);
    p.num_a_slices = u32(num_a_slices);
    p.num_b_slices = u32(num_b_slices);
    p.num_a_read_slices = u32(num_a_read_slices);
    p.a_read_split = u32(a_read_split);
    p.a_slice_unit_rows = u32(a_slice_unit_rows);
    p.a_read_after_b = a_read_after_b;
    p.out_subblock_h = u32(out_subblock_h);
    p.out_subblock_w = u32(out_subblock_w);
    p.splat_words = splat_words;
    p.transpose_a_in_l1 = transpose_a_in_l1;
    p.a_chunk_tiles = u32(a_chunk_tiles);
    p.b_chunk_tiles = u32(b_chunk_depth * b_window_tiles);
    p.out_block_tiles = u32(out_block_tiles);
    p.partial_tiles = u32(partial_tiles);
    p.bias_depth = u32(bias_depth);
    return p;
}

}  // namespace

bool PlanInputs::operator<(const PlanInputs& o) const {
    auto tie = [](const PlanInputs& x) {
        return std::tie(
            x.fp32,
            x.batch,
            x.m_tiles_per_image,
            x.tensor_k_tiles,
            x.k_pad_valid,
            x.tensor_n_tiles,
            x.fold_batch,
            x.m_rows_last,
            x.transpose_a,
            x.transpose_b,
            x.has_bias,
            x.has_residual,
            x.tile_a,
            x.tile_b,
            x.tile_out,
            x.tile_fp32,
            x.bias_page_bytes,
            x.grid_x,
            x.grid_y,
            x.num_dram_banks,
            x.math_fidelity,
            x.dst_full_sync_en);
    };
    return tie(*this) < tie(o);
}

const Plan& solve_plan(const PlanInputs& in) {
    static std::mutex mutex;
    static std::map<PlanInputs, Plan> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    if (auto it = memo.find(in); it != memo.end()) {
        return it->second;
    }
    TT_FATAL(
        in.batch > 0 && in.m_tiles_per_image > 0 && in.tensor_k_tiles > 0 && in.tensor_n_tiles > 0,
        "aten_mm: empty operands");
    TT_FATAL(in.tile_a > 0 && in.tile_b > 0 && in.grid_x > 0 && in.grid_y > 0, "aten_mm: invalid plan inputs");
    const bool full_sync = in.fp32 ? true : in.dst_full_sync_en;
    const Solver solver{
        .in = in,
        .g = Geometry{in},
        .grid_x = in.grid_x,
        .grid_y = in.grid_y,
        .num_grid_cores = static_cast<i64>(in.grid_x) * in.grid_y,
        .tile_a = in.tile_a,
        .tile_b = in.tile_b,
        .tile_out = in.tile_out,
        .tile_fp32 = in.tile_fp32,
        .bias_bytes = in.bias_page_bytes,
        .dest_tiles = full_sync ? DEST_TILES_FP32_FULL_SYNC : DEST_TILES_FP32_HALF_SYNC,
        .transpose_a_in_l1 = in.transpose_a && !in.fp32,
        .a_trim_tile = a_trim_rows(in) != 0 ? a_trim_tile_bytes(in.tile_a, a_trim_rows(in)) : in.tile_a,
    };
    return memo.emplace(in, solver.solve()).first->second;
}

uint32_t a_trim_rows(const PlanInputs& in) {
    if (in.fp32 || in.transpose_a || in.m_tiles_per_image != 1 || in.m_rows_last >= TILE) {
        return 0;
    }
    return in.m_rows_last;
}

uint32_t a_trim_tile_bytes(uint32_t tile_a, uint32_t rows) {
    const uint32_t face_bytes = tile_a / 4;
    const uint32_t row_bytes = face_bytes / 16;
    return rows <= 16 ? 2 * rows * row_bytes : 2 * face_bytes + 2 * (rows - 16) * row_bytes;
}

std::pair<uint32_t, uint32_t> k_windows(uint32_t core_k_tiles, uint32_t k_chunk_tiles) {
    const uint32_t num_k_chunks = (core_k_tiles + k_chunk_tiles - 1) / k_chunk_tiles;
    return {num_k_chunks, core_k_tiles - ((num_k_chunks - 1) * k_chunk_tiles)};
}

uint32_t k_rotation_period(
    uint32_t core_k_chunks,
    uint32_t k_chunk_tiles,
    std::optional<uint32_t> first_slice_windows,
    uint32_t num_dram_banks) {
    uint32_t period = std::min(core_k_chunks, num_dram_banks / std::gcd(k_chunk_tiles, num_dram_banks));
    if (first_slice_windows.has_value()) {
        period = std::min(period, *first_slice_windows);
    }
    return std::max<uint32_t>(1, period);
}

std::pair<uint32_t, uint32_t> split_k_unit(uint32_t unit, uint32_t num_blocks_n, uint32_t num_k_slices) {
    const uint32_t n_block = unit % num_blocks_n;
    const uint32_t k_slice = (unit / num_blocks_n) % num_k_slices;
    const uint32_t block_row = unit / (num_blocks_n * num_k_slices);
    return {(block_row * num_blocks_n) + n_block, k_slice};
}

uint32_t split_k_unit_id(uint32_t block_id, uint32_t k_slice, uint32_t num_blocks_n, uint32_t num_k_slices) {
    const uint32_t block_row = block_id / num_blocks_n;
    const uint32_t n_block = block_id % num_blocks_n;
    return (((block_row * num_k_slices) + k_slice) * num_blocks_n) + n_block;
}

uint32_t mcast_2d_a_sender(uint32_t m_block, uint32_t num_blocks_n) {
    return m_block % num_blocks_n;  // MCAST_2D_DIAGONAL
}

const CombineTree& combine_tree(uint32_t num_k_slices, uint32_t fan_in) {
    static std::mutex mutex;
    static std::map<std::pair<uint32_t, uint32_t>, CombineTree> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    if (auto it = memo.find({num_k_slices, fan_in}); it != memo.end()) {
        return it->second;
    }
    TT_FATAL(fan_in >= 2 || num_k_slices <= 1, "aten_mm: combine-tree fan-in {} below 2", fan_in);
    CombineTree tree;
    tree.parent.assign(num_k_slices, std::nullopt);
    tree.slot.assign(num_k_slices, 0);
    tree.children.assign(num_k_slices, {});
    std::vector<uint32_t> level(num_k_slices);
    std::iota(level.begin(), level.end(), 0u);
    while (level.size() > 1) {
        std::vector<uint32_t> heads;
        for (size_t i = 0; i < level.size(); i += fan_in) {
            const size_t end = std::min(level.size(), i + fan_in);
            const uint32_t head = level[end - 1];
            for (size_t j = i; j + 1 < end; ++j) {
                const uint32_t child = level[j];
                tree.parent[child] = head;
                tree.slot[child] = static_cast<uint32_t>(tree.children[head].size());
                tree.children[head].push_back(child);
            }
            heads.push_back(head);
        }
        level = std::move(heads);
    }
    return memo.emplace(std::make_pair(num_k_slices, fan_in), std::move(tree)).first->second;
}

std::vector<std::pair<uint32_t, uint32_t>> stream_k_runs(uint32_t num_units, uint32_t num_grid_cores) {
    const uint32_t base = num_units / num_grid_cores;
    const uint32_t extra = num_units % num_grid_cores;
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    uint32_t start = 0;
    for (uint32_t c = 0; c < std::min(num_grid_cores, num_units); ++c) {
        const uint32_t n = base + (c < extra ? 1 : 0);
        runs.emplace_back(start, n);
        start += n;
    }
    return runs;
}

std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> stream_k_segments(
    uint32_t unit_start, uint32_t num_units, uint32_t kt) {
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> segs;
    uint32_t u = unit_start;
    const uint32_t end = unit_start + num_units;
    while (u < end) {
        const uint32_t b = u / kt;
        const uint32_t hi = std::min(end, (b + 1) * kt);
        segs.emplace_back(b, u - (b * kt), hi - (b * kt));
        u = hi;
    }
    return segs;
}

std::map<uint32_t, std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>> stream_k_pieces(
    const std::vector<std::pair<uint32_t, uint32_t>>& runs, uint32_t kt) {
    std::map<uint32_t, std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>> pieces;
    for (uint32_t rank = 0; rank < runs.size(); ++rank) {
        const auto segs = stream_k_segments(runs[rank].first, runs[rank].second, kt);
        for (uint32_t i = 0; i < segs.size(); ++i) {
            const auto [b, k0, k1] = segs[i];
            pieces[b].emplace_back(k0, k1, rank, i);
        }
    }
    for (auto& [b, ps] : pieces) {
        std::sort(ps.begin(), ps.end());
    }
    return pieces;
}

}  // namespace ttnn::operations::aten_mm::planner
