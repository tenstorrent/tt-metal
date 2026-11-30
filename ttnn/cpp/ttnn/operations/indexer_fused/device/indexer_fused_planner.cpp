// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::indexer_fused::planner {

using namespace tt::tt_metal;

namespace {

uint32_t largest_divisor_le(uint32_t n, uint32_t cap) {
    TT_FATAL(n > 0 && cap > 0, "indexer_fused: no divisor of {} at most {}", n, cap);
    for (uint32_t d = std::min(n, cap); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

int64_t dtype_tile_bytes(DataType dt) {
    return static_cast<int64_t>(tt::tile_size(datatype_to_dataformat_converter(dt)));
}

CoreRangeSet rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return CoreRangeSet(CoreRange(CoreCoord(x0, y0), CoreCoord(x1, y1)));
}

CoreRangeSet merged(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

std::vector<uint32_t> inputs_key(const PlanInputs& in) {
    return {
        in.mesh_rows,
        in.mesh_cols,
        in.grid_x,
        in.grid_y,
        in.dram_banks,
        in.S,
        in.Hs,
        in.Q,
        in.H,
        in.sp_axis,
        static_cast<uint32_t>(in.ring),
        in.num_links,
        static_cast<uint32_t>(in.dtypes.act),
        static_cast<uint32_t>(in.dtypes.qr),
        static_cast<uint32_t>(in.dtypes.weight),
        static_cast<uint32_t>(in.dtypes.wp),
        static_cast<uint32_t>(in.dtypes.affine),
        static_cast<uint32_t>(in.rope)};
}

// (rows per chunk, chunks in flight) of cb_q_out and the cos / sin stream (q_out_chunks).
std::pair<uint32_t, uint32_t> q_out_chunks(uint32_t Rb, uint32_t rows) {
    return {rows, std::min(kDepthRope, Rb / rows)};
}

// Every Q-group CB's bytes at (kb_q, rope_rows), interm in fp32 (_q_cbs as the budget sizes it).
int64_t q_cb_bytes(const Plan& p, uint32_t kb_q, uint32_t rope_rows) {
    const auto [out_rows, out_depth] = q_out_chunks(p.Rb, p.in.rope ? rope_rows : p.Rb);
    const int64_t bf16 = dtype_tile_bytes(DataType::BFLOAT16);
    int64_t bytes = 0;
    bytes += int64_t{kDepthQ} * p.Rb * kb_q * dtype_tile_bytes(p.in.dtypes.qr);
    bytes += int64_t{kDepthQ} * kb_q * p.C * dtype_tile_bytes(p.in.dtypes.weight);  // wqb_depth() == DEPTH_Q
    bytes += int64_t{p.Rb} * p.C * dtype_tile_bytes(DataType::FLOAT32);
    bytes += int64_t{out_depth} * out_rows * p.C * dtype_tile_bytes(DataType::BFLOAT8_B);
    if (p.in.rope) {
        bytes += int64_t{out_depth} * 4 * out_rows * bf16;
        bytes += 16 * bf16;
        bytes += bf16;
        bytes += int64_t{kRopeK} * 4 * bf16;
        bytes += int64_t{(out_rows * p.C) / 4} * kRopeK * bf16;
    }
    return bytes;
}

// Every locally allocated A-group CB's bytes at depth_wp (_a_cbs).
int64_t a_cb_bytes(const Plan& p, uint32_t depth_wp) {
    const int64_t f32 = dtype_tile_bytes(DataType::FLOAT32);
    const int64_t bf16 = dtype_tile_bytes(DataType::BFLOAT16);
    const int64_t R = p.R;
    const int64_t Hw = p.Hw;
    int64_t bytes = 0;
    bytes += R * p.Kt_a * dtype_tile_bytes(p.in.dtypes.act);
    bytes += int64_t{kDepthA} * p.kb_a * 4 * dtype_tile_bytes(p.in.dtypes.weight);
    bytes += int64_t{depth_wp} * p.kb_a * Hw * dtype_tile_bytes(p.in.dtypes.wp);
    bytes += kMetaStride;
    bytes += 2 * 4 * dtype_tile_bytes(p.in.dtypes.affine);
    bytes += bf16;
    bytes += R * 4 * f32;
    bytes += R * Hw * f32;
    bytes += f32;
    bytes += R * 4 * dtype_tile_bytes(DataType::BFLOAT8_B);
    bytes += R * Hw * bf16;
    bytes += 3 * kMetaStride;
    bytes += 4 * f32;
    if (p.in.rope) {
        bytes += R * 4 * f32;
        bytes += 4 * R * bf16;
        bytes += 16 * bf16;
        bytes += bf16;
        bytes += int64_t{kRopeK} * 4 * bf16;
        bytes += int64_t{kRopeK} * R * bf16;
    }
    return bytes;
}

// Plan.__init__ without the L1 solve (blocking and q_out chunks unset).
Plan build_geometry(const PlanInputs& in) {
    Plan p{};
    p.in = in;
    p.sp = in.sp_axis == 0 ? in.mesh_rows : in.mesh_cols;
    p.G = in.sp_axis == 0 ? in.mesh_cols : in.mesh_rows;
    p.ring = in.ring && p.G >= 3;
    p.L = in.num_links;
    p.S_t = in.S / 32;
    p.Rb = p.S_t / p.G;
    p.Kt_a = in.Hs / 32;
    p.Kt_q = in.Q / 32;
    p.Nq_t = 4 * in.H;
    p.Hw = in.H / 32;
    p.E = 4 + p.Hw;
    p.gx = in.grid_x;
    p.gy = in.grid_y;

    constexpr uint32_t qx = kQGridX;
    TT_FATAL(qx < p.gx && kQGridYMax + 1 <= p.gy, "Q rectangle does not fit the grid");
    const uint32_t unit = in.rope ? 4 : 1;
    uint32_t num_q = 0;
    for (uint32_t n = qx; n <= qx * kQGridYMax; n += qx) {
        if (p.Nq_t % n == 0 && (p.Nq_t / n) % unit == 0) {
            num_q = n;
        }
    }
    TT_FATAL(num_q > 0, "{} q columns do not split over whole Q rows", p.Nq_t);
    p.num_q = num_q;
    const uint32_t qy = num_q / qx;
    p.C = p.Nq_t / num_q;
    for (uint32_t y = 0; y < qy; ++y) {
        for (uint32_t x = 0; x < qx; ++x) {
            p.q_cores.emplace_back(x, 1 + y);
        }
    }
    const uint32_t banks = in.dram_banks;
    TT_FATAL(banks > 0, "indexer_fused: no DRAM banks");
    const uint32_t per_bank = p.Nq_t / banks;
    const bool stride_ok = !in.rope && p.Nq_t % banks == 0 && per_bank % p.C == 0;
    p.col_stride = stride_ok ? banks : 1;  // Q_COL_MAP == "bank_stride"
    p.q_n0.resize(num_q);
    for (uint32_t i = 0; i < num_q; ++i) {
        p.q_n0[i] = p.col_stride == 1 ? i * p.C : ((i * p.C % per_bank) * banks) + (i * p.C / per_bank);
    }
    p.q_crs = rect(0, 1, qx - 1, qy);
    std::vector<bool> on1(num_q, false);
    if (p.col_stride > 1) {
        std::vector<uint32_t> idx;
        for (uint32_t i = 0; i < num_q; ++i) {
            if (p.q_n0[i] % banks == kWqbNoc1Bank) {
                idx.push_back(i);
            }
        }
        for (size_t k = 0; k < (idx.size() + 1) / 2; ++k) {
            on1[idx[k]] = true;
        }
    }
    for (const bool want : {false, true}) {
        if (std::find(on1.begin(), on1.end(), want) == on1.end()) {
            continue;
        }
        QNocGroup g;
        for (uint32_t i = 0; i < num_q; ++i) {
            if (on1[i] == want) {
                g.cores.push_back(p.q_cores[i]);
            }
        }
        g.crs = merged(g.cores);
        g.noc = want ? NOC::NOC_1 : NOC::NOC_0;
        p.q_noc_groups.push_back(std::move(g));
    }
    p.kb_a = largest_divisor_le(p.Kt_a, kKbAMax);

    const uint32_t a_x0 = qx;
    const uint32_t a_h = p.gy - 1;
    const uint32_t a_cells_max = (p.gx - qx) * (p.gy - 1);
    TT_FATAL(p.S_t > 0 && a_cells_max > 0, "indexer_fused: no rows to place (S_t={})", p.S_t);
    p.R = ceil_div(p.S_t, std::min(p.S_t, a_cells_max));
    const uint32_t used = ceil_div(p.S_t, p.R);
    const uint32_t aw = ceil_div(used, a_h);
    const uint32_t ah = ceil_div(used, aw);
    for (uint32_t c = 0; c < aw * ah; ++c) {
        p.cells.emplace_back(a_x0 + (c / ah), 1 + (c % ah));
    }
    p.cells_crs = rect(a_x0, 1, a_x0 + aw - 1, ah);
    p.num_cells = static_cast<uint32_t>(p.cells.size());
    TT_FATAL(p.R <= p.Rb, "a cell's rows must not span more than two TP ranks (chain ordering)");

    const int64_t x0 = static_cast<int64_t>(p.gx / 2) - p.L;
    const uint32_t kw_rounds = (2 * (p.Kt_a / p.kb_a)) + (in.rope ? 2 : 0);
    constexpr uint32_t free_row = kQGridYMax + 1;
    // QR_SENDERS_MAX = KW_SENDERS_MAX = 1: one fixed sender each.
    if (free_row < p.gy) {
        p.qr_senders = {CoreCoord(0, free_row)};
    } else {
        p.qr_senders = {CoreCoord(0, 0)};
    }
    const int64_t kw_n =
        std::max<int64_t>(1, std::min<int64_t>({1, static_cast<int64_t>(p.gx) - (x0 + 2 * p.L), kw_rounds}));
    for (int64_t i = 0; i < kw_n; ++i) {
        p.kw_senders.emplace_back(static_cast<uint32_t>(p.gx - kw_n + i), 0);
    }
    p.ports.resize(2 * p.L);
    for (uint32_t l = 0; l < p.L; ++l) {
        for (const uint32_t d : {FWD, BWD}) {
            p.ports[port_index(d, l)] = CoreCoord(static_cast<uint32_t>(x0 + (2 * l) + d), 0);
        }
    }
    p.ports_crs = merged(p.ports);
    TT_FATAL(p.L > 0, "indexer_fused: num_links must be positive");
    p.mailbox_slots = ceil_div(p.num_cells, p.L);
    p.slot_tiles = std::max<uint32_t>(4, p.Hw);
    p.scratch_tiles = 3 * p.R * p.E;
    return p;
}

std::mutex& planner_mutex() {
    static std::mutex m;
    return m;
}

const Plan& geometry_for(const PlanInputs& in) {
    static std::map<std::vector<uint32_t>, Plan> cache;
    auto key = inputs_key(in);
    auto it = cache.find(key);
    if (it == cache.end()) {
        it = cache.emplace(std::move(key), build_geometry(in)).first;
    }
    return it->second;
}

std::string coord_str(uint32_t r, uint32_t c) { return fmt::format("({}, {})", r, c); }

}  // namespace

std::array<uint32_t, 2> Plan::rows_of(uint32_t c) const {
    const uint32_t r0 = c * R;
    return {r0, r0 >= S_t ? 0u : std::min(R, S_t - r0)};
}

Blocking solve_blocking(const PlanInputs& inputs, uint64_t free_l1) {
    const std::lock_guard<std::mutex> lock(planner_mutex());
    const Plan& p = geometry_for(inputs);
    const int64_t budget = static_cast<int64_t>(free_l1) - int64_t{kL1Reserve} -
                           (int64_t{p.scratch_tiles} * dtype_tile_bytes(kExchangeDtype));
    std::vector<uint32_t> rr_opts;
    if (inputs.rope) {
        for (uint32_t d = std::min(p.Rb, kRopeRowsMax); d > 0; --d) {
            if (p.Rb % d == 0) {
                rr_opts.push_back(d);
            }
        }
    } else {
        rr_opts.push_back(p.Rb);
    }
    bool found = false;
    std::pair<uint32_t, uint32_t> best{0, 0};
    for (uint32_t d = 1; d <= kKbQMax; ++d) {
        for (const uint32_t rr : rr_opts) {
            if (p.Kt_q % d == 0 && q_cb_bytes(p, d, rr) <= budget) {
                best = found ? std::max(best, std::pair{d, rr}) : std::pair{d, rr};
                found = true;
            }
        }
    }
    if (!found) {
        throw std::invalid_argument(fmt::format("indexer_fused: the Q block (Rb={}, C={}) does not fit L1", p.Rb, p.C));
    }
    const uint32_t num_kb_a = p.Kt_a / p.kb_a;
    uint32_t depth_wp = kDepthA;
    if (kEarlyKRelay) {
        for (uint32_t d = std::max(kDepthA, std::min(kDepthWpMax, num_kb_a)); d > kDepthA; --d) {
            depth_wp = d;
            if (a_cb_bytes(p, d) <= budget) {
                break;
            }
            depth_wp = kDepthA;
        }
    }
    if (a_cb_bytes(p, depth_wp) > budget) {
        throw std::invalid_argument(
            fmt::format("indexer_fused: the A band (R={}, Kt_a={}) does not fit L1", p.R, p.Kt_a));
    }
    return Blocking{.kb_q = best.first, .rope_rows = best.second, .depth_wp = depth_wp};
}

const Plan& plan_for(const PlanInputs& inputs, const Blocking& blocking) {
    const std::lock_guard<std::mutex> lock(planner_mutex());
    static std::map<std::vector<uint32_t>, Plan> cache;
    auto key = inputs_key(inputs);
    key.push_back(blocking.kb_q);
    key.push_back(blocking.rope_rows);
    key.push_back(blocking.depth_wp);
    auto it = cache.find(key);
    if (it == cache.end()) {
        Plan p = geometry_for(inputs);
        TT_FATAL(blocking.rope_rows > 0 && blocking.kb_q > 0, "indexer_fused: invalid blocking");
        p.blocking = blocking;
        const auto [rows, depth] = q_out_chunks(p.Rb, blocking.rope_rows);
        p.q_out_rows = rows;
        p.q_out_depth = depth;
        it = cache.emplace(std::move(key), std::move(p)).first;
    }
    return it->second;
}

std::array<uint32_t, 2> st_of(uint32_t row, uint32_t col, uint32_t sp_axis) {
    return sp_axis == 0 ? std::array<uint32_t, 2>{row, col} : std::array<uint32_t, 2>{col, row};
}

uint32_t discover_links(const tt::tt_metal::distributed::MeshDevice& mesh, uint32_t sp_axis, bool ring) {
    using tt::tt_metal::distributed::MeshCoordinate;
    const auto& shape = mesh.shape();
    const uint32_t rows = shape[0];
    const uint32_t cols = shape[1];
    std::vector<uint32_t> key{static_cast<uint32_t>(mesh.id()), rows, cols, sp_axis, static_cast<uint32_t>(ring)};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const auto node = mesh.get_fabric_node_id(MeshCoordinate(r, c));
            key.push_back(*node.mesh_id);
            key.push_back(node.chip_id);
        }
    }
    const std::lock_guard<std::mutex> lock(planner_mutex());
    static std::map<std::vector<uint32_t>, uint32_t> cache;
    if (const auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    const uint32_t sp = sp_axis == 0 ? rows : cols;
    const uint32_t G = sp_axis == 0 ? cols : rows;
    // coord of (s, t)
    auto coord_of = [&](uint32_t s, uint32_t t) {
        return sp_axis == 0 ? std::array<uint32_t, 2>{s, t} : std::array<uint32_t, 2>{t, s};
    };
    std::optional<uint32_t> n;
    for (uint32_t s = 0; s < sp; ++s) {
        std::vector<std::pair<uint32_t, uint32_t>> hops;
        for (uint32_t t = 0; t + 1 < G; ++t) {
            hops.emplace_back(t, t + 1);
        }
        if (ring) {
            hops.emplace_back(G - 1, 0);
        }
        for (const auto& [ta, tb] : hops) {
            for (const auto& [t_src, t_dst] : {std::pair{ta, tb}, std::pair{tb, ta}}) {
                const auto src = coord_of(s, t_src);
                const auto dst = coord_of(s, t_dst);
                std::vector<uint32_t> links;
                try {
                    links = tt::tt_fabric::get_forwarding_link_indices(
                        mesh,
                        mesh.get_fabric_node_id(MeshCoordinate(src[0], src[1])),
                        mesh.get_fabric_node_id(MeshCoordinate(dst[0], dst[1])));
                } catch (const std::exception& exc) {
                    throw std::invalid_argument(fmt::format(
                        "indexer_fused: no fabric route {} -> {}: {}",
                        coord_str(src[0], src[1]),
                        coord_str(dst[0], dst[1]),
                        exc.what()));
                }
                if (links.empty()) {
                    throw std::invalid_argument(fmt::format(
                        "indexer_fused: no fabric link {} -> {} (Ring needs a wrap link)",
                        coord_str(src[0], src[1]),
                        coord_str(dst[0], dst[1])));
                }
                const auto count = static_cast<uint32_t>(links.size());
                n = n.has_value() ? std::min(*n, count) : count;
            }
        }
    }
    const uint32_t result = n.value_or(0);
    cache.emplace(std::move(key), result);
    return result;
}

TensorSpec exchange_scratch_spec(const Plan& plan) {
    const uint32_t shard_h = plan.scratch_tiles * 32;
    const MemoryConfig mc(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(plan.cells_crs, {shard_h, 32}, ShardOrientation::ROW_MAJOR));
    return TensorSpec(
        ttnn::Shape({plan.num_cells * shard_h, 32}), TensorLayout(kExchangeDtype, PageConfig(Layout::TILE), mc));
}

uint32_t landing_offset_tiles(const Plan& plan, uint32_t part, uint32_t dir) {
    const uint32_t base = plan.R * plan.E;
    if (part == 0) {
        return dir == FWD ? base : base + (4 * plan.R);
    }
    return dir == FWD ? base + (8 * plan.R) : base + (8 * plan.R) + (plan.Hw * plan.R);
}

}  // namespace ttnn::operations::indexer_fused::planner
