// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_planner.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include <tt-metalium/utils/math.hpp>

#include "kernels/indexer_fused_args.hpp"
#include "kernels/indexer_fused_roles.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::indexer_fused::planner {

using namespace tt::tt_metal;
namespace cb = ::indexer_fused::cb;

uint32_t dtype_tile_bytes(DataType dt) { return tt::tile_size(datatype_to_dataformat_converter(dt)); }

uint32_t cb_page_size(const CbSpec& c) { return c.page_size != 0 ? c.page_size : dtype_tile_bytes(c.dtype); }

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
        static_cast<uint32_t>(in.dtypes.cache),
        static_cast<uint32_t>(in.rope),
        static_cast<uint32_t>(in.ssmax)};
}

QSplit q_split(uint32_t H, bool rope) {
    const uint32_t Nq_t = kTileRowTiles * H;
    const uint32_t unit = rope ? kTileRowTiles : 1;  // RoPE: a Q core holds whole heads
    uint32_t num_q = 0;
    for (uint32_t n = kQGridX; n <= kQGridX * kQGridYMax; n += kQGridX) {
        if (Nq_t % n == 0 && (Nq_t / n) % unit == 0) {
            num_q = n;
        }
    }
    if (num_q == 0) {
        throw std::invalid_argument(
            fmt::format("indexer_fused: H={} gives {} q columns, which do not split over whole Q rows", H, Nq_t));
    }
    return {num_q, Nq_t / num_q};
}

namespace {

// (rows per chunk, chunks in flight) of cb_q_out and the cos / sin stream (q_out_chunks).
std::pair<uint32_t, uint32_t> q_out_chunks(uint32_t Rb, uint32_t rows) {
    return {rows, std::min(kDepthRope, Rb / rows)};
}

void push_rope_cbs(
    std::vector<CbSpec>& cbs,
    std::array<uint32_t, 5> ids,  // cos / sin rows, rotation, trans_matrix, [T@Rot rows 0..1 ; Rot], rope matmul input
    uint32_t cs_pages,
    uint32_t rope_in_pages) {
    const auto bf16 = DataType::BFLOAT16;
    cbs.push_back({ids[0], bf16, cs_pages, 0});
    cbs.push_back({ids[1], bf16, kRopeTiles, 0});
    cbs.push_back({ids[2], bf16, 1, 0});
    cbs.push_back({ids[3], bf16, kRopeExtTiles, 0});
    cbs.push_back({ids[4], bf16, rope_in_pages, 0});
}

int64_t cb_bytes(const std::vector<CbSpec>& cbs) {
    int64_t bytes = 0;
    for (const auto& c : cbs) {
        bytes += int64_t{c.pages} * cb_page_size(c);
    }
    return bytes;
}

// The call's geometry without the L1 solve (blocking and q_out chunks unset).
Plan build_geometry(const PlanInputs& in) {
    Plan p{};
    p.in = in;
    p.sp = in.sp_axis == 0 ? in.mesh_rows : in.mesh_cols;
    p.G = in.sp_axis == 0 ? in.mesh_cols : in.mesh_rows;
    p.ring = in.ring && p.G >= 3;
    p.L = in.num_links;
    p.S_t = in.S / tt::constants::TILE_HEIGHT;
    p.Rb = p.S_t / p.G;
    p.Kt_a = in.Hs / tt::constants::TILE_WIDTH;
    p.Kt_q = in.Q / tt::constants::TILE_WIDTH;
    p.Nq_t = kTileRowTiles * in.H;
    p.Hw = in.H / tt::constants::TILE_WIDTH;
    p.E = kTileRowTiles + p.Hw;
    p.gx = in.grid_x;
    p.gy = in.grid_y;

    constexpr uint32_t qx = kQGridX;
    TT_FATAL(qx < p.gx && kQGridYMax + 1 <= p.gy, "Q rectangle does not fit the grid");
    const QSplit split = q_split(in.H, in.rope);
    const uint32_t num_q = split.num_q;
    p.num_q = num_q;
    const uint32_t qy = num_q / qx;
    p.C = split.C;
    for (uint32_t y = 0; y < qy; ++y) {
        for (uint32_t x = 0; x < qx; ++x) {
            p.q_cores.emplace_back(x, 1 + y);
        }
    }
    const uint32_t banks = in.dram_banks;
    TT_FATAL(banks > 0, "indexer_fused: no DRAM banks");
    const uint32_t per_bank = p.Nq_t / banks;
    const bool stride_ok = !in.rope && p.Nq_t % banks == 0 && per_bank % p.C == 0;
    p.col_stride = stride_ok ? banks : 1;  // bank-strided Q columns where they split evenly
    p.q_n0.resize(num_q);
    for (uint32_t i = 0; i < num_q; ++i) {
        p.q_n0[i] = p.col_stride == 1 ? i * p.C : ((i * p.C % per_bank) * banks) + (i * p.C / per_bank);
    }
    p.q_crs = CoreRangeSet(CoreRange(CoreCoord(0, 1), CoreCoord(qx - 1, qy)));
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
    const uint32_t a_cells_max = std::min((p.gx - qx) * (p.gy - 1), kMaxMatmulCores - p.num_q);
    TT_FATAL(p.S_t > 0 && a_cells_max > 0, "indexer_fused: no rows to place (S_t={})", p.S_t);
    p.R = tt::div_up(p.S_t, std::min(p.S_t, a_cells_max));
    const uint32_t used = tt::div_up(p.S_t, p.R);
    const uint32_t aw = tt::div_up(used, a_h);
    const uint32_t ah = tt::div_up(used, aw);
    for (uint32_t c = 0; c < aw * ah; ++c) {
        p.cells.emplace_back(a_x0 + (c / ah), 1 + (c % ah));
    }
    p.cells_crs = CoreRangeSet(CoreRange(CoreCoord(a_x0, 1), CoreCoord(a_x0 + aw - 1, ah)));
    p.num_cells = static_cast<uint32_t>(p.cells.size());
    if (p.R > p.Rb) {
        throw std::invalid_argument(fmt::format(
            "indexer_fused: S={} over G={} leaves {} tile rows per TP rank, fewer than the {} rows per A cell",
            in.S,
            p.G,
            p.Rb,
            p.R));
    }

    const int64_t x0 = static_cast<int64_t>(p.gx / 2) - p.L;
    constexpr uint32_t free_row = kQGridYMax + 1;
    // One fixed sender each: qr below the Q rectangle (else the port row's left corner), [wk | wp] at the port row's
    // right end.
    if (free_row < p.gy) {
        p.qr_senders = {CoreCoord(0, free_row)};
    } else {
        p.qr_senders = {CoreCoord(0, 0)};
    }
    p.kw_senders = {CoreCoord(p.gx - 1, 0)};
    p.ports.resize(2 * p.L);
    for (uint32_t l = 0; l < p.L; ++l) {
        for (const uint32_t d : {FWD, BWD}) {
            p.ports[port_index(d, l)] = CoreCoord(static_cast<uint32_t>(x0 + (2 * l) + d), 0);
        }
    }
    p.ports_crs = merged(p.ports);
    TT_FATAL(p.L > 0, "indexer_fused: num_links must be positive");
    p.mailbox_slots = tt::div_up(p.num_cells, p.L);
    p.slot_tiles = std::max<uint32_t>(kTileRowTiles, p.Hw);  // a k entry or a w entry
    return p;
}

std::mutex& planner_mutex() {
    static std::mutex m;
    return m;
}

// Called under planner_mutex() only, and its plan is read under it: an eviction cannot happen while one is in use.
const Plan& geometry_for(const PlanInputs& in) {
    static LruCache<Plan> cache(kCacheCapacity);
    const auto key = inputs_key(in);
    if (const Plan* hit = cache.find(key)) {
        return *hit;
    }
    return cache.insert(key, build_geometry(in));
}

std::string coord_str(uint32_t r, uint32_t c) { return fmt::format("({}, {})", r, c); }

}  // namespace

uint32_t largest_divisor_le(uint32_t n, uint32_t cap) {
    TT_FATAL(n > 0 && cap > 0, "indexer_fused: no divisor of {} at most {}", n, cap);
    for (uint32_t d = std::min(n, cap); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

CoreRangeSet merged(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

std::array<uint32_t, 2> Plan::rows_of(uint32_t c) const {
    const uint32_t r0 = c * R;
    return {r0, r0 >= S_t ? 0u : std::min(R, S_t - r0)};
}

std::vector<CbSpec> q_cbs(const Plan& p, uint32_t kb_q, uint32_t rope_rows, uint32_t row_blocks) {
    const uint32_t Rbp = p.Rb / row_blocks;
    const auto [out_rows, out_depth] = q_out_chunks(Rbp, p.in.rope ? rope_rows : Rbp);
    std::vector<CbSpec> cbs{
        {cb::QR_BLOCK, p.in.dtypes.qr, kDepthQ * Rbp * kb_q, 0},
        {cb::WQB_BLOCK,
         p.in.ssmax ? DataType::BFLOAT16 : p.in.dtypes.weight,
         kDepthQ * kb_q * p.C,
         0},  // wqb_depth() == DEPTH_Q
        {cb::Q_OUT, DataType::BFLOAT8_B, out_depth * out_rows * p.C, 0},
    };
    // NoPE direct queries go straight from the SSMax multiply to Q_OUT.
    if (!p.in.ssmax || p.in.rope) {
        cbs.push_back({cb::Q_INTERM, DataType::FLOAT32, Rbp * p.C, 0});
    }
    if (p.in.ssmax) {
        cbs.push_back({cb::PROJECTED_Q, DataType::BFLOAT16, Rbp * p.C, 0});
        cbs.push_back({cb::Q_SCALE, DataType::BFLOAT16, Rbp * p.C, 0});
    }
    if (p.in.rope) {
        push_rope_cbs(
            cbs,
            {cb::Q_ROPE_CS, cb::Q_ROT, cb::Q_TRANS, cb::Q_ROT_EXT, cb::Q_ROPE_IN},
            out_depth * kRopeCsTiles * out_rows,
            out_rows * p.C / kTileRowTiles * kRopeK);
    }
    return cbs;
}

std::vector<CbSpec> a_cbs(const Plan& p, uint32_t depth_wp, uint32_t row_blocks) {
    const auto f32 = DataType::FLOAT32;
    const uint32_t Rp = ::indexer_fused::rows_per_block(p.R, row_blocks);
    const uint32_t Hw = p.Hw;
    std::vector<CbSpec> cbs{
        {cb::HIDDEN_BAND, p.in.dtypes.act, Rp * p.Kt_a, 0},
        {cb::WK_BLOCK, p.in.dtypes.weight, kDepthA * p.kb_a * kTileRowTiles, 0},
        {cb::WP_BLOCK, p.in.dtypes.wp, depth_wp * p.kb_a * Hw, 0},
        {cb::META, DataType::UINT32, 1, kMetaStride},
        {cb::GAMMA, p.in.dtypes.affine, kTileRowTiles, 0},
        {cb::BETA, p.in.dtypes.affine, kTileRowTiles, 0},
        {cb::IDENT, DataType::BFLOAT16, 1, 0},
        {cb::K_PARTIAL, f32, Rp * kTileRowTiles, 0},
        {cb::W_PARTIAL, f32, Rp * Hw, 0},
        // Never pushed: the plain fp32 format the key LayerNorm's DEST -> SrcA moves are configured from (* gamma,
        // + beta). K_PARTIAL / W_PARTIAL / RELAY_ACC unpack to DEST (UnpackToDestFp32): configured from one of them,
        // the move would run at bf16 precision.
        {cb::FP32_SRCA_FMT, f32, 1, 0},
        {cb::K_CACHE, p.in.dtypes.cache, Rp * kTileRowTiles, 0},
        {cb::WEIGHTS_OUT, DataType::BFLOAT16, Rp * Hw, 0},
        {cb::META_WRITER, DataType::UINT32, 1, (3 * kMetaStride) + ::indexer_fused::writer_tables_bytes(Rp)},
        {cb::RELAY_ACC, f32, kTileRowTiles, 0},
    };
    if (p.in.ssmax && !p.in.rope) {
        cbs.push_back({cb::A_ROT, DataType::BFLOAT16, kRopeTiles, 0});
        cbs.push_back({cb::K_NORM, DataType::BFLOAT16, kTileRowTiles, 0});
    }
    if (p.in.rope) {
        // cb_k_norm is pushed once per row block (indexed reads must not wrap)
        cbs.push_back({cb::K_NORM, f32, Rp * kTileRowTiles, 0});
        push_rope_cbs(
            cbs, {cb::A_ROPE_CS, cb::A_ROT, cb::A_TRANS, cb::A_ROT_EXT, cb::A_ROPE_IN}, kRopeCsTiles * Rp, kRopeK * Rp);
    }
    return cbs;
}

std::vector<CbSpec> exchange_cbs(const Plan& p, uint32_t row_blocks) {
    const uint32_t Rp = ::indexer_fused::rows_per_block(p.R, row_blocks);
    const uint32_t k_tiles = Rp * kTileRowTiles;
    const uint32_t w_tiles = Rp * p.Hw;
    return {
        {cb::KW_SEND, kExchangeDtype, Rp * p.E, 0},
        {cb::LAND_K_FWD, kExchangeDtype, k_tiles, 0},
        {cb::LAND_K_BWD, kExchangeDtype, k_tiles, 0},
        {cb::LAND_W_FWD, kExchangeDtype, w_tiles, 0},
        {cb::LAND_W_BWD, kExchangeDtype, w_tiles, 0},
        {cb::SYNC,
         DataType::UINT32,
         1,
         (::indexer_fused::kSyncArriveSlots + p.mailbox_slots) * ::indexer_fused::kSyncSlotBytes},
    };
}

std::vector<CbSpec> port_cbs(const Plan& p, uint32_t row_blocks) {
    // port_reader's tables (port_tables_bytes): a PortCell and its block's PortEntries per served cell.
    const uint32_t Rp = ::indexer_fused::rows_per_block(p.R, row_blocks);
    return {
        {cb::PORT_STAGE, kExchangeDtype, kDepthPort * p.slot_tiles, 0},
        {cb::PORT_DESC, DataType::UINT32, kDepthPort, kDescBytes},
        {cb::PORT_META, DataType::UINT32, 1, kMetaStride + ::indexer_fused::port_tables_bytes(p.mailbox_slots, Rp)},
    };
}

namespace {

int64_t cb_budget(uint64_t free_l1) { return static_cast<int64_t>(free_l1) - int64_t{kL1Reserve}; }

// The A cells and the ports hold the exchange CBs below their own.
bool a_fits(const Plan& p, uint32_t depth_wp, uint32_t row_blocks, int64_t budget) {
    const int64_t exchange = cb_bytes(exchange_cbs(p, row_blocks));
    return exchange + cb_bytes(a_cbs(p, depth_wp, row_blocks)) <= budget &&
           exchange + cb_bytes(port_cbs(p, row_blocks)) <= budget;
}

// The blocking in `row_blocks` row blocks, or the refusal when it does not fit.
std::variant<Blocking, std::string> solve_in(const Plan& p, uint32_t row_blocks, int64_t budget) {
    const uint32_t Rbp = p.Rb / row_blocks;
    std::vector<uint32_t> rr_opts;
    if (p.in.rope) {
        for (uint32_t d = std::min(Rbp, kRopeRowsMax); d > 0; --d) {
            if (Rbp % d == 0) {
                rr_opts.push_back(d);
            }
        }
    } else {
        rr_opts.push_back(Rbp);
    }
    bool found = false;
    std::pair<uint32_t, uint32_t> best{0, 0};
    for (uint32_t d = 1; d <= kKbQMax; ++d) {
        for (const uint32_t rr : rr_opts) {
            if (p.Kt_q % d == 0 && cb_bytes(q_cbs(p, d, rr, row_blocks)) <= budget) {
                best = found ? std::max(best, std::pair{d, rr}) : std::pair{d, rr};
                found = true;
            }
        }
    }
    if (!found) {
        return fmt::format(
            "indexer_fused: the Q block (Rb={} in {} row block(s), C={}) does not fit L1", p.Rb, row_blocks, p.C);
    }
    const uint32_t num_kb_a = p.Kt_a / p.kb_a;
    // The k relays run before the w partial, so cb_wp_block deepens to up to kDepthWpMax K-blocks as L1 allows.
    uint32_t depth_wp = kDepthA;
    for (uint32_t d = std::max(kDepthA, std::min(kDepthWpMax, num_kb_a)); d > kDepthA; --d) {
        depth_wp = d;
        if (a_fits(p, d, row_blocks, budget)) {
            break;
        }
        depth_wp = kDepthA;
    }
    if (!a_fits(p, depth_wp, row_blocks, budget)) {
        return fmt::format(
            "indexer_fused: the A band (R={} in {} row block(s), Kt_a={}) does not fit L1", p.R, row_blocks, p.Kt_a);
    }
    return Blocking{.kb_q = best.first, .rope_rows = best.second, .depth_wp = depth_wp, .row_blocks = row_blocks};
}

}  // namespace

bool blocking_fits(const PlanInputs& inputs, const Blocking& blocking, uint64_t free_l1) {
    const std::lock_guard<std::mutex> lock(planner_mutex());
    const Plan& p = geometry_for(inputs);
    const int64_t budget = cb_budget(free_l1);
    return cb_bytes(q_cbs(p, blocking.kb_q, blocking.rope_rows, blocking.row_blocks)) <= budget &&
           a_fits(p, blocking.depth_wp, blocking.row_blocks, budget);
}

Blocking solve_blocking(const PlanInputs& inputs, uint64_t free_l1, std::optional<uint32_t> row_blocks) {
    const std::lock_guard<std::mutex> lock(planner_mutex());
    const Plan& p = geometry_for(inputs);
    const int64_t budget = cb_budget(free_l1);
    std::string refusal;
    for (uint32_t b = row_blocks.value_or(1); b <= row_blocks.value_or(p.Rb); ++b) {
        if (p.Rb % b != 0) {
            continue;
        }
        auto solved = solve_in(p, b, budget);
        if (auto* blocking = std::get_if<Blocking>(&solved)) {
            return *blocking;
        }
        refusal = std::get<std::string>(std::move(solved));
    }
    throw std::invalid_argument(refusal);
}

std::shared_ptr<const Plan> plan_for(const PlanInputs& inputs, const Blocking& blocking) {
    const std::lock_guard<std::mutex> lock(planner_mutex());
    static LruCache<std::shared_ptr<const Plan>> cache(kCacheCapacity);
    auto key = inputs_key(inputs);
    key.push_back(blocking.kb_q);
    key.push_back(blocking.rope_rows);
    key.push_back(blocking.depth_wp);
    key.push_back(blocking.row_blocks);
    if (const auto* hit = cache.find(key)) {
        return *hit;
    }
    Plan p = geometry_for(inputs);
    TT_FATAL(blocking.rope_rows > 0 && blocking.kb_q > 0, "indexer_fused: invalid blocking");
    p.blocking = blocking;
    TT_FATAL(
        blocking.row_blocks > 0 && p.Rb % blocking.row_blocks == 0,
        "indexer_fused: {} row blocks do not divide Rb={}",
        blocking.row_blocks,
        p.Rb);
    const auto [rows, depth] = q_out_chunks(p.Rb / blocking.row_blocks, blocking.rope_rows);
    p.q_out_rows = rows;
    p.q_out_depth = depth;
    return cache.insert(key, std::make_shared<const Plan>(std::move(p)));
}

std::array<uint32_t, 2> st_of(uint32_t row, uint32_t col, uint32_t sp_axis) {
    return sp_axis == 0 ? std::array<uint32_t, 2>{row, col} : std::array<uint32_t, 2>{col, row};
}

TpFabric discover_tp_fabric(const tt::tt_metal::distributed::MeshDevice& mesh, uint32_t sp_axis) {
    using tt::tt_metal::distributed::MeshCoordinate;
    const auto& shape = mesh.shape();
    const uint32_t rows = shape[0];
    const uint32_t cols = shape[1];
    // Keyed by the mesh id and shape (a reshape keeps the id), never walked per call: the hops are proved once.
    std::vector<uint32_t> key{static_cast<uint32_t>(mesh.id()), rows, cols, sp_axis};
    const std::lock_guard<std::mutex> lock(planner_mutex());
    static LruCache<TpFabric> cache(kCacheCapacity);
    if (const TpFabric* hit = cache.find(key)) {
        return *hit;
    }
    const uint32_t sp = sp_axis == 0 ? rows : cols;
    const uint32_t G = sp_axis == 0 ? cols : rows;
    // The open fabric decides: what every other collective on this axis runs (the models' per_axis_topology).
    const bool ring = ttnn::ccl::get_axis_topology(mesh, tt::tt_fabric::GetFabricConfig(mesh), 1 - sp_axis) ==
                      tt::tt_fabric::Topology::Ring;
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
    const TpFabric result{.ring = ring, .links = n.value_or(0)};
    cache.insert(key, result);
    return result;
}

}  // namespace ttnn::operations::experimental::indexer_fused::planner
