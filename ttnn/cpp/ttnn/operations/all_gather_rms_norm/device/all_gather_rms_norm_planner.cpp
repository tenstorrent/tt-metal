// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_rms_norm_planner.hpp"

#include <algorithm>
#include <bit>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

#include <fmt/format.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt_stl/indestructible.hpp>
#include <tt_stl/reflection.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::all_gather_rms_norm::planner {

using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::DataType;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::distributed::MeshDevice;
using ttnn::MeshCoordinate;

namespace {

constexpr uint32_t kTile = tt::constants::TILE_WIDTH;
constexpr uint32_t kTileH = tt::constants::TILE_HEIGHT;
constexpr uint32_t kRecord = agrn_args::RECORD_BYTES;

// The mesh's per-mesh record: found by mesh id and shape (a reshape keeps the id); the fabric node id of every
// coordinate is read once, when the record is created. Every lookup holds agrn_mesh_mutex().
using AgrnMeshId = std::tuple<int64_t, uint32_t, uint32_t>;
using AgrnPlanKey = std::tuple<uint32_t, bool, uint32_t, std::set<std::pair<uint32_t, uint32_t>>>;

struct AgrnMeshRecord {
    uint32_t cols = 0;
    std::vector<tt::tt_fabric::FabricNodeId> nodes;  // row-major
    std::map<std::pair<uint32_t, bool>, std::optional<uint32_t>> links;
    std::map<AgrnPlanKey, MeshPlan> plans;
    const tt::tt_fabric::FabricNodeId& node(const MeshCoordinate& c) const {
        return nodes.at((static_cast<size_t>(c[0]) * cols) + c[1]);
    }
};

std::mutex& agrn_mesh_mutex() {
    static ttsl::Indestructible<std::mutex> mu;
    return mu.get();
}

AgrnMeshRecord& agrn_mesh_record(MeshDevice& mesh) {
    static ttsl::Indestructible<std::map<AgrnMeshId, AgrnMeshRecord>> records;
    const auto& shape = mesh.shape();
    TT_FATAL(shape.dims() == 2, "all_gather_rms_norm: a 2D mesh is required, got {} dims", shape.dims());
    const AgrnMeshId id{static_cast<int64_t>(mesh.id()), shape[0], shape[1]};
    auto& map = records.get();
    if (auto it = map.find(id); it != map.end()) {
        return it->second;
    }
    AgrnMeshRecord rec;
    rec.cols = shape[1];
    rec.nodes.reserve(static_cast<size_t>(shape[0]) * shape[1]);
    for (uint32_t r = 0; r < shape[0]; ++r) {
        for (uint32_t c = 0; c < shape[1]; ++c) {
            rec.nodes.push_back(mesh.get_fabric_node_id(MeshCoordinate(r, c)));
        }
    }
    return map.emplace(id, std::move(rec)).first->second;
}

// fabric_all_gather build_groups: ordered coordinates of each group along cluster_axis.
std::vector<std::vector<MeshCoordinate>> agrn_build_groups(const MeshDevice& mesh, uint32_t cluster_axis) {
    const uint32_t rows = mesh.shape()[0];
    const uint32_t cols = mesh.shape()[1];
    std::vector<std::vector<MeshCoordinate>> groups;
    if (cluster_axis == 0) {
        for (uint32_t c = 0; c < cols; ++c) {
            auto& g = groups.emplace_back();
            for (uint32_t r = 0; r < rows; ++r) {
                g.emplace_back(r, c);
            }
        }
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            auto& g = groups.emplace_back();
            for (uint32_t c = 0; c < cols; ++c) {
                g.emplace_back(r, c);
            }
        }
    }
    return groups;
}

CBDescriptor agrn_cb(
    uint32_t index, uint32_t num_pages, uint32_t page_size, DataType dtype, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = tt::tt_metal::datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

// Packet counter of the host chunk walk: closed packets, runs and pages of the open one, the page id that would
// continue its last run in its bank (merge).
struct AgrnWalkCounter {
    uint32_t count = 0;
    uint32_t runs = 0;
    uint32_t pages = 0;
    int64_t next = -1;
};

void agrn_walk_add(const Walk& w, AgrnWalkCounter& st, uint32_t n, std::optional<int64_t> first) {
    if (w.merge != 0 && w.shard_w == 0 && first.has_value() && st.runs > 0 && *first == st.next) {
        const uint32_t room = w.run_pages - st.pages;
        const uint32_t m = n <= room ? n : 0u;
        st.pages += m;
        *first += static_cast<int64_t>(m) * w.nb;
        st.next = *first;
        n -= m;
        if (n == 0) {
            return;
        }
    }
    if (first.has_value()) {
        st.next = *first + static_cast<int64_t>(n) * w.nb;
    }
    // SPLIT_RUNS = 0: a run that does not fit closes the packet
    if (st.runs == w.scatter_runs || st.pages + n > w.run_pages) {
        st.count += 1;
        st.runs = 0;
        st.pages = 0;
    }
    st.runs += 1;
    st.pages += n;
}

}  // namespace

// fabric_all_gather _schedule: slots sent toward p + 1 (fwd) and toward p - 1 (bwd), own slot first.
SliceSchedule slice_schedule(uint32_t p, uint32_t G, bool ring, bool balance) {
    SliceSchedule s;
    if (ring && balance && G % 2 == 0 && G >= 4) {
        const uint32_t h = G / 2;
        for (uint32_t i = 0; i < h; ++i) {
            s[FWD].emplace_back((p + G - i) % G, i == h - 1 ? 1u : 0u);
            s[BWD].emplace_back((p + i) % G, i == h - 1 ? 2u : 0u);
        }
        return s;
    }
    if (ring) {
        const uint32_t kf = G / 2;
        const uint32_t kb = G - 1 - kf;
        for (uint32_t i = 0; i < kf; ++i) {
            s[FWD].emplace_back((p + G - i) % G, 0u);
        }
        for (uint32_t i = 0; i < kb; ++i) {
            s[BWD].emplace_back((p + i) % G, 0u);
        }
        return s;
    }
    if (p < G - 1) {
        for (uint32_t i = 0; i <= p; ++i) {
            s[FWD].emplace_back(p - i, 0u);
        }
    }
    if (p > 0) {
        for (uint32_t i = 0; i < G - p; ++i) {
            s[BWD].emplace_back(p + i, 0u);
        }
    }
    return s;
}

uint32_t datum_bytes(DataType dtype) {
    switch (dtype) {
        case DataType::FLOAT32: return 4;
        case DataType::BFLOAT16: return 2;
        case DataType::BFLOAT8_B: return 1;
        default: TT_THROW("all_gather_rms_norm: unsupported dtype {}", static_cast<int>(dtype));
    }
}

void add_circular_buffers(
    tt::tt_metal::ProgramDescriptor::CBDescriptors& cbs,
    const ProgramPlan& plan,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    uint32_t p,
    const CoreRangeSet& full) {
    namespace aa = ::agrn_args;
    using tt::tt_metal::tile_size;
    constexpr uint32_t kBatch = BATCH_CHUNKS;
    const Tensor& input = tensors.input;
    const Geometry& geo = plan.geo;
    const uint32_t k = plan.split.k;
    const uint32_t crt_max = plan.split.rows_hi;
    const uint32_t cw_max = plan.split.cw_nom;
    const bool is_ru = plan.is_ru;
    const bool pre_combine = plan.pre_combine;
    const bool x_sharded = plan.x_sharded;
    const bool is_ln = plan.is_ln;
    const bool fp32_dest = plan.fp32_dest;
    const bool mask_tail = plan.mask_tail;
    const uint32_t nstats = plan.nstats;
    const uint32_t row_chunk = plan.row_chunk;
    const uint32_t gt_max = plan.gt_max;
    const uint32_t run_pages = plan.run_pages;
    const DataType x_dtype = input.dtype();
    const DataType out_dtype = output.dtype();
    const DataType acc_dtype = fp32_dest ? DataType::FLOAT32 : DataType::BFLOAT16;
    const uint32_t T_acc = tile_size(acc_dtype);
    const uint32_t T_in = tile_size(x_dtype);
    const uint32_t T32 = tile_size(DataType::FLOAT32);
    const auto out_page = static_cast<uint32_t>(output.buffer()->aligned_page_size());
    const bool has_gamma = tensors.gamma.has_value();
    const bool has_beta = tensors.beta.has_value();
    const DataType g_dtype = has_gamma ? tensors.gamma->dtype() : DataType::BFLOAT16;
    const uint32_t gamma_page = 2 * tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH * datum_bytes(g_dtype);
    const bool x_is_f32 = x_dtype == DataType::FLOAT32;

    if (x_sharded) {
        cbs.push_back(ttnn::cb_descriptor_from_sharded_tensor(static_cast<uint8_t>(aa::cb::X), input, 0, 0, full));
    } else {
        cbs.push_back(agrn_cb(aa::cb::X, crt_max * cw_max, T_in, x_dtype, full));
    }
    cbs.push_back(agrn_cb(aa::cb::SCALER, 1, tile_size(DataType::BFLOAT16), DataType::BFLOAT16, full));
    cbs.push_back(agrn_cb(aa::cb::PARTIAL, row_chunk * nstats, T32, DataType::FLOAT32, full));
    cbs.push_back(agrn_cb(aa::cb::RECORD_STAGING, row_chunk * nstats, aa::RECORD_BYTES, DataType::FLOAT32, full));
    cbs.push_back(agrn_cb(aa::cb::GATHER_ROWS, row_chunk * nstats * gt_max, T32, DataType::FLOAT32, full));
    cbs.push_back(agrn_cb(aa::cb::GATHERED, row_chunk * nstats * gt_max, T32, DataType::FLOAT32, full));
    cbs.push_back(agrn_cb(aa::cb::INV, row_chunk, T_acc, acc_dtype, full));
    if (plan.out_in_place) {
        cbs.push_back(ttnn::cb_descriptor_from_sharded_tensor(
            static_cast<uint8_t>(aa::cb::OUT_BLOCK), output, p * geo.Wlt * out_page, geo.Wlt * out_page, full));
    } else {
        cbs.push_back(agrn_cb(aa::cb::OUT_BLOCK, crt_max * cw_max, out_page, out_dtype, full));
    }
    cbs.push_back(agrn_cb(aa::cb::PORT_CHUNKS, 2 * kBatch * run_pages, out_page, out_dtype, full));
    cbs.push_back(agrn_cb(aa::cb::PORT_DESC, 2 * kBatch, aa::PORT_DESC_BYTES, DataType::FLOAT32, full));
    if (plan.stage_max_pages > 0) {
        cbs.push_back(agrn_cb(aa::cb::STAGE, plan.stage_max_pages, out_page, out_dtype, full));
    }
    cbs.push_back(agrn_cb(
        aa::cb::STATS_TABLE, plan.table_bytes / aa::RECORD_BYTES, aa::RECORD_BYTES, DataType::FLOAT32, full));
    if (has_gamma) {
        cbs.push_back(agrn_cb(aa::cb::GAMMA, cw_max, gamma_page, g_dtype, full));
        cbs.push_back(agrn_cb(
            aa::cb::GAMMA_ROWS,
            1,
            ((has_beta ? 2 : 1) * (cw_max + 2) * aa::RECORD_BYTES) + planner::CB_ALIGN,
            DataType::FLOAT32,
            full));
    }
    if (has_beta) {
        cbs.push_back(agrn_cb(aa::cb::BETA, cw_max, gamma_page, g_dtype, full));
    }
    if (is_ln || mask_tail) {
        const DataType sq_dtype = (is_ln && x_sharded && !x_is_f32) ? DataType::BFLOAT16 : acc_dtype;
        cbs.push_back(agrn_cb(aa::cb::MASK, mask_tail ? cw_max : 1, T_acc, acc_dtype, full));
        cbs.push_back(agrn_cb(aa::cb::LN_SQ, row_chunk * cw_max, tile_size(sq_dtype), sq_dtype, full));
    }
    if (is_ln) {
        cbs.push_back(agrn_cb(aa::cb::LN_M, row_chunk, T32, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::LN_SHIFT, row_chunk, T32, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(
            aa::cb::STAT_CONSTS, pre_combine ? plan.gt_pc : plan.gather_tiles, T32, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::MEAN_COL, row_chunk, T32, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::MEAN_B, row_chunk, T32, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::RSTD_B, row_chunk, T_acc, acc_dtype, full));
        cbs.push_back(agrn_cb(aa::cb::LN_TMP, row_chunk * gt_max, T32, DataType::FLOAT32, full));
        if (pre_combine) {
            cbs.push_back(agrn_cb(aa::cb::STAT_CONSTS_X, plan.gather_tiles, T32, DataType::FLOAT32, full));
            cbs.push_back(agrn_cb(aa::cb::FINAL_MEAN, row_chunk, T32, DataType::FLOAT32, full));
        }
        if (!x_is_f32 && fp32_dest && !x_sharded) {
            cbs.push_back(agrn_cb(aa::cb::X32, crt_max * cw_max, T32, DataType::FLOAT32, full));
        }
    } else {
        cbs.push_back(agrn_cb(aa::cb::SUMSQ, row_chunk, T_acc, acc_dtype, full));
    }
    if (is_ru) {
        cbs.push_back(agrn_cb(aa::cb::ASSEMBLE, plan.src_max + 1, out_page, out_dtype, full));
    }
    if (pre_combine) {
        cbs.push_back(
            ttnn::cb_descriptor_from_sharded_tensor(static_cast<uint8_t>(aa::cb::X_STATS), input, 0, 0, full));
        cbs.push_back(agrn_cb(aa::cb::PRE_TABLE, plan.rpo * k * nstats, aa::RECORD_BYTES, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::FINAL_TABLE, geo.R * plan.nfinal, aa::RECORD_BYTES, DataType::FLOAT32, full));
        cbs.push_back(agrn_cb(aa::cb::FINAL_INV, row_chunk, T32, DataType::FLOAT32, full));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry and work split
// ---------------------------------------------------------------------------------------------------------------

Geometry derive_geometry(const ttnn::Shape& logical_shape, uint32_t G) {
    const int32_t rank = static_cast<int32_t>(logical_shape.rank());
    Geometry geo;
    geo.W_local = logical_shape[-1];
    geo.M = logical_shape[-2];
    geo.num_images = 1;
    for (int32_t i = 0; i + 2 < rank; ++i) {
        geo.num_images *= logical_shape[i];
    }
    geo.R = geo.num_images * tt::div_up(geo.M, kTileH);
    geo.Wlt = tt::div_up(geo.W_local, kTile);
    geo.G = G;
    geo.W = G * geo.W_local;
    geo.Wt = tt::div_up(geo.W, kTile);
    geo.w_valid_last = geo.W_local - (kTile * (geo.Wlt - 1));
    geo.aligned = geo.W_local % kTile == 0;
    return geo;
}

uint32_t Split::last_rows() const {
    if (last_crt != 0) {
        return last_crt;
    }
    return big == n_groups ? rows_hi : rows_hi - 1;
}

uint32_t Split::row_group(uint32_t rr) const {
    if (rr < big * rows_hi) {
        return rr / rows_hi;
    }
    return std::min(n_groups - 1, big + ((rr - (big * rows_hi)) / std::max(1u, rows_hi - 1)));
}

uint32_t Split::member_width(uint32_t m, uint32_t Wlt) const {
    const int64_t rest = static_cast<int64_t>(Wlt) - static_cast<int64_t>(m) * cw_nom;
    return static_cast<uint32_t>(std::max<int64_t>(0, std::min<int64_t>(cw_nom, rest)));
}

uint32_t stats_k_cap(uint32_t R, uint32_t G, uint32_t nstats) { return STATS_TABLE_CAP / (G * R * nstats * kRecord); }

Split select_split(uint32_t R, uint32_t Wlt, uint32_t Nw, uint32_t G, uint32_t k_cap) {
    std::optional<std::pair<uint64_t, uint32_t>> best;
    const uint32_t k_max = std::max(1u, std::min(Wlt, k_cap));
    for (uint32_t k = 1; k <= k_max; ++k) {
        const uint32_t groups = std::min(Nw / k, R);
        if (groups == 0) {
            break;
        }
        const uint64_t cost = static_cast<uint64_t>(tt::div_up(R, groups)) *
                              (tt::div_up(Wlt, k) + (COMB_TILE_COST_FUSED * tt::div_up(G * k, kTile)));
        if (!best.has_value() || cost < best->first) {
            best = std::make_pair(cost, k);
        }
    }
    TT_FATAL(best.has_value(), "all_gather_rms_norm: no worker core for the work split ({} workers)", Nw);
    Split s;
    s.k = tt::div_up(Wlt, tt::div_up(Wlt, best->second));  // no empty member
    s.n_groups = std::min(Nw / s.k, R);
    s.rows_hi = tt::div_up(R, s.n_groups);
    s.big = R - (s.n_groups * (s.rows_hi - 1));
    s.cw_nom = tt::div_up(Wlt, s.k);
    s.last_crt = 0;
    return s;
}

std::vector<CoreCoord> ordered_shard_cores(const CoreRangeSet& grid, bool row_major) {
    std::set<std::pair<uint32_t, uint32_t>> cores;
    for (const auto& r : grid.ranges()) {
        for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
            for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                cores.emplace(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
            }
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> v(cores.begin(), cores.end());
    if (row_major) {
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return std::tie(a.second, a.first) < std::tie(b.second, b.first);
        });
    }  // else: (x, y) order, the set's
    std::vector<CoreCoord> out;
    out.reserve(v.size());
    for (const auto& [x, y] : v) {
        out.emplace_back(x, y);
    }
    return out;
}

std::pair<Split, std::vector<CoreCoord>> select_sharded_split(const Geometry& geo, const Tensor& input) {
    const auto& mc = input.memory_config();
    TT_FATAL(mc.shard_spec().has_value(), "all_gather_rms_norm: a sharded input needs a shard spec");
    const auto& ss = *mc.shard_spec();
    const uint32_t sh = ss.shape[0];
    const uint32_t sw = ss.shape[1];
    TT_FATAL(
        sh % kTileH == 0 && sw % kTile == 0,
        "all_gather_rms_norm: TILE shard {}x{} is not a whole number of tiles",
        sh,
        sw);
    const uint32_t unit_h = sh / kTileH;
    const uint32_t unit_w = sw / kTile;
    auto order = ordered_shard_cores(ss.grid, ss.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
    if (mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        TT_FATAL(unit_w == geo.Wlt, "all_gather_rms_norm: HEIGHT shard width {} != the padded slice width", sw);
        const uint32_t n_h = tt::div_up(geo.R, unit_h);
        TT_FATAL(
            order.size() >= n_h, "all_gather_rms_norm: {} row shards but only {} shard-grid cores", n_h, order.size());
        Split s{.k = 1, .n_groups = n_h, .rows_hi = unit_h, .big = n_h, .cw_nom = geo.Wlt};
        s.last_crt = geo.R - ((n_h - 1) * unit_h);
        order.resize(n_h);
        return {s, order};
    }
    if (mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        TT_FATAL(
            unit_h >= geo.R, "all_gather_rms_norm: WIDTH shard height {} does not cover the {} tile-rows", sh, geo.R);
        const uint32_t k = tt::div_up(geo.Wlt, unit_w);
        TT_FATAL(order.size() >= k, "all_gather_rms_norm: {} W shards but only {} shard-grid cores", k, order.size());
        Split s{.k = k, .n_groups = 1, .rows_hi = geo.R, .big = 1, .cw_nom = unit_w};
        s.last_crt = geo.R;
        order.resize(k);
        return {s, order};
    }
    TT_THROW("all_gather_rms_norm: memory layout {} is not built", static_cast<int>(mc.memory_layout()));
}

// ---------------------------------------------------------------------------------------------------------------
// Per-mesh plan
// ---------------------------------------------------------------------------------------------------------------

std::optional<uint32_t> usable_links(MeshDevice& mesh, uint32_t cluster_axis, bool ring) {
    const std::lock_guard<std::mutex> lock(agrn_mesh_mutex());
    AgrnMeshRecord& rec = agrn_mesh_record(mesh);
    const std::pair<uint32_t, bool> key{cluster_axis, ring};
    if (auto it = rec.links.find(key); it != rec.links.end()) {
        return it->second;
    }
    std::optional<uint32_t> best;
    for (const auto& grp : agrn_build_groups(mesh, cluster_axis)) {
        const auto G = static_cast<uint32_t>(grp.size());
        std::vector<std::pair<MeshCoordinate, MeshCoordinate>> hops;
        for (uint32_t i = 0; i + 1 < G; ++i) {
            hops.emplace_back(grp[i], grp[i + 1]);
        }
        if (ring) {
            hops.emplace_back(grp[G - 1], grp[0]);
        }
        for (const auto& [a, b] : hops) {
            for (const auto& [x, y] : {std::pair{a, b}, std::pair{b, a}}) {
                const auto n =
                    static_cast<uint32_t>(tt::tt_fabric::get_forwarding_link_indices(mesh, rec.node(x), rec.node(y)).size());
                best = best.has_value() ? std::min(*best, n) : n;
            }
        }
    }
    rec.links.emplace(key, best);
    return best;
}

const MeshPlan& mesh_plan(
    MeshDevice& mesh,
    uint32_t cluster_axis,
    tt::tt_fabric::Topology topology,
    uint32_t num_links,
    const std::vector<CoreCoord>& excluded) {
    std::set<std::pair<uint32_t, uint32_t>> excl;
    for (const auto& c : excluded) {
        excl.emplace(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y));
    }
    const std::lock_guard<std::mutex> lock(agrn_mesh_mutex());
    AgrnMeshRecord& rec = agrn_mesh_record(mesh);
    // agrn_build_groups' group size, without building the groups
    const auto G = static_cast<uint32_t>(cluster_axis == 0 ? mesh.shape()[0] : mesh.shape()[1]);
    const bool ring = topology == tt::tt_fabric::Topology::Ring && G > 2;  // a 2-chip ring is the line
    AgrnPlanKey key{cluster_axis, ring, num_links, std::move(excl)};
    if (auto it = rec.plans.find(key); it != rec.plans.end()) {
        return it->second;
    }
    const std::set<std::pair<uint32_t, uint32_t>>& excl_cores = std::get<3>(key);
    const auto groups = agrn_build_groups(mesh, cluster_axis);

    MeshPlan plan;
    plan.G = G;
    plan.ring = ring;
    plan.num_links = num_links;
    plan.grid = mesh.compute_with_storage_grid_size();
    std::vector<CoreCoord> allowed;  // (x, y) order
    for (uint32_t x = 0; x < plan.grid.x; ++x) {
        for (uint32_t y = 0; y < plan.grid.y; ++y) {
            if (!excl_cores.contains({x, y})) {
                allowed.emplace_back(x, y);
            }
        }
    }
    TT_FATAL(
        allowed.size() >= 2 * num_links,
        "all_gather_rms_norm: {} cores outside the input shard grid, {} port cores needed",
        allowed.size(),
        2 * num_links);
    for (const auto& grp : groups) {
        for (uint32_t p = 0; p < G; ++p) {
            ChipPlan ch;
            ch.p = p;
            if (ring || p < G - 1) {
                ch.next = grp[(p + 1) % G];
            }
            if (ring || p > 0) {
                ch.prev = grp[(p + G - 1) % G];
            }
            plan.chips.emplace(grp[p], ch);
        }
    }
    for (auto& [coord, ch] : plan.chips) {
        for (uint32_t d = 0; d < 2; ++d) {
            const auto& peer = d == FWD ? ch.next : ch.prev;
            if (!peer.has_value()) {
                continue;
            }
            auto links = tt::tt_fabric::get_forwarding_link_indices(mesh, rec.node(coord), rec.node(*peer));
            if (links.size() < num_links) {
                throw std::invalid_argument(fmt::format(
                    "all_gather_rms_norm: ({}, {}) -> ({}, {}) has {} usable link(s), {} requested",
                    coord[0],
                    coord[1],
                    (*peer)[0],
                    (*peer)[1],
                    links.size(),
                    num_links));
            }
            links.resize(num_links);
            ch.links[d] = std::move(links);
        }
    }
    // Port placement: the free core with the fewest NoC1 hops to the link's Ethernet core (ties: logical row, then
    // column); a port without a peer takes the first free core in (x, y) order.
    for (auto& [coord, ch] : plan.chips) {
        tt::tt_metal::IDevice* device = tt::tt_metal::internal::get_device(mesh, coord);
        const auto& src = rec.node(coord);
        std::set<std::pair<uint32_t, uint32_t>> taken;
        std::array<std::vector<std::optional<CoreCoord>>, 2> ports;
        for (uint32_t d = 0; d < 2; ++d) {
            const auto& peer = d == FWD ? ch.next : ch.prev;
            ports[d].assign(num_links, std::nullopt);
            for (uint32_t l = 0; l < num_links; ++l) {
                if (!peer.has_value()) {
                    continue;
                }
                const auto eth = tt::tt_fabric::get_forwarding_eth_core(mesh, src, rec.node(*peer), ch.links[d][l]);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *device, eth, tt::tt_metal::NOC::NOC_1);
                std::optional<std::tuple<uint32_t, uint32_t, uint32_t>> best_score;
                std::optional<CoreCoord> best;
                for (const auto& c : allowed) {
                    if (taken.contains({static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)})) {
                        continue;
                    }
                    const uint32_t hops =
                        closest.distance_in_noc_hops + tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                           device, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1);
                    const std::tuple<uint32_t, uint32_t, uint32_t> score{
                        hops, static_cast<uint32_t>(c.y), static_cast<uint32_t>(c.x)};
                    if (!best_score.has_value() || score < *best_score) {
                        best_score = score;
                        best = c;
                    }
                }
                ports[d][l] = best;
                if (best.has_value()) {
                    taken.emplace(static_cast<uint32_t>(best->x), static_cast<uint32_t>(best->y));
                }
            }
        }
        for (uint32_t d = 0; d < 2; ++d) {
            ch.ports[d].clear();
            for (uint32_t l = 0; l < num_links; ++l) {
                if (!ports[d][l].has_value()) {
                    for (const auto& c : allowed) {
                        if (!taken.contains({static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)})) {
                            ports[d][l] = c;
                            break;
                        }
                    }
                    TT_FATAL(ports[d][l].has_value(), "all_gather_rms_norm: no free core for a port");
                    taken.emplace(static_cast<uint32_t>(ports[d][l]->x), static_cast<uint32_t>(ports[d][l]->y));
                }
                ch.ports[d].push_back(*ports[d][l]);
            }
        }
    }
    return rec.plans.emplace(std::move(key), std::move(plan)).first->second;
}

namespace {

// Persistent per-mesh resources (global semaphores on the port cores), one set per (mesh id, shape, port cores), plus
// an index by plan address so a call finds its set without rebuilding the key.
using ResourceKey = std::tuple<int64_t, std::vector<uint32_t>, std::set<std::pair<uint32_t, uint32_t>>>;
struct ResourceCache {
    std::mutex mu;
    std::map<ResourceKey, MeshResources> memo;
    std::map<const MeshPlan*, const MeshResources*> by_plan;
};
ResourceCache& resource_cache() {
    static ttsl::Indestructible<ResourceCache> cache;
    return cache.get();
}

ResourceKey resource_key(MeshDevice& mesh, const MeshPlan& plan) {
    std::set<std::pair<uint32_t, uint32_t>> port_cores;
    for (const auto& [coord, ch] : plan.chips) {
        for (const auto& dir : ch.ports) {
            for (const auto& c : dir) {
                port_cores.emplace(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y));
            }
        }
    }
    return ResourceKey{static_cast<int64_t>(mesh.id()), {mesh.shape()[0], mesh.shape()[1]}, std::move(port_cores)};
}

}  // namespace

const MeshResources& mesh_resources(MeshDevice& mesh, const MeshPlan& plan) {
    // A mesh plan lives as long as its mesh record and fixes the mesh (id, shape) and the port cores: once its
    // resources exist, a call finds them by the plan's address alone.
    auto& rc = resource_cache();
    const std::lock_guard<std::mutex> lock(rc.mu);
    if (auto it = rc.by_plan.find(&plan); it != rc.by_plan.end()) {
        return *it->second;
    }
    ResourceKey key = resource_key(mesh, plan);
    if (auto it = rc.memo.find(key); it != rc.memo.end()) {
        rc.by_plan.emplace(&plan, &it->second);
        return it->second;
    }
    std::vector<CoreRange> ranges;
    ranges.reserve(std::get<2>(key).size());
    for (const auto& [x, y] : std::get<2>(key)) {
        ranges.emplace_back(CoreCoord(x, y), CoreCoord(x, y));
    }
    const CoreRangeSet cores = CoreRangeSet(ranges).merge_ranges();
    MeshResources res;
    res.semaphores.reserve(agrn_args::gsem::COUNT);
    for (uint32_t i = 0; i < agrn_args::gsem::COUNT; ++i) {
        res.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(&mesh, cores, 0));
        res.addresses[i] =
            static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.semaphores.back()));
    }
    // every chip's counters are 0 before any chip's first call
    tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
    const MeshResources& created = rc.memo.emplace(std::move(key), std::move(res)).first->second;
    rc.by_plan.emplace(&plan, &created);
    return created;
}

bool has_mesh_resources(MeshDevice& mesh, const MeshPlan& plan) {
    auto& rc = resource_cache();
    const std::lock_guard<std::mutex> lock(rc.mu);
    return rc.by_plan.contains(&plan) || rc.memo.contains(resource_key(mesh, plan));
}

void release_mesh_resources(MeshDevice& mesh, const MeshPlan& plan) {
    auto& rc = resource_cache();
    const std::lock_guard<std::mutex> lock(rc.mu);
    auto it = rc.memo.find(resource_key(mesh, plan));
    if (it == rc.memo.end()) {
        return;
    }
    std::erase_if(rc.by_plan, [&](const auto& entry) { return entry.second == &it->second; });
    rc.memo.erase(it);  // the GlobalSemaphores free their L1 buffers
}

std::optional<std::map<MeshCoordinate, FarRoute>> stats_direct_far_plan(MeshDevice& mesh, const MeshPlan& plan) {
    if (!(plan.ring && plan.G == 4)) {
        return std::nullopt;
    }
    const auto cfg = tt::tt_fabric::GetFabricConfig();
    using tt::tt_fabric::FabricConfig;
    if (cfg != FabricConfig::FABRIC_2D && cfg != FabricConfig::FABRIC_2D_TORUS_X &&
        cfg != FabricConfig::FABRIC_2D_TORUS_Y && cfg != FabricConfig::FABRIC_2D_TORUS_XY) {
        return std::nullopt;
    }
    // ring direction of chip a whose link is the fabric table's first hop a -> b
    auto first_hop_dir = [&](const MeshCoordinate& a, const MeshCoordinate& b) -> std::optional<Direction> {
        try {
            const auto& ch = plan.chips.at(a);
            const auto na = mesh.get_fabric_node_id(a);
            const auto hop = tt::tt_fabric::get_eth_forwarding_direction(mesh, na, mesh.get_fabric_node_id(b));
            const auto dir_fwd =
                tt::tt_fabric::get_eth_forwarding_direction(mesh, na, mesh.get_fabric_node_id(ch.next.value()));
            const auto dir_bwd =
                tt::tt_fabric::get_eth_forwarding_direction(mesh, na, mesh.get_fabric_node_id(ch.prev.value()));
            if (!hop.has_value()) {
                return std::nullopt;
            }
            if (dir_fwd == hop) {
                return FWD;
            }
            if (dir_bwd == hop) {
                return BWD;
            }
            return std::nullopt;
        } catch (const std::exception&) {
            return std::nullopt;
        }
    };
    std::map<MeshCoordinate, FarRoute> out;
    for (const auto& [X, ch] : plan.chips) {
        const MeshCoordinate F = plan.chips.at(ch.next.value()).next.value();
        const auto d_send = first_hop_dir(X, F);
        const auto d_ready = first_hop_dir(F, X);
        if (F == X || !d_send.has_value() || !d_ready.has_value()) {
            return std::nullopt;
        }
        out.emplace(X, FarRoute{F, *d_send, *d_ready});
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Chunk walk
// ---------------------------------------------------------------------------------------------------------------

uint32_t Walk::chunks(uint32_t q, uint32_t part, uint32_t first_bank, uint32_t stride) const {
    AgrnWalkCounter st;
    const uint32_t base = q * slot_stride;
    if (shard_w != 0) {
        if (first_bank >= rows_eff) {
            return 0;
        }
        const uint32_t nl = (rows_eff - first_bank + stride - 1) / stride;
        const uint32_t lo = part == 2 ? nl / 2 : 0;
        const uint32_t hi = part == 1 ? nl / 2 : nl;
        for (uint32_t i = lo; i < hi; ++i) {
            if (i == nl / 2 && st.runs > 0) {
                st = AgrnWalkCounter{.count = st.count + 1};
            }
            uint32_t jj = 0;
            while (jj < cols_eff) {
                const uint32_t gc = base + jj;
                const uint32_t seg_end = std::min(cols_eff, (((gc / shard_w) + 1) * shard_w) - base);
                const uint32_t n = std::min(seg_end - jj, run_pages);
                agrn_walk_add(*this, st, n, std::nullopt);
                jj += n;
            }
        }
        return st.count + (st.runs > 0 ? 1u : 0u);
    }
    if (first_bank >= nb) {
        return 0;
    }
    const uint32_t nl_fix = stride >> 16;
    const uint32_t bs = stride & 0xFFFF;
    const uint32_t nl = nl_fix != 0 ? nl_fix : (nb - first_bank + bs - 1) / bs;
    const uint32_t lo = part == 2 ? nl / 2 : 0;
    const uint32_t hi = part == 1 ? nl / 2 : nl;
    for (uint32_t i = lo; i < hi; ++i) {
        if (i == nl / 2 && st.runs > 0) {
            st = AgrnWalkCounter{.count = st.count + 1};
        }
        const uint32_t b = first_bank + (i * bs);
        for (uint32_t rr = 0; rr < rows_eff; ++rr) {
            const uint32_t rb = base + (rr * row_stride);
            uint32_t jj = (b + nb - (rb % nb)) % nb;
            while (jj < cols_eff) {
                const uint32_t n = std::min(((cols_eff - 1 - jj) / nb) + 1, run_pages);
                agrn_walk_add(*this, st, n, static_cast<int64_t>(rb) + jj);
                jj += n * nb;
            }
        }
    }
    return st.count + (st.runs > 0 ? 1u : 0u);
}

std::vector<std::vector<std::pair<uint32_t, uint32_t>>> Walk::packet_pages(
    uint32_t q, uint32_t part, uint32_t first_bank, uint32_t stride) const {
    using Pages = std::vector<std::pair<uint32_t, uint32_t>>;
    std::vector<Pages> pkts;
    const uint32_t step = shard_w != 0 ? 1u : nb;
    const uint32_t n_lanes = shard_w != 0 ? rows_eff : nb;
    if (first_bank >= n_lanes) {
        return pkts;
    }
    const uint32_t nl_fix = stride >> 16;
    const uint32_t bs = stride & 0xFFFF;
    const uint32_t nl = nl_fix != 0 ? nl_fix : (n_lanes - first_bank + bs - 1) / bs;
    const uint32_t lo = part == 2 ? nl / 2 : 0;
    const uint32_t hi = part == 1 ? nl / 2 : nl;
    const uint32_t base = q * slot_stride;
    Pages cur;
    uint32_t nr = 0;
    int64_t next = -1;
    auto flush = [&]() {
        if (nr > 0) {
            pkts.push_back(std::move(cur));
            cur.clear();
            nr = 0;
        }
    };
    auto add_run = [&](uint32_t rr, uint32_t jj, uint32_t n) {
        int64_t first = static_cast<int64_t>(base) + (static_cast<int64_t>(rr) * row_stride) + jj;
        if (merge != 0 && shard_w == 0 && nr > 0 && first == next) {
            const auto room = static_cast<uint32_t>(run_pages - cur.size());
            const uint32_t m = n <= room ? n : 0u;
            for (uint32_t t = 0; t < m; ++t) {
                cur.emplace_back(rr, jj + (t * step));
            }
            jj += m * step;
            next = first + (static_cast<int64_t>(m) * nb);
            n -= m;
            if (n == 0) {
                return;
            }
            first += static_cast<int64_t>(m) * nb;
        }
        if (shard_w == 0) {
            next = first + (static_cast<int64_t>(n) * nb);
        }
        if (nr == scatter_runs || cur.size() + n > run_pages) {
            flush();
        }
        nr += 1;
        for (uint32_t t = 0; t < n; ++t) {
            cur.emplace_back(rr, jj + (t * step));
        }
    };
    for (uint32_t i = lo; i < hi; ++i) {
        if (i == nl / 2) {
            flush();
        }
        if (shard_w != 0) {
            const uint32_t rr = first_bank + (i * bs);
            uint32_t jj = 0;
            while (jj < cols_eff) {
                const uint32_t gc = base + jj;
                const uint32_t seg_end = std::min(cols_eff, (((gc / shard_w) + 1) * shard_w) - base);
                const uint32_t n = std::min(seg_end - jj, run_pages);
                add_run(rr, jj, n);
                jj += n;
            }
            continue;
        }
        const uint32_t b = first_bank + (i * bs);
        for (uint32_t rr = 0; rr < rows_eff; ++rr) {
            const uint32_t rb = base + (rr * row_stride);
            uint32_t jj = (b + nb - (rb % nb)) % nb;
            while (jj < cols_eff) {
                const uint32_t n = std::min(((cols_eff - 1 - jj) / nb) + 1, run_pages);
                add_run(rr, jj, n);
                jj += n * nb;
            }
        }
    }
    flush();
    return pkts;
}

std::pair<uint32_t, uint32_t> ProgramPlan::lane(uint32_t l) const {
    if (lane_block) {
        const uint32_t blk = tt::div_up(nb, num_links);
        const int64_t left = static_cast<int64_t>(nb) - (static_cast<int64_t>(l) * blk);
        const auto n_banks = static_cast<uint32_t>(std::max<int64_t>(0, std::min<int64_t>(blk, left)));
        return {l * blk, 1u | (n_banks << 16)};
    }
    return {l, num_links};
}

// ---------------------------------------------------------------------------------------------------------------
// The per-call plan
// ---------------------------------------------------------------------------------------------------------------

uint32_t f32_bits(double value) { return std::bit_cast<uint32_t>(static_cast<float>(value)); }

PlanInputs read_plan_inputs(MeshDevice& mesh) {
    PlanInputs in;
    in.l1_base = mesh.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const auto lowest = mesh.lowest_occupied_compute_l1_address();
    in.l1_lowest = lowest.has_value() ? static_cast<uint64_t>(*lowest) : static_cast<uint64_t>(mesh.l1_size_per_core());
    return in;
}

namespace {

StaticPlan agrn_static_plan(
    const AllGatherRmsNormParams& attrs,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    const MeshPlan& mp) {
    const Tensor& input = tensors.input;
    MeshDevice* mesh = input.device();
    StaticPlan static_out;
    ProgramPlan& pl = static_out.base;
    const uint32_t G = mp.G;
    const uint32_t L = mp.num_links;
    const bool ring = mp.ring;
    const auto gx = static_cast<uint32_t>(mp.grid.x);
    const auto gy = static_cast<uint32_t>(mp.grid.y);
    const uint32_t n_ports = 2 * L;
    const uint32_t Nw = (gx * gy) - n_ports;
    pl.num_links = L;
    pl.geo = derive_geometry(input.logical_shape(), G);
    const Geometry& geo = pl.geo;

    pl.is_ln = attrs.norm_type == NormType::LayerNorm;
    pl.nstats = pl.is_ln ? 3 : 1;
    uint32_t k_cap = P_CAP / G;
    if (pl.is_ln) {
        k_cap = std::min(k_cap, kTile / G);  // LN combine: one gather tile per stat (P <= 32)
    }
    k_cap = std::max(1u, std::min(k_cap, stats_k_cap(geo.R, G, pl.nstats)));
    pl.x_sharded = input.memory_config().is_sharded();
    if (pl.x_sharded) {
        auto [split, order] = select_sharded_split(geo, input);
        pl.split = split;
        pl.shard_order = std::move(order);
    } else {
        pl.split = select_split(geo.R, geo.Wlt, Nw, G, k_cap);
    }
    const Split& split = pl.split;
    const uint32_t k = split.k;
    pl.pre_combine = pl.x_sharded && input.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
    pl.kt = pl.pre_combine ? 1 : k;
    const uint32_t P = G * pl.kt;
    pl.gather_tiles = tt::div_up(P, kTile);
    pl.gt_pc = pl.pre_combine ? tt::div_up(k, kTile) : 0;
    pl.gt_max = std::max(pl.gather_tiles, pl.gt_pc);
    pl.rpo = pl.pre_combine ? tt::div_up(geo.R, k) : 0;
    pl.n_owners = pl.pre_combine ? tt::div_up(geo.R, pl.rpo) : 0;
    pl.nfinal = pl.is_ln ? 2 : 1;
    const uint32_t crt_max = split.rows_hi;
    const uint32_t cw_max = split.cw_nom;

    pl.fp32_dest = std::get<2>(get_compute_kernel_config_args(mesh->arch(), attrs.compute_kernel_config));
    pl.drop_k = pl.is_ln && !pl.fp32_dest && !pl.pre_combine;
    pl.nstats_t = pl.drop_k ? pl.nstats - 1 : pl.nstats;
    pl.slot_bytes = geo.R * pl.kt * pl.nstats_t * kRecord;
    pl.table_bytes = G * pl.slot_bytes;
    TT_FATAL(
        pl.table_bytes <= STATS_TABLE_CAP,
        "all_gather_rms_norm: stats table {} B exceeds STATS_TABLE_CAP {} B (R={}, k={}, nstats={}); a row-windowed "
        "stats round (R_WIN) is deferred",
        pl.table_bytes,
        STATS_TABLE_CAP,
        geo.R,
        k,
        pl.nstats);

    const DataType x_dtype = input.dtype();
    pl.is_ru = !geo.aligned;
    const DataType acc_dtype = pl.fp32_dest ? DataType::FLOAT32 : DataType::BFLOAT16;
    const uint32_t T_acc = tt::tt_metal::tile_size(acc_dtype);
    const uint32_t T_in = tt::tt_metal::tile_size(x_dtype);
    const auto out_page = static_cast<uint32_t>(output.buffer()->aligned_page_size());
    const uint32_t T32 = tt::tt_metal::tile_size(DataType::FLOAT32);
    pl.mask_tail = pl.x_sharded && !geo.aligned;
    if (pl.pre_combine) {
        uint32_t per_row = 0;
        if (pl.is_ln) {
            per_row = ((pl.nstats * (1 + 2 * pl.gt_max) + 6 + pl.gt_max + 2) * T32) + (cw_max * T_acc);
        } else {
            per_row = ((1 + 2 * pl.gt_max + 2) * T32) + (pl.mask_tail ? cw_max * T_acc : 0);
        }
        const uint32_t cap = std::max(1u, std::min(geo.R, ROW_CHUNK_L1_BUDGET / per_row));
        pl.row_chunk = 1;
        for (uint32_t d = 1; d <= cap; ++d) {
            if (geo.R % d == 0) {
                pl.row_chunk = d;
            }
        }
        pl.rpo = tt::div_up(pl.rpo, pl.row_chunk) * pl.row_chunk;
        pl.n_owners = tt::div_up(geo.R, pl.rpo);
    } else {
        pl.row_chunk = crt_max;
    }

    // destination banks: the DRAM banks (DRAM / sharded output, R_U DRAM staging) or the L1 banks (L1 interleaved)
    const auto& out_mc = output.memory_config();
    const bool out_sharded = out_mc.is_sharded();
    const auto dram = mesh->dram_grid_size();
    if (pl.is_ru || out_sharded || out_mc.buffer_type() == tt::tt_metal::BufferType::DRAM) {
        pl.nb = static_cast<uint32_t>(dram.x * dram.y);
    } else {
        pl.nb = mesh->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
    }
    const uint32_t nb = pl.nb;
    const auto payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    pl.run_pages = std::max(1u, payload / out_page);
    const uint32_t run_pages = pl.run_pages;
    pl.read_depth = std::min({READ_DEPTH, BATCH_CHUNKS, 15u});
    pl.stats_payload = payload;
    pl.stats_pkt = (payload / 16) * 16;

    pl.out_in_place = false;
    if (pl.x_sharded && out_sharded && !pl.is_ru &&
        input.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
        out_mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && split.rows_hi == 1) {
        const auto& o_ss = *out_mc.shard_spec();
        const auto o_order =
            ordered_shard_cores(o_ss.grid, o_ss.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        pl.out_in_place = o_ss.shape[0] == kTileH && o_order.size() >= pl.shard_order.size() &&
                          std::equal(pl.shard_order.begin(), pl.shard_order.end(), o_order.begin());
    }

    Walk walk{.nb = nb, .run_pages = run_pages, .scatter_runs = SCATTER_RUNS};
    if (pl.is_ru) {
        walk.rows_eff = 1;
        walk.cols_eff = walk.row_stride = walk.slot_stride = geo.R * geo.Wlt;
    } else {
        walk.rows_eff = geo.R;
        walk.cols_eff = geo.Wlt;
        walk.row_stride = geo.Wt;
        walk.slot_stride = geo.Wlt;
        if (out_sharded) {
            walk.shard_w = out_mc.shard_spec()->shape[1] / kTile;
        } else if (nb > L1I_BANK_WALK_MAX_NB) {
            walk.shard_w = 1;  // L1 interleaved: row-major walk, one page per run
        }
    }
    pl.balance = ring && G % 2 == 0 && G >= 4 && geo.R * geo.Wlt >= BALANCE_MIN_TILES;

    pl.src_max = 1;
    if (pl.is_ru) {
        for (uint32_t oc = 0; oc < geo.Wt; ++oc) {
            std::set<std::pair<uint32_t, uint32_t>> pages;
            for (uint32_t c = 0; c < kTile; ++c) {
                const uint32_t g = (oc * kTile) + c;
                if (g >= geo.W) {
                    break;
                }
                const uint32_t q = g / geo.W_local;
                pages.emplace(q, (g - (q * geo.W_local)) / kTile);
            }
            pl.src_max = std::max(pl.src_max, static_cast<uint32_t>(pages.size()));
        }
    }

    pl.stats_far = stats_direct_far_plan(*mesh, mp);
    pl.gf = pl.is_ln && pl.drop_k && k == 1 && pl.gather_tiles == 1 && !pl.x_sharded && !out_sharded && !pl.is_ru &&
            pl.stats_far.has_value() && !pl.balance && G * split.n_active() <= Nw && G <= 4 && L >= 2 && geo.R >= L &&
            T_in == out_page && tt::div_up(geo.R, L) * geo.Wlt <= 2 * BATCH_CHUNKS * run_pages;
    pl.stage_on = !pl.gf && L <= agrn_args::STAGE_MAX_LANES && (walk.shard_w > 0 || nb <= agrn_args::STAGE_MAX_NB);

    // MERGE_RUNS: compiled in only where it changes a packet (own_bands = 1, own entry read from the destination)
    walk.merge = 0;
    if (walk.shard_w == 0) {
        Walk mw = walk;
        mw.merge = 1;
        const uint32_t blk = tt::div_up(nb, L);
        std::vector<std::pair<uint32_t, uint32_t>> lanes;
        lanes.reserve(2 * static_cast<size_t>(L));
        for (uint32_t l = 0; l < L; ++l) {
            lanes.emplace_back(l, L);
        }
        for (uint32_t l = 0; l < L; ++l) {
            const int64_t left = static_cast<int64_t>(nb) - (static_cast<int64_t>(l) * blk);
            const auto nbk = static_cast<uint32_t>(std::max<int64_t>(0, std::min<int64_t>(blk, left)));
            lanes.emplace_back(l * blk, 1u | (nbk << 16));
        }
        bool differs = false;
        for (uint32_t q = 0; q < G && !differs; ++q) {
            for (uint32_t part = 0; part < 3 && !differs; ++part) {
                for (const auto& [fb, st] : lanes) {
                    if (mw.packet_pages(q, part, fb, st) != walk.packet_pages(q, part, fb, st)) {
                        differs = true;
                        break;
                    }
                }
            }
        }
        walk.merge = differs ? 1 : 0;
    }
    pl.walk = walk;
    // own_bands = 1: one band of every row-group
    pl.band_need = {k * split.n_groups};
    pl.band_row_end = {geo.R};

    // ---- static CB bytes without cb_stage (_static_cb_bytes(make_cbs(0, 0)) of the source): the program's own CB
    // list, shard-backed CBs excluded (they live in their tensor's buffer) ----
    {
        tt::tt_metal::ProgramDescriptor::CBDescriptors cbs;
        add_circular_buffers(cbs, pl, tensors, output, 0, CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0))));
        uint64_t fixed = 0;
        for (const auto& c : cbs) {
            if (c.buffer == nullptr) {
                fixed += tt::round_up(static_cast<uint64_t>(c.total_size), static_cast<uint64_t>(CB_ALIGN));
            }
        }
        pl.fixed_cb_bytes = static_cast<uint32_t>(fixed);
    }
    static_out.out_page = out_page;

    // ---- own-entry staging units per chip (the own slot's walk depends on p); solve_fit stages them by free L1 ----
    for (const auto& [coord, ch] : mp.chips) {
        ChipLanes cl{.coord = coord};
        if (pl.stage_on) {
            const uint32_t base = ch.p * walk.slot_stride;
            for (uint32_t l = 0; l < L; ++l) {
                std::vector<uint32_t> pages;
                if (walk.shard_w != 0) {
                    for (uint32_t u = l; u < walk.rows_eff; u += L) {
                        pages.push_back(walk.cols_eff);
                    }
                } else {
                    uint32_t off = 0;
                    for (uint32_t b = l; b < nb; b += L) {
                        uint32_t c = 0;
                        for (uint32_t rr = 0; rr < walk.rows_eff; ++rr) {
                            const uint32_t rb = base + (rr * walk.row_stride);
                            const uint32_t j0 = (b + nb - (rb % nb)) % nb;
                            c += j0 < walk.cols_eff ? ((walk.cols_eff - 1 - j0) / nb) + 1 : 0;
                        }
                        pages.push_back(c);
                        cl.unit_off[b] = off;
                        off += c;
                    }
                }
                cl.pages.push_back(std::move(pages));
            }
        }
        static_out.chip_lanes.push_back(std::move(cl));
    }

    // ---- direct own-entry staging ----
    pl.n_direct = 2 * BATCH_CHUNKS;  // STAGE_DIRECT_PACKETS = 0: all or nothing
    auto direct_table = [&](const MeshCoordinate& coord) -> std::optional<DirectPlan> {
        const ChipPlan& ch = mp.chips.at(coord);
        const uint32_t p = ch.p;
        // as if the chip stages its own entry: solve_fit drops the tables when one does not
        if (pl.is_ru || geo.R * geo.Wlt > STAGE_DIRECT_MAX_PAGES) {
            return std::nullopt;
        }
        const SliceSchedule sched = slice_schedule(p, G, ring, pl.balance);
        for (uint32_t d = 0; d < 2; ++d) {
            const auto& peer = d == FWD ? ch.next : ch.prev;
            const auto& sends = sched[d];
            if (peer.has_value() && !sends.empty() && sends[0] != std::pair<uint32_t, uint32_t>{p, 0u}) {
                return std::nullopt;  // the own entry must be the first, whole-slot entry of every sending port
            }
        }
        std::vector<std::optional<uint32_t>> table(static_cast<size_t>(geo.R) * geo.Wlt);
        DirectPlan dp;
        bool all_direct = true;
        for (uint32_t l = 0; l < L; ++l) {
            const auto [fb, st] = pl.lane(l);
            const auto pkts = walk.packet_pages(p, 0, fb, st);
            all_direct = all_direct && pkts.size() <= pl.n_direct;
            std::set<std::pair<uint32_t, uint32_t>> wl;
            for (uint32_t i = 0; i < pkts.size(); ++i) {
                for (uint32_t o = 0; o < pkts[i].size(); ++o) {
                    const auto [rr, jj] = pkts[i][o];
                    table[(static_cast<size_t>(rr) * geo.Wlt) + jj] = (l << 16) | ((i * run_pages) + o);
                    if (i < pl.n_direct) {
                        wl.emplace(split.row_group(rr), jj / split.cw_nom);
                    }
                }
            }
            dp.writers.push_back(static_cast<uint32_t>(wl.size()));
        }
        if (!all_direct) {
            return std::nullopt;
        }
        dp.table.reserve(table.size());
        for (const auto& t : table) {
            if (!t.has_value()) {
                return std::nullopt;
            }
            dp.table.push_back(*t);
        }
        dp.all_direct = all_direct;
        return dp;
    };
    auto make_direct = [&]() {
        StagedDirect out;
        out.st_direct = !mp.chips.empty();
        for (const auto& [coord, ch] : mp.chips) {
            auto dp = direct_table(coord);
            if (!dp.has_value()) {
                out.st_direct = false;
                break;
            }
            out.plans.emplace(coord, std::move(*dp));
        }
        out.all_direct = out.st_direct;
        for (const auto& [coord, dp] : out.plans) {
            out.all_direct = out.all_direct && dp.all_direct;
        }
        if (!out.st_direct) {
            out.plans.clear();
        }
        return out;
    };
    auto max_lane_pages = [&]() {
        size_t best = 0;
        for (uint32_t q = 0; q < G; ++q) {
            for (uint32_t l = 0; l < L; ++l) {
                const auto [fb, st] = pl.lane(l);
                size_t n = 0;
                for (const auto& pk : walk.packet_pages(q, 0, fb, st)) {
                    n += pk.size();
                }
                best = std::max(best, n);
            }
        }
        return best;
    };
    // Without staging no chip has a direct table. The lane-block walk is taken only where it is shorter than the
    // stride walk and every chip is direct with it; solve_fit makes that choice once it knows which chips stage.
    pl.lane_block = false;
    if (pl.stage_on) {
        static_out.staged_direct[0] = make_direct();
    }
    if (walk.shard_w == 0 && L > 1 && nb % L == 0) {
        const size_t m_stride = max_lane_pages();
        pl.lane_block = true;
        if (max_lane_pages() < m_stride) {
            static_out.lane_block_candidate = true;
            if (pl.stage_on) {
                static_out.staged_direct[1] = make_direct();
            }
        }
        pl.lane_block = false;
    }
    pl.bulk_far = pl.stats_far.has_value() && !pl.balance;
    return static_out;
}

}  // namespace

const StaticPlan& static_plan(
    const AllGatherRmsNormParams& attrs,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    const MeshPlan& mesh_plan) {
    auto key = ttsl::hash::hash_objects(
        0,
        reinterpret_cast<uintptr_t>(&mesh_plan),
        attrs.cluster_axis,
        static_cast<uint32_t>(attrs.norm_type),
        static_cast<uint32_t>(attrs.topology),
        attrs.num_links,
        attrs.compute_kernel_config,
        tensors.input.tensor_spec(),
        output.tensor_spec(),
        tensors.gamma.has_value(),
        tensors.beta.has_value());
    if (tensors.gamma.has_value()) {
        key = ttsl::hash::hash_objects(key, tensors.gamma->tensor_spec());
    }
    if (tensors.beta.has_value()) {
        key = ttsl::hash::hash_objects(key, tensors.beta->tensor_spec());
    }
    // keyed only by specs and attributes: one entry per program key, like the program cache
    static ttsl::Indestructible<std::unordered_map<ttsl::hash::hash_t, std::unique_ptr<StaticPlan>>> memo;
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    auto& cache = memo.get();
    if (auto it = cache.find(key); it != cache.end()) {
        return *it->second;
    }
    auto plan = std::make_unique<StaticPlan>(agrn_static_plan(attrs, tensors, output, mesh_plan));
    return *cache.emplace(key, std::move(plan)).first->second;
}

FitPlan solve_fit(const StaticPlan& plan, const PlanInputs& inputs, const Tensor& output) {
    const ProgramPlan& pl = plan.base;
    if (inputs.l1_base + pl.fixed_cb_bytes > inputs.l1_lowest) {
        std::string out_shape;
        for (size_t i = 0; i < output.logical_shape().rank(); ++i) {
            out_shape += (i == 0 ? "[" : ", ") + std::to_string(output.logical_shape()[static_cast<int32_t>(i)]);
        }
        out_shape += "]";
        throw UnsupportedAxisValue(fmt::format(
            "all_gather_rms_norm: the op's circular buffers do not fit next to the L1 buffers: CB region [{}, {}) ({} "
            "B "
            "per core) reaches the lowest L1 buffer at {} (output shape {}); use a DRAM output or free L1 for this "
            "shape",
            inputs.l1_base,
            inputs.l1_base + pl.fixed_cb_bytes,
            pl.fixed_cb_bytes,
            inputs.l1_lowest,
            out_shape));
    }
    const int64_t stage_budget = std::min<int64_t>(
        STAGE_L1_BUDGET,
        static_cast<int64_t>(inputs.l1_lowest) - static_cast<int64_t>(inputs.l1_base) -
            static_cast<int64_t>(pl.fixed_cb_bytes) - static_cast<int64_t>(CB_ALIGN));
    const uint32_t L = pl.num_links;
    const uint32_t run_pages = pl.run_pages;
    const uint32_t n_active = pl.split.n_active();
    const uint64_t max_slots =
        stage_budget > 0 ? static_cast<uint64_t>(stage_budget) / (static_cast<uint64_t>(run_pages) * plan.out_page) : 0;

    FitPlan fit;
    fit.stage.reserve(plan.chip_lanes.size());
    bool all_staged = !plan.chip_lanes.empty();
    for (const ChipLanes& cl : plan.chip_lanes) {
        std::optional<StagePlan> staged;
        if (pl.stage_on && max_slots > 0) {
            StagePlan sp;
            sp.unit_off = cl.unit_off;
            const uint64_t cap = ((max_slots * n_active) / L) * run_pages;
            uint32_t max_tot = 0;
            for (uint32_t l = 0; l < L; ++l) {
                const auto& pages = cl.pages[l];
                uint32_t n_st = 0;
                uint64_t tot = 0;
                while (n_st < pages.size() && tot + pages[n_st] <= cap) {
                    tot += pages[n_st];
                    ++n_st;
                }
                sp.n_st[l] = n_st;
                sp.tot[l] = static_cast<uint32_t>(tot);
                max_tot = std::max(max_tot, sp.tot[l]);
            }
            if (max_tot > 0) {
                sp.nch_max = 0;
                for (uint32_t l = 0; l < L; ++l) {
                    sp.nch_max = std::max(sp.nch_max, tt::div_up(sp.tot[l], run_pages));
                }
                const uint32_t slots = tt::div_up(L * sp.nch_max, n_active);
                sp.max_pages = slots * run_pages;
                fit.stage_max_pages = std::max(fit.stage_max_pages, sp.max_pages);
                staged = sp;
            }
        }
        all_staged = all_staged && staged.has_value();
        fit.stage.push_back(staged);
    }
    // one decision for every chip (identical CB lists)
    fit.lane_block = plan.lane_block_candidate && all_staged && plan.staged_direct[1].all_direct;
    const StagedDirect& direct = plan.staged_direct[fit.lane_block ? 1 : 0];
    fit.st_direct = all_staged && direct.st_direct;
    fit.st_all_direct = fit.st_direct && direct.all_direct;
    if (fit.st_all_direct) {
        fit.stage_max_pages = 0;
    }
    return fit;
}

const ProgramPlan& solve_program_plan(const StaticPlan& plan, const FitPlan& fit) {
    PlanKey pk = plan_key(fit);
    using Key = std::tuple<const StaticPlan*, uint32_t, bool, bool, bool, std::vector<uint32_t>>;
    Key key{&plan, pk.stage_max_pages, pk.st_direct, pk.st_all_direct, pk.lane_block, std::move(pk.stage_signature)};
    static ttsl::Indestructible<std::map<Key, std::unique_ptr<ProgramPlan>>> memo;
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    auto& cache = memo.get();
    if (auto it = cache.find(key); it != cache.end()) {
        return *it->second;
    }
    auto pl = std::make_unique<ProgramPlan>(plan.base);
    pl->lane_block = fit.lane_block;
    pl->st_direct = fit.st_direct;
    pl->st_all_direct = fit.st_all_direct;
    pl->stage_max_pages = fit.stage_max_pages;
    for (size_t i = 0; i < plan.chip_lanes.size(); ++i) {
        pl->stage_plans.emplace(plan.chip_lanes[i].coord, fit.stage[i]);
    }
    if (fit.st_direct) {
        pl->direct_plans = plan.staged_direct[fit.lane_block ? 1 : 0].plans;
    }
    return *cache.emplace(std::move(key), std::move(pl)).first->second;
}

PlanKey plan_key(const FitPlan& fit) {
    PlanKey k;
    k.stage_max_pages = fit.stage_max_pages;
    k.st_direct = fit.st_direct;
    k.st_all_direct = fit.st_all_direct;
    k.lane_block = fit.lane_block;
    for (const auto& sp : fit.stage) {
        k.stage_signature.push_back(sp.has_value() ? 1u : 0u);
        if (!sp.has_value()) {
            continue;
        }
        k.stage_signature.insert(k.stage_signature.end(), sp->n_st.begin(), sp->n_st.end());
        k.stage_signature.insert(k.stage_signature.end(), sp->tot.begin(), sp->tot.end());
        k.stage_signature.insert(k.stage_signature.end(), sp->unit_off.begin(), sp->unit_off.end());
        k.stage_signature.push_back(sp->nch_max);
    }
    return k;
}

}  // namespace ttnn::operations::all_gather_rms_norm::planner
