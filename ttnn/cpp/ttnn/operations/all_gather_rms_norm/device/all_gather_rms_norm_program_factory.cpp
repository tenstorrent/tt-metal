// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_rms_norm_program_factory.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/circular_buffer.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "all_gather_rms_norm_planner.hpp"
#include "kernels/all_gather_rms_norm_args.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::all_gather_rms_norm {

using namespace tt::tt_metal;
namespace aa = ::agrn_args;

namespace {

constexpr const char* kAgrnKernelDir = "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/";

// Port CB batch (packets) and arrival-increment period: the planner's tunables.
constexpr uint32_t kBatch = planner::BATCH_CHUNKS;
constexpr uint32_t kIncEvery = planner::INC_EVERY;
constexpr uint32_t kFarLinkKnob = 1;  // STATS_FAR_LINK of the source (clamped to num_links - 1)

std::string agrn_kernel_path(const char* name) { return std::string(kAgrnKernelDir) + name; }

uint32_t agrn_datum_bytes(DataType dtype) {
    switch (dtype) {
        case DataType::FLOAT32: return 4;
        case DataType::BFLOAT16: return 2;
        default: return 1;  // BFLOAT8_B
    }
}

CBDescriptor agrn_cb(
    uint32_t index, uint32_t num_pages, uint32_t page_size, DataType dtype, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

uint32_t agrn_noc_word(const CoreCoord& v) {
    return (static_cast<uint32_t>(v.x) & 0xFFFFu) | (static_cast<uint32_t>(v.y) << 16);
}

using SliceEntry = std::pair<uint32_t, uint32_t>;  // (slot q, part)
using SliceSchedule = std::array<std::vector<SliceEntry>, 2>;

// fabric_all_gather _schedule: slots sent toward p+1 (fwd) and toward p-1 (bwd), own slot first.
SliceSchedule agrn_slice_schedule(uint32_t p, uint32_t G, bool ring, bool balance) {
    SliceSchedule s;
    if (ring && balance && G % 2 == 0 && G >= 4) {
        const uint32_t h = G / 2;
        for (uint32_t i = 0; i < h; ++i) {
            s[planner::FWD].emplace_back((p + G - i) % G, i == h - 1 ? 1u : 0u);
            s[planner::BWD].emplace_back((p + i) % G, i == h - 1 ? 2u : 0u);
        }
        return s;
    }
    if (ring) {
        const uint32_t kf = G / 2;
        const uint32_t kb = G - 1 - kf;
        for (uint32_t i = 0; i < kf; ++i) {
            s[planner::FWD].emplace_back((p + G - i) % G, 0u);
        }
        for (uint32_t i = 0; i < kb; ++i) {
            s[planner::BWD].emplace_back((p + i) % G, 0u);
        }
        return s;
    }
    if (p < G - 1) {
        for (uint32_t i = 0; i <= p; ++i) {
            s[planner::FWD].emplace_back(p - i, 0u);
        }
    }
    if (p > 0) {
        for (uint32_t i = 0; i < G - p; ++i) {
            s[planner::BWD].emplace_back(p + i, 0u);
        }
    }
    return s;
}

struct IncSim {
    std::vector<uint32_t> S0, I0;
    uint32_t incs = 0;
};

// _inc_sim: packets sent / increments issued before each entry, and the total increments.
IncSim agrn_inc_sim(const std::vector<uint32_t>& counts) {
    IncSim r;
    uint32_t sent = 0;
    for (const uint32_t n : counts) {
        r.S0.push_back(sent);
        r.I0.push_back(r.incs);
        for (uint32_t i = 0; i < n; ++i) {
            ++sent;
            if (sent % kIncEvery == 0 || i == n - 1) {
                ++r.incs;
            }
        }
    }
    return r;
}

std::vector<std::pair<uint32_t, uint32_t>> agrn_nonport_cores(const CoreCoord& grid, const std::set<CoreCoord>& ports) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (!ports.contains(CoreCoord(x, y))) {
                out.emplace_back(x, y);
            }
        }
    }
    return out;
}

std::set<CoreCoord> agrn_port_set(const planner::ChipPlan& ch) {
    std::set<CoreCoord> s;
    for (const auto& dir : ch.ports) {
        s.insert(dir.begin(), dir.end());
    }
    return s;
}

struct Rect {
    uint32_t x0, y0, w, h;
};

// gather_first: per remote slice s = 1..G-1 a full-width rectangle below the own workers.
std::vector<Rect> agrn_gf_rects(const planner::ChipPlan& ch, const CoreCoord& grid, uint32_t n_active, uint32_t G) {
    const auto own_all = agrn_nonport_cores(grid, agrn_port_set(ch));
    TT_FATAL(
        own_all.size() >= n_active && n_active > 0, "all_gather_rms_norm: gather_first needs {} workers", n_active);
    uint32_t ymax = 0;
    for (uint32_t i = 0; i < n_active; ++i) {
        ymax = std::max(ymax, own_all[i].second);
    }
    const uint32_t w = std::min(static_cast<uint32_t>(grid.x), n_active);
    const uint32_t h = tt::div_up(n_active, w);
    const auto ports = agrn_port_set(ch);
    std::vector<Rect> rects;
    for (uint32_t s = 1; s < G; ++s) {
        const Rect r{0, ymax + 1 + ((s - 1) * h), w, h};
        TT_FATAL(r.y0 + r.h <= grid.y, "gather_first: grid too small for the slice rectangles");
        for (const auto& c : ports) {
            TT_FATAL(
                !(c.x >= r.x0 && c.x < r.x0 + r.w && c.y >= r.y0 && c.y < r.y0 + r.h),
                "port core in a slice rectangle");
        }
        rects.push_back(r);
    }
    return rects;
}

std::vector<CoreCoord> agrn_gf_workers(
    const planner::ChipPlan& ch, const CoreCoord& grid, uint32_t n_active, uint32_t G) {
    const auto own_all = agrn_nonport_cores(grid, agrn_port_set(ch));
    std::vector<CoreCoord> out;
    out.reserve(static_cast<size_t>(n_active) * G);
    for (uint32_t i = 0; i < n_active; ++i) {
        out.emplace_back(own_all[i].first, own_all[i].second);
    }
    for (const Rect& r : agrn_gf_rects(ch, grid, n_active, G)) {
        uint32_t taken = 0;
        for (uint32_t y = r.y0; y < r.y0 + r.h && taken < n_active; ++y) {
            for (uint32_t x = r.x0; x < r.x0 + r.w && taken < n_active; ++x) {
                out.emplace_back(x, y);
                ++taken;
            }
        }
    }
    return out;
}

// The defines every kernel of the program gets.
KernelDescriptor::Defines agrn_defines(const planner::ProgramPlan& plan) {
    KernelDescriptor::Defines defines;
    if (!plan.fp32_dest) {
        defines.emplace_back("AGRN_DEST16", "1");
    }
    if (plan.bulk_far) {
        defines.emplace_back("AGRN_FAR_MODE", "1");
    }
    if (plan.gf) {
        defines.emplace_back("AGRN_GF", "1");
        defines.emplace_back("AGRN_GF_PACK", std::to_string(planner::GF_PACK));
    }
    if (plan.st_direct) {
        defines.emplace_back("AGRN_DIRECT_PREWALK", "1");
    }
    return defines;
}

// The active workers in worker-index order: the input shard cores, the gather_first rectangles, or the first
// n_active non-port cores in row-major order.
std::vector<CoreCoord> agrn_active_workers(
    const planner::ProgramPlan& plan,
    const planner::ChipPlan& ch,
    const CoreCoord& grid,
    const std::set<CoreCoord>& port_set) {
    const uint32_t n_active = plan.split.n_active();
    if (plan.x_sharded) {
        for (const auto& c : plan.shard_order) {
            TT_FATAL(!port_set.contains(c), "port cores must lie outside the input shard grid");
        }
        return plan.shard_order;
    }
    if (plan.gf) {
        return agrn_gf_workers(ch, grid, n_active, plan.geo.G);
    }
    const auto workers = agrn_nonport_cores(grid, port_set);
    TT_FATAL(workers.size() >= n_active, "all_gather_rms_norm: {} workers needed", n_active);
    std::vector<CoreCoord> active;
    active.reserve(n_active);
    for (uint32_t i = 0; i < n_active; ++i) {
        active.emplace_back(workers[i].first, workers[i].second);
    }
    return active;
}

// The CBs whose unpack goes straight to a 32-bit DEST (UnpackToDestFp32); none under 16-bit DEST.
std::vector<uint32_t> agrn_fp32_unpack_cbs(const planner::ProgramPlan& plan, bool x_is_f32) {
    std::vector<uint32_t> tagged;
    if (!plan.fp32_dest) {
        return tagged;
    }
    tagged.push_back(aa::cb::GATHER_ROWS);
    if (!plan.is_ln) {
        tagged.insert(tagged.end(), {aa::cb::SUMSQ, aa::cb::GATHERED});
        return tagged;
    }
    tagged.insert(tagged.end(), {aa::cb::GATHERED, aa::cb::STAT_CONSTS, aa::cb::LN_TMP, aa::cb::MEAN_COL});
    if (plan.pre_combine) {
        tagged.insert(tagged.end(), {aa::cb::STAT_CONSTS_X, aa::cb::FINAL_MEAN});
    }
    if (!plan.mask_tail && (x_is_f32 || !plan.x_sharded)) {
        tagged.push_back(x_is_f32 ? aa::cb::X : aa::cb::X32);
        if (plan.pre_combine && x_is_f32) {
            tagged.push_back(aa::cb::X_STATS);
        }
    }
    return tagged;
}

// The program's circular buffers, in the generic op's order, every one on the full grid.
void agrn_add_cbs(
    tt::tt_metal::ProgramDescriptor::CBDescriptors& cbs,
    const planner::ProgramPlan& plan,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    uint32_t p,
    const CoreRangeSet& full) {
    const Tensor& input = tensors.input;
    const planner::Geometry& geo = plan.geo;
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
    const uint32_t gamma_page = 2 * tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH * agrn_datum_bytes(g_dtype);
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

}  // namespace

tt::tt_metal::ProgramDescriptor AllGatherRmsNormProgramFactory::create_descriptor(
    const AllGatherRmsNormParams& attrs,
    const AllGatherRmsNormInputs& tensors,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "all_gather_rms_norm: one program per mesh coordinate");
    TT_FATAL(
        aa::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "all_gather_rms_norm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        aa::cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    const ttnn::MeshCoordinate& coord = *mesh_dispatch_coordinate;
    const Tensor& input = tensors.input;
    auto* mesh = input.device();

    std::vector<CoreCoord> excluded;
    if (input.memory_config().is_sharded()) {
        excluded = planner::ordered_shard_cores(input.memory_config().shard_spec()->grid, true);
    }
    const planner::MeshPlan& mp =
        planner::mesh_plan(*mesh, attrs.cluster_axis, attrs.topology, attrs.num_links, excluded);
    const planner::MeshResources& res = planner::mesh_resources(*mesh, mp);
    const planner::StaticPlan& static_plan = planner::static_plan(attrs, tensors, output, mp);
    const planner::ProgramPlan& plan = planner::solve_program_plan(
        static_plan, planner::solve_fit(static_plan, planner::read_plan_inputs(*mesh), output));

    const planner::Geometry& geo = plan.geo;
    const planner::Split& split = plan.split;
    const planner::Walk& walk = plan.walk;
    const uint32_t G = mp.G;
    const uint32_t L = mp.num_links;
    const bool ring = mp.ring;
    const uint32_t gx = mp.grid.x;
    const uint32_t gy = mp.grid.y;
    const uint32_t n_ports = 2 * L;
    const uint32_t k = split.k;
    const uint32_t n_active = split.n_active();
    const bool is_ru = plan.is_ru;
    const bool gf = plan.gf;
    const bool pre_combine = plan.pre_combine;
    const bool x_sharded = plan.x_sharded;
    const bool is_ln = plan.is_ln;
    const bool fp32_dest = plan.fp32_dest;
    const auto& chips = mp.chips;
    const planner::ChipPlan& ch = chips.at(coord);
    const uint32_t p = ch.p;

    TT_FATAL(!is_ru || tensors.scratch_tensor.has_value(), "all_gather_rms_norm: the R_U path needs scratch_tensor");
    const Tensor& dst_tensor = is_ru ? *tensors.scratch_tensor : output;
    Buffer* in_buf = input.buffer();
    Buffer* dst_buf = dst_tensor.buffer();
    Buffer* out_buf = output.buffer();
    Buffer* g_buf = tensors.gamma.has_value() ? tensors.gamma->buffer() : nullptr;
    Buffer* b_buf = tensors.beta.has_value() ? tensors.beta->buffer() : nullptr;

    const DataType x_dtype = input.dtype();
    const DataType out_dtype = output.dtype();
    const uint32_t T_in = tile_size(x_dtype);
    const auto out_page = static_cast<uint32_t>(out_buf->aligned_page_size());
    const bool has_gamma = tensors.gamma.has_value();
    const bool has_beta = tensors.beta.has_value();
    const DataType g_dtype = has_gamma ? tensors.gamma->dtype() : DataType::BFLOAT16;
    const uint32_t g_eb = agrn_datum_bytes(g_dtype);
    const uint32_t face_hw = tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH;
    const uint32_t gamma_page = 2 * face_hw * g_eb;
    const bool gamma_is_tile = has_gamma && tensors.gamma->layout() == Layout::TILE;
    const uint32_t gamma_src_page = gamma_is_tile ? tt::constants::TILE_HW * g_eb : tt::constants::TILE_WIDTH * g_eb;
    const bool x_is_f32 = x_dtype == DataType::FLOAT32;
    const uint32_t nstats = plan.nstats;
    const uint32_t row_chunk = plan.row_chunk;
    const uint32_t run_pages = plan.run_pages;
    const uint32_t nb = plan.nb;

    const auto& addr = res.addresses;
    const uint32_t ready_addr = addr[aa::gsem::READY];
    const uint32_t bulk_addr = addr[aa::gsem::BULK];
    const uint32_t stats_addr = addr[aa::gsem::STATS];
    const uint32_t stage_ctr_addr = addr[aa::gsem::STAGE_CTR];
    const uint32_t far_ready_addr = addr[aa::gsem::FAR_READY];
    const uint32_t stats_far_addr = addr[aa::gsem::STATS_FAR];
    std::vector<uint32_t> band_addrs;  // own_bands = 1
    band_addrs.reserve(plan.band_need.size());
    for (uint32_t b = 0; b < plan.band_need.size(); ++b) {
        band_addrs.push_back(addr[aa::gsem::BAND0 + b]);
    }
    const uint32_t own_bands = static_cast<uint32_t>(plan.band_need.size());

    const CoreRangeSet full(CoreRange(CoreCoord(0, 0), CoreCoord(gx - 1, gy - 1)));
    auto virt = [&](const CoreCoord& c) { return mesh->worker_core_from_logical_core(c); };
    auto lane = [&](uint32_t l) { return plan.lane(l); };
    auto chunks = [&](uint32_t q, uint32_t part, uint32_t l) {
        const auto [fb, st] = lane(l);
        return walk.chunks(q, part, fb, st);
    };
    auto row_group = [&](uint32_t rr) -> uint32_t {
        if (rr < split.big * split.rows_hi) {
            return rr / split.rows_hi;
        }
        return std::min(
            split.n_groups - 1, split.big + ((rr - split.big * split.rows_hi) / std::max(1u, split.rows_hi - 1)));
    };

    // ---- defines ----
    const KernelDescriptor::Defines defines = agrn_defines(plan);

    // ---- compute config ----
    [[maybe_unused]] const auto [math_fidelity, math_approx_mode, fp32_unused, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh->arch(), attrs.compute_kernel_config);
    ComputeConfigDescriptor cfg;
    cfg.math_fidelity = math_fidelity;
    cfg.fp32_dest_acc_en = fp32_dest;
    cfg.math_approx_mode = math_approx_mode;
    cfg.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const uint32_t id : agrn_fp32_unpack_cbs(plan, x_is_f32)) {
        cfg.unpack_to_dest_mode[id] = UnpackToDestMode::UnpackToDestFp32;
    }

    tt::tt_metal::ProgramDescriptor desc;

    // ---- program semaphores (full grid, agrn_args::sem order) ----
    for (uint32_t want = 0; want < aa::sem::COUNT; ++want) {
        const auto id = desc.find_available_semaphore_id(CoreCoord(0, 0), tt::CoreType::WORKER);
        TT_FATAL(id.has_value() && *id == want, "all_gather_rms_norm: semaphore id {} expected", want);
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = *id, .core_type = tt::CoreType::WORKER, .core_ranges = full, .initial_value = 0});
    }

    // ---- circular buffers (full grid: identical addresses on every core) ----
    agrn_add_cbs(desc.cbs, plan, tensors, output, p, full);

    // ---- chip-level placement ----
    std::vector<CoreCoord> port_list;
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < L; ++l) {
            port_list.push_back(ch.ports[d][l]);
        }
    }
    const std::set<CoreCoord> port_set(port_list.begin(), port_list.end());
    const std::vector<CoreCoord> active = agrn_active_workers(plan, ch, mp.grid, port_set);
    std::vector<uint32_t> active_noc;
    for (uint32_t i = 0; i < n_active && i < active.size(); ++i) {
        active_noc.push_back(agrn_noc_word(virt(active[i])));
    }
    std::array<uint32_t, 2> hub{};
    for (uint32_t d = 0; d < 2; ++d) {
        hub[d] = agrn_noc_word(virt(ch.ports[d][0]));
    }
    CoreCoord mc_lo = active.front();
    CoreCoord mc_hi = active.front();
    for (const auto& c : active) {
        mc_lo = CoreCoord(std::min(mc_lo.x, c.x), std::min(mc_lo.y, c.y));
        mc_hi = CoreCoord(std::max(mc_hi.x, c.x), std::max(mc_hi.y, c.y));
    }
    const uint32_t mc0 = agrn_noc_word(virt(mc_lo));
    const uint32_t mc1 = agrn_noc_word(virt(mc_hi));
    const auto mc_area = static_cast<uint32_t>((mc_hi.x - mc_lo.x + 1) * (mc_hi.y - mc_lo.y + 1));
    auto in_mc = [&](const CoreCoord& c) {
        return mc_lo.x <= c.x && c.x <= mc_hi.x && mc_lo.y <= c.y && c.y <= mc_hi.y;
    };

    std::map<ttnn::MeshCoordinate, SliceSchedule> stats_sched;
    std::map<ttnn::MeshCoordinate, SliceSchedule> bulk_sched;
    for (const auto& [cc, chc] : chips) {
        stats_sched[cc] = agrn_slice_schedule(chc.p, G, ring, false);
        SliceSchedule b = agrn_slice_schedule(chc.p, G, ring, plan.balance);
        for (auto& v : b) {
            if (gf) {
                v.clear();
            } else if (plan.bulk_far && v.size() > 1) {
                v.resize(1);
            }
        }
        bulk_sched[cc] = std::move(b);
    }
    const std::array<std::optional<ttnn::MeshCoordinate>, 2> up_of{ch.prev, ch.next};
    std::array<std::vector<uint32_t>, 2> recv;
    for (uint32_t d = 0; d < 2; ++d) {
        if (up_of[d].has_value()) {
            for (const auto& e : stats_sched.at(*up_of[d])[d]) {
                recv[d].push_back(e.first);
            }
        }
    }
    const auto& stats_far = plan.stats_far;
    std::optional<uint32_t> far_q;
    if (stats_far.has_value()) {
        far_q = chips.at(stats_far->at(coord).far).p;
    }
    const uint32_t far_link = std::min(kFarLinkKnob, L - 1);
    uint32_t far_port = 0;
    if (stats_far.has_value() && far_link > 0) {
        far_port = agrn_noc_word(virt(ch.ports[stats_far->at(coord).send][far_link]));
    }
    uint32_t hub_mask = 0;
    for (uint32_t q = 0; q < G; ++q) {
        if (q == p) {
            continue;
        }
        const bool in_f = std::find(recv[0].begin(), recv[0].end(), q) != recv[0].end();
        const bool in_b = std::find(recv[1].begin(), recv[1].end(), q) != recv[1].end();
        TT_FATAL(in_f || in_b, "slot {} never reaches chip {}", q, p);
        if (!in_f) {
            hub_mask |= 1u << q;
        }
    }

    // ---- worker compile-time args ----
    const std::optional<planner::StagePlan>& sp = plan.stage_plans.at(coord);
    std::vector<uint32_t> worker_ct(aa::worker_ct::COUNT, 0);
    {
        namespace w = aa::worker_ct;
        worker_ct[w::R] = geo.R;
        worker_ct[w::WLT] = geo.Wlt;
        worker_ct[w::K] = k;
        worker_ct[w::N_GROUPS] = split.n_groups;
        worker_ct[w::ROWS_HI] = split.rows_hi;
        worker_ct[w::BIG] = split.big;
        worker_ct[w::CW_NOM] = split.cw_nom;
        worker_ct[w::GRID_X] = gx;
        worker_ct[w::G] = G;
        worker_ct[w::NSTATS] = nstats;
        worker_ct[w::GATHER_TILES] = plan.gather_tiles;
        worker_ct[w::IS_LN] = is_ln ? 1 : 0;
        worker_ct[w::HAS_GAMMA] = has_gamma ? 1 : 0;
        worker_ct[w::HAS_BETA] = has_beta ? 1 : 0;
        worker_ct[w::GAMMA_IS_TILE] = gamma_is_tile ? 1 : 0;
        worker_ct[w::X_PAGE_BYTES] = T_in;
        worker_ct[w::OUT_PAGE_BYTES] = out_page;
        worker_ct[w::GAMMA_ELEM_BYTES] = g_eb;
        worker_ct[w::W_VALID_LAST] = geo.w_valid_last;
        worker_ct[w::W_LOCAL] = geo.W_local;
        worker_ct[w::WT] = geo.Wt;
        worker_ct[w::IS_RU] = is_ru ? 1 : 0;
        worker_ct[w::X_IS_F32] = x_is_f32 ? 1 : 0;
        worker_ct[w::OUT_ELEM_BYTES] = agrn_datum_bytes(out_dtype);
        worker_ct[w::N_PORTS] = n_ports;
        worker_ct[w::ASSEMBLE_SRC_MAX] = plan.src_max;
        worker_ct[w::GAMMA_PAGE_BYTES] = gamma_page;
        worker_ct[w::GAMMA_SRC_PAGE_BYTES] = gamma_src_page;
        worker_ct[w::X_SHARDED] = x_sharded ? 1 : 0;
        worker_ct[w::LAST_CRT] = split.last_rows();
        worker_ct[w::OUT_IN_PLACE] = plan.out_in_place ? 1 : 0;
        worker_ct[w::PRE_COMBINE] = pre_combine ? 1 : 0;
        worker_ct[w::ROW_CHUNK] = row_chunk;
        worker_ct[w::ROWS_PER_OWNER] = plan.rpo;
        worker_ct[w::OWN_BANDS] = own_bands;
        worker_ct[w::XG_PRE] = 0;
        worker_ct[w::STAGE_ON] = sp.has_value() ? 1 : 0;
        worker_ct[w::ST_L] = L;
        worker_ct[w::ST_NB] = nb;
        worker_ct[w::ST_COLS] = walk.cols_eff;
        worker_ct[w::ST_ROW_STRIDE] = walk.row_stride;
        worker_ct[w::ST_SLOT_STRIDE] = walk.slot_stride;
        worker_ct[w::ST_BY_ROW] = walk.shard_w > 0 ? 1 : 0;
        if (sp.has_value()) {
            for (uint32_t l = 0; l < L; ++l) {
                worker_ct[w::ST_LANES + l] = sp->n_st[l];
            }
            for (uint32_t b = 0; b < aa::STAGE_MAX_NB; ++b) {
                worker_ct[w::ST_UNIT_OFF + b] = sp->unit_off[b];
            }
        }
        worker_ct[w::ST_RP] = run_pages;
        worker_ct[w::ST_NCH] = sp.has_value() ? sp->nch_max : 1;
        worker_ct[w::ST_NACT] = n_active;
        worker_ct[w::ST_CTR] = stage_ctr_addr;
        worker_ct[w::OWN_PULL] = 0;
        worker_ct[w::ST_DIRECT] = plan.st_direct ? 1 : 0;
        worker_ct[w::ST_DLIM] = plan.n_direct * run_pages;
        worker_ct[w::ST_ALL_DIRECT] = plan.st_all_direct ? 1 : 0;
        worker_ct[w::ST_DSPLIT] = plan.st_direct ? 1 : 0;
    }

    // ---- worker common runtime args: five tensor addresses, then the scalars ----
    std::vector<uint32_t> common(aa::worker_common::PORTS, 0);
    common[aa::worker_common::EPS_BITS] = planner::f32_bits(attrs.epsilon);
    common[aa::worker_common::INV_W_BITS] = planner::f32_bits(1.0 / static_cast<double>(geo.W));
    common[aa::worker_common::P] = p;
    common[aa::worker_common::HUB_MASK] = hub_mask;
    common[aa::worker_common::FWD_HUB] = hub[planner::FWD];
    common[aa::worker_common::BWD_HUB] = hub[planner::BWD];
    common[aa::worker_common::FAR_PORT] = far_port;
    for (const auto& c : port_list) {
        common.push_back(static_cast<uint32_t>((c.y * gx) + c.x));
    }
    for (const auto& c : port_list) {
        common.push_back(agrn_noc_word(virt(c)));
    }
    for (uint32_t m = 0; m < k; ++m) {
        const uint32_t w_tiles = split.member_width(m, geo.Wlt);
        const uint32_t tail =
            (m * split.cw_nom) + w_tiles == geo.Wlt ? tt::constants::TILE_WIDTH - geo.w_valid_last : 0;
        const uint32_t n = (w_tiles * tt::constants::TILE_WIDTH) - tail;
        common.push_back(planner::f32_bits(1.0 / static_cast<double>(std::max(1u, n))));
    }
    common.push_back(planner::f32_bits(1.0 / static_cast<double>(geo.W_local)));
    common.insert(common.end(), band_addrs.begin(), band_addrs.end());
    if (pre_combine) {
        common.insert(common.end(), active_noc.begin(), active_noc.end());
    }
    if (x_sharded) {
        std::vector<uint32_t> wmap(gx * gy, 0xFFu);
        for (uint32_t i = 0; i < plan.shard_order.size(); ++i) {
            const auto& c = plan.shard_order[i];
            wmap[(c.y * gx) + c.x] = i;
        }
        wmap.resize(tt::round_up(static_cast<uint32_t>(wmap.size()), 4u), 0xFFu);
        for (uint32_t i = 0; i < wmap.size(); i += 4) {
            common.push_back(wmap[i] | (wmap[i + 1] << 8) | (wmap[i + 2] << 16) | (wmap[i + 3] << 24));
        }
    }
    if (sp.has_value()) {
        worker_ct[aa::worker_ct::ST_TBL] = static_cast<uint32_t>(common.size());
        common.insert(common.end(), active_noc.begin(), active_noc.end());
    }
    if (plan.st_direct) {
        worker_ct[aa::worker_ct::ST_DTBL] = static_cast<uint32_t>(common.size());
        const auto& table = plan.direct_plans.at(coord).table;
        common.insert(common.end(), table.begin(), table.end());
    }
    const auto slots_idx = static_cast<uint32_t>(common.size());
    common.push_back(1 + static_cast<uint32_t>(recv[0].size()));
    common.push_back(static_cast<uint32_t>(recv[1].size()));
    common.push_back(p);
    common.insert(common.end(), recv[0].begin(), recv[0].end());
    common.insert(common.end(), recv[1].begin(), recv[1].end());
    KernelDescriptor::Defines worker_defines = defines;
    if (gf) {
        worker_defines.emplace_back("AGRN_GF_RECT_IDX", std::to_string(common.size()));
        for (const Rect& r : agrn_gf_rects(ch, mp.grid, n_active, G)) {
            common.insert(common.end(), {r.x0, r.y0, r.w, r.h});
        }
    }
    KernelDescriptor::Defines reader_defines = worker_defines;
    reader_defines.emplace_back("AGRN_STATS_SLOTS_IDX", std::to_string(slots_idx));

    KernelDescriptor::RTArgList worker_common;
    worker_common.reserve(common.size());
    worker_common.push_back(in_buf);   // X_ADDR
    worker_common.push_back(dst_buf);  // DST_ADDR
    worker_common.push_back(out_buf);  // OUT_ADDR
    worker_common.push_back(g_buf);    // GAMMA_ADDR
    worker_common.push_back(b_buf);    // BETA_ADDR
    worker_common.append(std::vector<uint32_t>(common.begin() + aa::worker_common::NUM_ADDRESS_SLOTS, common.end()));

    std::vector<uint32_t> acc_ct;
    TensorAccessorArgs(x_sharded ? static_cast<const Buffer*>(nullptr) : in_buf).append_to(acc_ct);
    TensorAccessorArgs(dst_buf).append_to(acc_ct);
    TensorAccessorArgs(out_buf).append_to(acc_ct);
    TensorAccessorArgs(static_cast<const Buffer*>(g_buf)).append_to(acc_ct);
    TensorAccessorArgs(static_cast<const Buffer*>(b_buf)).append_to(acc_ct);
    std::vector<uint32_t> worker_ct_acc = worker_ct;
    worker_ct_acc.insert(worker_ct_acc.end(), acc_ct.begin(), acc_ct.end());

    std::vector<CoreRange> port_ranges;
    port_ranges.reserve(port_set.size());
    for (const auto& c : port_set) {
        port_ranges.emplace_back(c, c);
    }
    const CoreRangeSet port_cores = CoreRangeSet(port_ranges).merge_ranges();
    const CoreRangeSet worker_set = full.subtract(port_cores).merge_ranges();

    KernelDescriptor reader;
    reader.kernel_source = agrn_kernel_path("all_gather_rms_norm_reader.cpp");
    reader.core_ranges = worker_set;
    reader.compile_time_args = worker_ct_acc;
    reader.defines = reader_defines;
    reader.emplace_common_runtime_args(worker_common);
    reader.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_0_default};

    KernelDescriptor writer;
    writer.kernel_source = agrn_kernel_path("all_gather_rms_norm_writer.cpp");
    writer.core_ranges = worker_set;
    writer.compile_time_args = worker_ct_acc;
    writer.defines = worker_defines;
    writer.emplace_common_runtime_args(worker_common);
    writer.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_1_default};

    KernelDescriptor compute;
    compute.kernel_source = agrn_kernel_path("all_gather_rms_norm_compute.cpp");
    compute.core_ranges = worker_set;
    compute.compile_time_args = worker_ct;
    compute.defines = worker_defines;
    compute.emplace_common_runtime_args(worker_common);
    compute.config = cfg;

    // ---- port compile-time args ----
    std::vector<uint32_t> port_ct(aa::port_ct::COUNT, 0);
    {
        namespace pc = aa::port_ct;
        port_ct[pc::CB_CHUNKS] = aa::cb::PORT_CHUNKS;
        port_ct[pc::PAGE_BYTES] = out_page;
        port_ct[pc::RUN_PAGES] = run_pages;
        port_ct[pc::GROUP] = kBatch;
        port_ct[pc::INC_EVERY] = kIncEvery;
        port_ct[pc::NB] = nb;
        port_ct[pc::ROWS_EFF] = walk.rows_eff;
        port_ct[pc::COLS_EFF] = walk.cols_eff;
        port_ct[pc::ROW_STRIDE] = walk.row_stride;
        port_ct[pc::SLOT_STRIDE] = walk.slot_stride;
        port_ct[pc::FLAT_SLOT] = is_ru ? 1 : 0;
        port_ct[pc::WLT] = geo.Wlt;
        port_ct[pc::K] = k;
        port_ct[pc::N_GROUPS] = split.n_groups;
        port_ct[pc::ROWS_HI] = split.rows_hi;
        port_ct[pc::BIG] = split.big;
        port_ct[pc::CW_NOM] = split.cw_nom;
        port_ct[pc::PAYLOAD_BYTES] = plan.stats_payload;
        port_ct[pc::SCATTER_RUNS] = walk.scatter_runs;
        port_ct[pc::SHARD_W] = walk.shard_w;
        port_ct[pc::LAST_CRT] = split.last_rows();
        port_ct[pc::READ_DEPTH] = plan.read_depth;
        port_ct[pc::OWN_FROM_DST] = 1;
        port_ct[pc::CB_DESC] = aa::cb::PORT_DESC;
        port_ct[pc::SPLIT_RUNS] = 0;
        port_ct[pc::OWN_BANDS] = own_bands;
        port_ct[pc::EAGER_PUSH] = 1;
        port_ct[pc::CB_STAGE] = aa::cb::STAGE;
        port_ct[pc::STAGE_ON] = sp.has_value() ? 1 : 0;
        port_ct[pc::MERGE_RUNS] = walk.merge;
    }
    TensorAccessorArgs(dst_buf).append_to(port_ct);
    if (gf) {
        TensorAccessorArgs(in_buf).append_to(port_ct);
    }

    KernelDescriptor port_reader;
    port_reader.kernel_source = agrn_kernel_path("all_gather_rms_norm_port_reader.cpp");
    port_reader.core_ranges = port_cores;
    port_reader.compile_time_args = port_ct;
    port_reader.defines = defines;
    port_reader.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_0_default};

    KernelDescriptor port_sender;
    port_sender.kernel_source = agrn_kernel_path("all_gather_rms_norm_port_sender.cpp");
    port_sender.core_ranges = port_cores;
    port_sender.compile_time_args = port_ct;
    port_sender.defines = defines;
    port_sender.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_1_default};

    // gather_first worker lists of the chips this one writes into
    std::map<ttnn::MeshCoordinate, std::vector<CoreCoord>> gf_worker_cache;
    auto gf_dest = [&](const ttnn::MeshCoordinate& cc, uint32_t q, uint32_t tr, uint32_t j) {
        const planner::ChipPlan& chc = chips.at(cc);
        auto it = gf_worker_cache.find(cc);
        if (it == gf_worker_cache.end()) {
            it = gf_worker_cache.emplace(cc, agrn_gf_workers(chc, mp.grid, n_active, G)).first;
        }
        const uint32_t s = (q + G - chc.p) % G;
        const uint32_t g = row_group(tr);
        uint32_t rs = 0;
        for (uint32_t gg = 0; gg < g; ++gg) {
            rs += gg < split.big ? split.rows_hi : split.rows_hi - 1;
        }
        const uint32_t m = j / split.cw_nom;
        const CoreCoord c = it->second.at((s * n_active) + (g * k) + m);
        const uint32_t off = (((tr - rs) * split.member_width(m, geo.Wlt)) + j - (m * split.cw_nom)) * T_in;
        return std::pair<uint32_t, uint32_t>{agrn_noc_word(virt(c)), off};
    };

    const uint32_t record_writers = pre_combine ? plan.n_owners : n_active;
    const auto src_node = mesh->get_fabric_node_id(coord);

    for (uint32_t d = 0; d < 2; ++d) {
        const auto& peer = d == planner::FWD ? ch.next : ch.prev;
        const auto& up = up_of[d];
        for (uint32_t l = 0; l < L; ++l) {
            const CoreCoord core = ch.ports[d][l];
            const auto [first_bank, bank_stride] = lane(l);
            const std::vector<SliceEntry> no_sends;
            const std::vector<SliceEntry>& sends = peer.has_value() ? bulk_sched.at(coord)[d] : no_sends;
            const std::vector<SliceEntry>& up_sends = up.has_value() ? bulk_sched.at(*up)[d] : no_sends;
            std::vector<uint32_t> up_counts;
            up_counts.reserve(up_sends.size());
            for (const auto& [q, part] : up_sends) {
                up_counts.push_back(chunks(q, part, l));
            }
            const IncSim sim = agrn_inc_sim(up_counts);
            uint32_t expect_in = sim.incs;
            // BULK_FAR: the far-sending ports whose ring-opposite chip is this one land on this port
            bool far_dup = false;
            uint32_t far_xy = 0;
            if (plan.bulk_far) {
                for (const auto& [X, chx] : chips) {
                    const planner::FarRoute& fr = stats_far->at(X);
                    if (fr.send != d) {
                        continue;
                    }
                    const uint32_t n = chunks(chx.p, 0, l);
                    if (n == 0 && !gf) {
                        continue;
                    }
                    if (fr.far == coord) {
                        expect_in += agrn_inc_sim({n}).incs;
                    }
                    if (X == coord) {
                        far_dup = peer.has_value();
                        far_xy = agrn_noc_word(virt(chips.at(fr.far).ports[d][l]));
                    }
                }
            }
            std::vector<uint32_t> raw_ids;
            std::vector<uint32_t> raw_dst;
            if (gf) {
                expect_in = 0;
                if (peer.has_value()) {
                    const ttnn::MeshCoordinate& Fc = stats_far->at(coord).far;
                    for (uint32_t tr = l; tr < geo.R; tr += L) {
                        for (uint32_t j = 0; j < geo.Wlt; ++j) {
                            const auto [nxy, off] = gf_dest(*peer, p, tr, j);
                            uint32_t fxy = 0;
                            if (far_dup) {
                                const auto [fxy2, foff] = gf_dest(Fc, p, tr, j);
                                TT_FATAL(foff == off, "all_gather_rms_norm: gather_first landing offsets differ");
                                fxy = fxy2;
                            }
                            raw_ids.push_back((tr * geo.Wlt) + j);
                            raw_dst.insert(raw_dst.end(), {nxy, fxy, off});
                        }
                    }
                    const planner::ChipPlan& pch = chips.at(*peer);
                    raw_dst.push_back(agrn_noc_word(virt(pch.ports[planner::FWD][1])));
                    raw_dst.push_back(aa::sem::CNT0 + ((p + G - pch.p) % G) - 1);
                    if (far_dup) {
                        const planner::ChipPlan& fch = chips.at(Fc);
                        raw_dst.push_back(agrn_noc_word(virt(fch.ports[planner::FWD][1])));
                        raw_dst.push_back(aa::sem::CNT0 + ((p + G - fch.p) % G) - 1);
                    } else {
                        raw_dst.insert(raw_dst.end(), {0u, 0u});
                    }
                } else {
                    raw_dst.insert(raw_dst.end(), {0u, 0u, 0u, 0u});
                }
            }
            std::vector<uint32_t> entries;
            for (uint32_t kk = 0; kk < sends.size(); ++kk) {
                const auto [q, part] = sends[kk];
                if (kk == 0) {
                    entries.insert(entries.end(), {q | (part << 16), 0u, 0u});
                    continue;
                }
                const auto [uq, upart] = up_sends.at(kk - 1);
                TT_FATAL(uq == q && (upart == part || upart == 0), "all_gather_rms_norm: relay schedule mismatch");
                const uint32_t off = (part == 2 && upart == 0) ? chunks(q, 1, l) : 0;
                const uint32_t e = kk - 1;
                entries.insert(
                    entries.end(), {q | (part << 16), sim.I0[e] - (sim.S0[e] / kIncEvery) + 1, sim.S0[e] + off});
            }

            // -- port reader --
            KernelDescriptor::RTArgList r;
            if (gf) {
                r.push_back(in_buf);  // port_reader_gf::X_ADDR
                r.push_back(static_cast<uint32_t>(raw_ids.size()));
                r.append(raw_ids);
                if (d == planner::FWD && l == 1) {
                    r.append({1u, L, G - 1});
                    for (const Rect& rc : agrn_gf_rects(ch, mp.grid, n_active, G)) {
                        r.append(
                            {agrn_noc_word(virt(CoreCoord(rc.x0, rc.y0))),
                             agrn_noc_word(virt(CoreCoord(rc.x0 + rc.w - 1, rc.y0 + rc.h - 1))),
                             rc.w * rc.h});
                    }
                } else {
                    r.push_back(0u);
                }
            }
            {
                namespace pr = aa::port_reader_rt;
                std::vector<uint32_t> fixed(pr::ENTRIES, 0);
                fixed[pr::FIRST_BANK] = first_bank;
                fixed[pr::BANK_STRIDE] = bank_stride;
                fixed[pr::ARRIVAL_ADDR] = bulk_addr;
                fixed[pr::EXPECT_IN] = expect_in;
                fixed[pr::N_ACTIVE] = n_active;
                fixed[pr::NOTIFY_LANDED] = is_ru ? 1 : 0;
                fixed[pr::N_ENTRIES] = static_cast<uint32_t>(sends.size());
                r.push_back(dst_buf);  // DST_ADDR
                r.append(std::vector<uint32_t>(fixed.begin() + 1, fixed.end()));
            }
            std::vector<uint32_t> tail = entries;
            tail.insert(tail.end(), active_noc.begin(), active_noc.end());
            const uint32_t hub_sem =
                l == 0 ? (d == planner::FWD ? aa::sem::STATS_READY : aa::sem::STATS_READY_BWD) + 1 : 0;
            tail.insert(tail.end(), {hub_sem, mc0, mc1, mc_area - (in_mc(core) ? 1u : 0u)});
            const std::vector<uint32_t> no_slots;
            const std::vector<uint32_t>& recv_slots = l == 0 ? recv[d] : no_slots;
            tail.insert(
                tail.end(),
                {stats_addr,
                 stats_far_addr,
                 plan.slot_bytes,
                 (l == 0 && d == planner::FWD) ? p : 0xFFFFu,
                 record_writers,
                 static_cast<uint32_t>(recv_slots.size())});
            for (const uint32_t q : recv_slots) {
                tail.push_back(q | ((far_q.has_value() && q == *far_q) ? (1u << 16) : 0u));
            }
            tail.insert(tail.end(), plan.band_need.begin(), plan.band_need.end());
            tail.insert(tail.end(), plan.band_row_end.begin(), plan.band_row_end.end());
            tail.insert(tail.end(), band_addrs.begin(), band_addrs.end());
            if (sp.has_value()) {
                tail.insert(tail.end(), {1u, sp->tot[l], stage_ctr_addr, n_active, sp->nch_max, l, L, run_pages});
                if (plan.st_direct) {
                    tail.insert(
                        tail.end(),
                        {plan.n_direct, plan.direct_plans.at(coord).writers.at(l), plan.st_all_direct ? 1u : 0u});
                } else {
                    tail.insert(tail.end(), {0u, 0u, 0u});
                }
            } else {
                tail.push_back(0u);
            }
            r.append(tail);
            port_reader.emplace_runtime_args(core, r);

            // -- port sender --
            const bool is_hub = l == 0;
            uint32_t st_expect = (up.has_value() && is_hub) ? static_cast<uint32_t>(stats_sched.at(*up)[d].size()) : 0;
            uint32_t st_expect_far = 0;
            std::vector<uint32_t> st_items;
            std::vector<uint32_t> far_readies;
            if (stats_far.has_value()) {
                const planner::FarRoute& fr = stats_far->at(coord);
                const uint32_t far_chip = mesh->get_fabric_node_id(fr.far).chip_id;
                if (is_hub && peer.has_value()) {
                    st_items.insert(st_items.end(), {p, 0u, 0u, 0xFFFFu});
                }
                if (d == fr.send && l == far_link) {
                    const CoreCoord fh = chips.at(fr.far).ports[planner::FWD][0];
                    st_items.insert(st_items.end(), {p, 0u, agrn_noc_word(virt(fh)), far_chip});
                }
                if (d == fr.send && (l == far_link || far_dup)) {
                    const CoreCoord fs = chips.at(fr.far).ports[stats_far->at(fr.far).send][l];
                    far_readies.insert(far_readies.end(), {far_chip, agrn_noc_word(virt(fs))});
                }
                if (is_hub && d == planner::FWD) {
                    st_expect -= 1;
                    st_expect_far = 1;
                }
            } else if (peer.has_value() && is_hub) {
                const auto& st_sends = stats_sched.at(coord)[d];
                for (uint32_t kk = 0; kk < st_sends.size(); ++kk) {
                    st_items.insert(st_items.end(), {st_sends[kk].first, kk, 0u, 0xFFFFu});
                }
            }
            KernelDescriptor::RTArgList s;
            if (gf) {
                s.push_back(static_cast<uint32_t>(raw_ids.size()));
                s.append(raw_dst);
            }
            {
                namespace ps = aa::port_sender_rt;
                std::vector<uint32_t> fixed(ps::FAR_READIES, 0);
                fixed[ps::FIRST_BANK] = first_bank;
                fixed[ps::BANK_STRIDE] = bank_stride;
                fixed[ps::ARRIVAL_ADDR] = bulk_addr;
                fixed[ps::READY_ADDR] = ready_addr;
                fixed[ps::SEND_READY] = peer.has_value() ? 1 : 0;
                if (peer.has_value()) {
                    const planner::ChipPlan& pch = chips.at(*peer);
                    const auto pn = mesh->get_fabric_node_id(*peer);
                    fixed[ps::READY_XY] = agrn_noc_word(virt(pch.ports[1 - d][l]));
                    fixed[ps::PEER_XY] = agrn_noc_word(virt(pch.ports[d][l]));
                    fixed[ps::DST_MESH_ID] = *pn.mesh_id;
                    fixed[ps::DST_CHIP_ID] = pn.chip_id;
                    fixed[ps::HAS_CONN] = 1;
                }
                fixed[ps::IS_HUB] = is_hub ? 1 : 0;
                fixed[ps::SLOT_BYTES] = plan.slot_bytes;
                fixed[ps::STATS_ARRIVED_ADDR] = stats_addr;
                fixed[ps::STATS_EXPECT_IN] = st_expect;
                fixed[ps::N_ACTIVE] = record_writers;
                fixed[ps::STATS_FAR_ADDR] = stats_far_addr;
                fixed[ps::STATS_EXPECT_FAR] = st_expect_far;
                fixed[ps::FAR_READY_ADDR] = far_ready_addr;
                fixed[ps::STATS_PKT] = plan.stats_pkt;
                fixed[ps::N_FAR_READIES] = static_cast<uint32_t>(far_readies.size() / 2);
                s.push_back(dst_buf);  // DST_ADDR
                s.append(std::vector<uint32_t>(fixed.begin() + 1, fixed.end()));
            }
            std::vector<uint32_t> s_tail = far_readies;
            s_tail.push_back(static_cast<uint32_t>(st_items.size() / 4));
            s_tail.insert(s_tail.end(), st_items.begin(), st_items.end());
            s_tail.push_back(static_cast<uint32_t>(sends.size()));
            for (const auto& [q, part] : sends) {
                s_tail.insert(s_tail.end(), {q | (part << 16), chunks(q, part, l)});
            }
            if (far_dup) {
                s_tail.insert(s_tail.end(), {1u, far_xy, 0u});
            } else {
                s_tail.insert(s_tail.end(), {0u, 0u, 0u});
            }
            if (peer.has_value()) {
                std::vector<uint32_t> conn;
                tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                    src_node, mesh->get_fabric_node_id(*peer), ch.links[d][l], desc, core, conn, tt::CoreType::WORKER);
                s_tail.insert(s_tail.end(), conn.begin(), conn.end());
            }
            s.append(s_tail);
            port_sender.emplace_runtime_args(core, s);
        }
    }

    desc.kernels.resize(aa::kernel::COUNT);
    desc.kernels[aa::kernel::READER] = std::move(reader);
    desc.kernels[aa::kernel::WRITER] = std::move(writer);
    desc.kernels[aa::kernel::COMPUTE] = std::move(compute);
    desc.kernels[aa::kernel::PORT_READER] = std::move(port_reader);
    desc.kernels[aa::kernel::PORT_SENDER] = std::move(port_sender);
    return desc;
}

void AllGatherRmsNormProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const AllGatherRmsNormParams& attrs,
    const AllGatherRmsNormInputs& tensors,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every slot but the tensor addresses: the five worker common address slots, the ports' DST_ADDR
    // (and the gather_first X_ADDR) and the tensor-backed CBs. The worker reader's address slots are the record of
    // the last call: a hit whose addresses all match writes nothing.
    const Tensor& input = tensors.input;
    const bool is_ru = input.logical_shape()[-1] % tt::constants::TILE_WIDTH != 0;
    TT_FATAL(!is_ru || tensors.scratch_tensor.has_value(), "all_gather_rms_norm: the R_U path needs scratch_tensor");
    const std::array<uint32_t, aa::worker_common::NUM_ADDRESS_SLOTS> now{
        input.buffer()->address(),
        (is_ru ? tensors.scratch_tensor->buffer() : output.buffer())->address(),
        output.buffer()->address(),
        tensors.gamma.has_value() ? tensors.gamma->buffer()->address() : 0u,
        tensors.beta.has_value() ? tensors.beta->buffer()->address() : 0u,
    };
    auto& rec = GetCommonRuntimeArgs(program, aa::kernel::READER);
    bool same = true;
    for (uint32_t i = 0; i < now.size(); ++i) {
        same = same && rec[i] == now[i];
    }
    if (same) {
        return;
    }
    const bool input_moved = rec[aa::worker_common::X_ADDR] != now[aa::worker_common::X_ADDR];
    const bool output_moved = rec[aa::worker_common::OUT_ADDR] != now[aa::worker_common::OUT_ADDR];
    const bool dst_moved = rec[aa::worker_common::DST_ADDR] != now[aa::worker_common::DST_ADDR];
    const uint32_t p = rec[aa::worker_common::P];

    // gather_first changes the port args' prefix: read it from the static plan, memoized by specs and attributes
    bool gf = false;
    if (dst_moved || input_moved) {
        auto* mesh = input.device();
        std::vector<CoreCoord> excluded;
        if (input.memory_config().is_sharded()) {
            excluded = planner::ordered_shard_cores(input.memory_config().shard_spec()->grid, true);
        }
        const planner::MeshPlan& mp =
            planner::mesh_plan(*mesh, attrs.cluster_axis, attrs.topology, attrs.num_links, excluded);
        gf = planner::static_plan(attrs, tensors, output, mp).base.gf;
    }

    for (const uint32_t kernel : {aa::kernel::READER, aa::kernel::WRITER, aa::kernel::COMPUTE}) {
        auto& args = GetCommonRuntimeArgs(program, kernel);
        for (uint32_t i = 0; i < now.size(); ++i) {
            args[i] = now[i];
        }
    }
    if (dst_moved || (gf && input_moved)) {
        auto& reader_grid = GetRuntimeArgs(program, aa::kernel::PORT_READER);
        for (auto& column : reader_grid) {
            for (auto& args : column) {
                if (args.size() == 0) {
                    continue;
                }
                uint32_t off = 0;
                if (gf) {
                    args[aa::port_reader_gf::X_ADDR] = now[aa::worker_common::X_ADDR];
                    const uint32_t n_raw = args[aa::port_reader_gf::N_RAW];
                    const uint32_t notify_idx = aa::port_reader_gf::RAW_IDS + n_raw;
                    off = notify_idx + 1;
                    if (args[notify_idx] != 0) {
                        off += 2 + (3 * args[notify_idx + 2]);  // EXP, N_SL, 3 * N_SL multicast words
                    }
                }
                args[off + aa::port_reader_rt::DST_ADDR] = now[aa::worker_common::DST_ADDR];
            }
        }
        auto& sender_grid = GetRuntimeArgs(program, aa::kernel::PORT_SENDER);
        for (auto& column : sender_grid) {
            for (auto& args : column) {
                if (args.size() == 0) {
                    continue;
                }
                const uint32_t off = gf ? 1 + (3 * args[0]) + aa::PORT_SENDER_GF_NOTIFIER_WORDS : 0;
                args[off + aa::port_sender_rt::DST_ADDR] = now[aa::worker_common::DST_ADDR];
            }
        }
    }
    if (input_moved || output_moved) {
        const uint32_t wlt = tt::div_up(static_cast<uint32_t>(input.logical_shape()[-1]), tt::constants::TILE_WIDTH);
        const auto out_page = static_cast<uint32_t>(output.buffer()->aligned_page_size());
        for (const auto& cb : program.circular_buffers()) {
            if (!cb->globally_allocated()) {
                continue;
            }
            const auto& idx = cb->buffer_indices();
            if (input_moved && (idx.contains(aa::cb::X) || idx.contains(aa::cb::X_STATS))) {
                UpdateDynamicCircularBufferAddress(program, cb->id(), *input.buffer());
            } else if (output_moved && idx.contains(aa::cb::OUT_BLOCK)) {
                UpdateDynamicCircularBufferAddress(program, cb->id(), *output.buffer(), p * wlt * out_page);
            }
        }
    }
}

}  // namespace ttnn::operations::all_gather_rms_norm
