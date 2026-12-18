// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>

#include "kernels/swa_halo_attention_args.hpp"
#include "swa_halo_attention_planner.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/kernel_lib/ccl/ccl_helpers_dataflow_host.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::swa_halo_attention {

using namespace tt::tt_metal;

namespace {

namespace sha_args = ::swa_halo_attention;

constexpr const char* kSwaKernelDir = "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/";

std::string swa_kernel_path(const char* name) { return std::string(kSwaKernelDir) + name; }

uint32_t f32_bits(double x) { return std::bit_cast<uint32_t>(static_cast<float>(x)); }

uint32_t pack_noc_xy(const CoreCoord& c) { return (static_cast<uint32_t>(c.y) << 16) | static_cast<uint32_t>(c.x); }

// The Python's _crs: logical cores merged into runs along x within each row.
CoreRangeSet merge_core_rows(const std::vector<CoreCoord>& cores) {
    std::map<size_t, std::vector<size_t>> by_row;
    for (const auto& c : cores) {
        by_row[c.y].push_back(c.x);
    }
    std::vector<CoreRange> ranges;
    for (auto& [y, xs] : by_row) {
        std::sort(xs.begin(), xs.end());
        size_t start = xs.front();
        size_t prev = start;
        for (size_t i = 1; i <= xs.size(); ++i) {
            if (i < xs.size() && xs[i] == prev + 1) {
                prev = xs[i];
                continue;
            }
            ranges.emplace_back(CoreCoord(start, y), CoreCoord(prev, y));
            if (i < xs.size()) {
                start = prev = xs[i];
            }
        }
    }
    return CoreRangeSet(ranges);
}

// SWA_ABLATE=compute,exp,... -> {SWA_ABL_COMPUTE, 1}, ... (measurement only; "" in production)
KernelDescriptor::Defines ablation_defines(const std::string& ablate) {
    KernelDescriptor::Defines defines;
    size_t pos = 0;
    while (pos <= ablate.size()) {
        const size_t comma = std::min(ablate.find(',', pos), ablate.size());
        std::string name = ablate.substr(pos, comma - pos);
        const auto first = name.find_first_not_of(" \t\n\r\f\v");
        if (first != std::string::npos) {
            const auto last = name.find_last_not_of(" \t\n\r\f\v");
            name = name.substr(first, last - first + 1);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) {
                return static_cast<char>(std::toupper(ch));
            });
            defines.emplace_back("SWA_ABL_" + name, "1");
        }
        pos = comma + 1;
    }
    return defines;
}

CBDescriptor swa_cb(uint32_t index, tt::DataFormat fmt, uint32_t page, uint32_t pages, const CoreRangeSet& crs) {
    return CBDescriptor{
        .total_size = page * pages,
        .core_ranges = crs,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = fmt, .page_size = page}},
    };
}

// Named common-arg slots (Buffer* entries become bindings), in slot order.
using SlotArgs = std::vector<std::variant<uint32_t, Buffer*>>;
KernelDescriptor::RTArgList to_rt_list(const SlotArgs& slots, size_t extra = 0) {
    KernelDescriptor::RTArgList list;
    list.reserve(slots.size() + extra);
    for (const auto& v : slots) {
        std::visit([&](auto x) { list.push_back(x); }, v);
    }
    return list;
}

}  // namespace

ComputeConfigDescriptor default_compute_kernel_config() {
    return ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .math_approx_mode = false,
    };
}

OwnedResources allocate_owned_resources(const SwaHaloAttentionParams& /*attrs*/, const SwaHaloAttentionInputs& t) {
    auto* mesh_device = t.q.device();
    const auto& kv_shape = t.kv.logical_shape();
    const TensorSpec scratch_spec(
        ttnn::Shape({1, kv_shape[1], sha_args::NSLOTS * tt::constants::TILE_HEIGHT, kv_shape[3]}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    Tensor scratch = ttnn::create_device_tensor(scratch_spec, mesh_device);
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    const CoreRangeSet all_cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    GlobalSemaphore ready = ttnn::global_semaphore::create_global_semaphore(mesh_device, all_cores, 0);
    return OwnedResources{.scratch = std::move(scratch), .ready = std::move(ready)};
}

ProgramDescriptor build_program_descriptor(
    const SwaHaloAttentionParams& attrs,
    const SwaHaloAttentionInputs& t,
    const Tensor& output,
    const OwnedResources& resources,
    const ttnn::MeshCoordinate& coord) {
    TT_FATAL(
        sha_args::cb::HIGHEST < hal::get_num_dataflow_buffers(),
        "swa_halo_attention: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        sha_args::cb::HIGHEST,
        hal::get_num_dataflow_buffers());

    auto* mesh_device = t.q.device();
    const auto& q_shape = t.q.logical_shape();
    const auto& kv_shape = t.kv.logical_shape();
    const auto& kr_shape = t.key_ring.logical_shape();
    const uint32_t num_q_heads = q_shape[1];
    const uint32_t rows = q_shape[2];
    const uint32_t head_dim = q_shape[3];
    const uint32_t num_kv_heads = kv_shape[1];
    const uint32_t v_head_dim = kv_shape[3] - head_dim;
    const uint32_t slots = kr_shape[0];
    const uint32_t window = kr_shape[2];
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    const uint32_t q_rows_t = rows / tile;
    const uint32_t d_t = head_dim / tile;
    const uint32_t v_t = v_head_dim / tile;
    const uint32_t kv_t = d_t + v_t;
    const uint32_t ring_t = window / tile;
    const uint32_t out_row_tiles = num_q_heads * v_t;
    const auto num_links = static_cast<uint32_t>(attrs.num_links);

    // ---- cores ----
    const planner::Plan plan = planner::solve_plan(planner::PlanInputs{
        .grid = mesh_device->compute_with_storage_grid_size(),
        .num_links = num_links,
        .num_q_heads = num_q_heads,
        .num_kv_heads = num_kv_heads,
        .q_rows_t = q_rows_t,
    });
    std::vector<CoreCoord> worker_cores;
    worker_cores.reserve(plan.workers.size());
    for (const auto& w : plan.workers) {
        worker_cores.push_back(w.core);
    }
    std::vector<CoreCoord> union_cores = worker_cores;
    union_cores.push_back(plan.ring_core);
    union_cores.insert(union_cores.end(), plan.fabric_cores.begin(), plan.fabric_cores.end());
    const CoreRangeSet worker_crs = merge_core_rows(worker_cores);
    const CoreRangeSet ring_crs = merge_core_rows({plan.ring_core});
    const CoreRangeSet fabric_crs = merge_core_rows(plan.fabric_cores);
    const CoreRangeSet union_crs = merge_core_rows(union_cores);

    std::vector<uint32_t> worker_notify;
    worker_notify.reserve(worker_cores.size() + 1);
    for (const auto& c : worker_cores) {
        worker_notify.push_back(pack_noc_xy(mesh_device->worker_core_from_logical_core(c)));
    }
    std::vector<uint32_t> fabric_notify = worker_notify;
    fabric_notify.push_back(pack_noc_xy(mesh_device->worker_core_from_logical_core(plan.ring_core)));

    const uint32_t tile_bf16 = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t tile_fp32 = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf8_tile = tt::tile_size(tt::DataFormat::Bfp8_b);
    const uint32_t meta_page = std::max<uint32_t>(64, tt::round_up(4 * plan.band_max, 64));
    const uint32_t scalar_page = sha_args::SCALAR_SLOT_BYTES;
    constexpr auto BF16 = tt::DataFormat::Float16_b;
    constexpr auto FP32 = tt::DataFormat::Float32;
    constexpr auto U32 = tt::DataFormat::UInt32;
    constexpr auto BF8 = tt::DataFormat::Bfp8_b;
    const uint32_t hb = sha_args::HEADS_BLOCK;
    const uint32_t hpc = sha_args::HEADS_PER_CORE;
    const uint32_t win = sha_args::WIN_TILES;

    ProgramDescriptor desc;
    {
        namespace cb = sha_args::cb;
        namespace rcb = sha_args::ring_cb;
        namespace fcb = sha_args::fabric_cb;
        const uint32_t ring_depth = kv_t * sha_args::RING_DEPTH_ROWS;
        desc.cbs = {
            swa_cb(cb::Q, BF16, tile_bf16, hb * d_t * sha_args::Q_DEPTH, worker_crs),
            swa_cb(cb::K, BF16, tile_bf16, d_t * plan.r_max, worker_crs),
            swa_cb(cb::V, BF16, tile_bf16, v_t * plan.r_max, worker_crs),
            swa_cb(cb::MASK, BF16, tile_bf16, win * sha_args::MASK_DEPTH, worker_crs),
            swa_cb(cb::COL0, BF16, tile_bf16, sha_args::NUM_COL0, worker_crs),
            swa_cb(cb::SINK_IN, FP32, tile_fp32, hpc, worker_crs),
            swa_cb(cb::SCALER, BF16, tile_bf16, 1, worker_crs),
            swa_cb(cb::META, U32, meta_page, 1, worker_crs),
            swa_cb(cb::SINKT, FP32, tile_fp32, hpc, worker_crs),
            swa_cb(cb::S, FP32, tile_fp32, hb * win, worker_crs),
            swa_cb(cb::SM, FP32, tile_fp32, hb * win, worker_crs),
            swa_cb(cb::MAX, FP32, tile_fp32, hb, worker_crs),
            swa_cb(cb::P, FP32, tile_fp32, hb * win, worker_crs),
            swa_cb(cb::PSINK, FP32, tile_fp32, 2 * hpc, worker_crs),
            swa_cb(cb::RSUM, FP32, tile_fp32, hb, worker_crs),
            swa_cb(cb::O, FP32, tile_fp32, hb * v_t, worker_crs),
            swa_cb(cb::OUT, BF16, tile_bf16, hb * v_t * sha_args::OUT_DEPTH, worker_crs),
            swa_cb(cb::SCALAR_RD, U32, scalar_page, sha_args::SCALAR_SLOTS, worker_crs),
            swa_cb(cb::MASK_TBL, BF16, tile_bf16, sha_args::NUM_MASK_TBL, worker_crs),
            swa_cb(rcb::RIN, BF8, bf8_tile, ring_depth, ring_crs),
            swa_cb(rcb::ROUT, BF16, tile_bf16, ring_depth, ring_crs),
            swa_cb(rcb::NIN, BF16, tile_bf16, ring_depth, ring_crs),
            swa_cb(rcb::NOUT, BF8, bf8_tile, ring_depth, ring_crs),
            swa_cb(rcb::RMW, BF8, bf8_tile, kv_t, ring_crs),
            swa_cb(rcb::RSCALAR, U32, scalar_page, sha_args::SCALAR_SLOTS, ring_crs),
            swa_cb(fcb::STAGE, BF16, tile_bf16, num_kv_heads * kv_t, fabric_crs),
            swa_cb(fcb::FSCALAR, U32, scalar_page, sha_args::SCALAR_SLOTS, fabric_crs),
        };
    }

    auto fill_geom = [&](std::vector<uint32_t>& ct, uint32_t at) {
        namespace g = sha_args::geom_ct;
        ct[at + g::ROWS] = rows;
        ct[at + g::Q_ROWS_T] = q_rows_t;
        ct[at + g::D_T] = d_t;
        ct[at + g::V_T] = v_t;
        ct[at + g::KV_T] = kv_t;
        ct[at + g::RING_T] = ring_t;
        ct[at + g::NUM_KV_HEADS] = num_kv_heads;
        ct[at + g::NSLOTS] = sha_args::NSLOTS;
        ct[at + g::NUM_LINKS] = num_links;
    };

    Buffer* scratch = resources.scratch.buffer();
    const KernelDescriptor::Defines ablation = ablation_defines(attrs.ablate);
    const uint32_t sp_row = coord[static_cast<int32_t>(attrs.cluster_axis)];

    // ---- worker reader ----
    KernelDescriptor reader;
    {
        namespace ct = sha_args::reader_ct;
        namespace cb = sha_args::cb;
        namespace sem = sha_args::sem;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_Q] = cb::Q;
        args[ct::CB_K] = cb::K;
        args[ct::CB_V] = cb::V;
        args[ct::CB_MASK] = cb::MASK;
        args[ct::CB_COL0] = cb::COL0;
        args[ct::CB_SINK_IN] = cb::SINK_IN;
        args[ct::CB_SCALER] = cb::SCALER;
        args[ct::CB_META] = cb::META;
        args[ct::CB_SCALAR] = cb::SCALAR_RD;
        args[ct::CB_MASK_TBL] = cb::MASK_TBL;
        args[ct::SEM_HALO] = sem::HALO;
        args[ct::SEM_RING_OLD] = sem::RING_OLD;
        args[ct::HEADS_PER_CORE] = hpc;
        fill_geom(args, ct::ROWS);
        args[ct::R_MAX] = plan.r_max;
        args[ct::HB] = hb;
        args[ct::SEM_ROWS] = sem::ROWS;
        args[ct::SEM_DEFER] = sem::DEFER;
        args[ct::SEM_QW] = sem::QW;
        for (const Tensor* tensor : {&t.q, &t.kv}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        TensorAccessorArgs(*scratch).append_to(args);
        for (const Tensor* tensor : {&t.sink, &t.start, &t.end}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        reader.kernel_source = swa_kernel_path("swa_halo_attention_reader.cpp");
        reader.core_ranges = worker_crs;
        reader.compile_time_args = std::move(args);
        reader.defines = ablation;
        std::vector<std::variant<uint32_t, Buffer*>> common(sha_args::reader_common::COUNT, 0u);
        common[sha_args::reader_common::Q_ADDR] = t.q.buffer();
        common[sha_args::reader_common::KV_ADDR] = t.kv.buffer();
        common[sha_args::reader_common::SCR_ADDR] = scratch;
        common[sha_args::reader_common::SINK_ADDR] = t.sink.buffer();
        common[sha_args::reader_common::START_ADDR] = t.start.buffer();
        common[sha_args::reader_common::END_ADDR] = t.end.buffer();
        reader.emplace_common_runtime_args(to_rt_list(common));
        reader.config = ReaderConfigDescriptor{};
    }

    // ---- worker compute ----
    KernelDescriptor compute;
    {
        namespace ct = sha_args::compute_ct;
        namespace cb = sha_args::cb;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_Q] = cb::Q;
        args[ct::CB_K] = cb::K;
        args[ct::CB_V] = cb::V;
        args[ct::CB_MASK] = cb::MASK;
        args[ct::CB_COL0] = cb::COL0;
        args[ct::CB_SINK_IN] = cb::SINK_IN;
        args[ct::CB_SCALER] = cb::SCALER;
        args[ct::CB_META] = cb::META;
        args[ct::CB_SINKT] = cb::SINKT;
        args[ct::CB_S] = cb::S;
        args[ct::CB_SM] = cb::SM;
        args[ct::CB_MAX] = cb::MAX;
        args[ct::CB_P] = cb::P;
        args[ct::CB_RSUM] = cb::RSUM;
        args[ct::CB_O] = cb::O;
        args[ct::CB_OUT] = cb::OUT;
        args[ct::HEADS_PER_CORE] = hpc;
        args[ct::D_T] = d_t;
        args[ct::V_T] = v_t;
        args[ct::SCALE_BITS] = f32_bits(attrs.scale);
        args[ct::INV_SCALE_BITS] = f32_bits(1.0 / attrs.scale);
        args[ct::R_MAX] = plan.r_max;
        args[ct::HB] = hb;
        args[ct::CB_PSINK] = cb::PSINK;
        compute.kernel_source = swa_kernel_path("swa_halo_attention_compute.cpp");
        compute.core_ranges = worker_crs;
        compute.compile_time_args = std::move(args);
        compute.defines = ablation;
        compute.config = attrs.compute_kernel_config;
    }

    // ---- worker writer ----
    KernelDescriptor writer;
    {
        namespace ct = sha_args::writer_ct;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_OUT] = sha_args::cb::OUT;
        args[ct::HEADS_PER_CORE] = hpc;
        args[ct::V_T] = v_t;
        args[ct::OUT_ROW_TILES] = out_row_tiles;
        args[ct::HB] = hb;
        args[ct::CB_Q] = sha_args::cb::Q;
        args[ct::D_T] = d_t;
        args[ct::Q_ROWS_T] = q_rows_t;
        args[ct::SEM_DEFER] = sha_args::sem::DEFER;
        args[ct::SEM_QW] = sha_args::sem::QW;
        TensorAccessorArgs(*output.buffer()).append_to(args);
        TensorAccessorArgs(*t.q.buffer()).append_to(args);
        writer.kernel_source = swa_kernel_path("swa_halo_attention_writer.cpp");
        writer.core_ranges = worker_crs;
        writer.compile_time_args = std::move(args);
        writer.defines = ablation;
        std::vector<std::variant<uint32_t, Buffer*>> common(sha_args::writer_common::COUNT, 0u);
        common[sha_args::writer_common::OUT_ADDR] = output.buffer();
        common[sha_args::writer_common::Q_ADDR] = t.q.buffer();
        writer.emplace_common_runtime_args(to_rt_list(common));
        writer.config = WriterConfigDescriptor{};
    }

    // ---- worker per-core args (fixed by the key) ----
    reader.runtime_args.reserve(plan.workers.size());
    compute.runtime_args.reserve(plan.workers.size());
    writer.runtime_args.reserve(plan.workers.size());
    for (const auto& w : plan.workers) {
        namespace rrt = sha_args::reader_rt;
        const CoreCoord partner = mesh_device->worker_core_from_logical_core(w.partner);
        std::vector<uint32_t> r(rrt::COUNT);
        r[rrt::SP_ROW] = sp_row;
        r[rrt::KV_GROUP] = w.kv_group;
        r[rrt::HEAD0] = w.head0;
        r[rrt::QT0] = w.qt0;
        r[rrt::BAND] = w.band;
        r[rrt::IS_LEADER] = w.is_leader ? 1u : 0u;
        r[rrt::PARTNER_X] = partner.x;
        r[rrt::PARTNER_Y] = partner.y;
        r[rrt::DEFER_WAIT] = w.defer_wait;
        r[rrt::DEFER_NTGT] = static_cast<uint32_t>(w.defer_targets.size());
        for (const auto& target : w.defer_targets) {
            r.push_back(pack_noc_xy(mesh_device->worker_core_from_logical_core(target)));
        }
        reader.runtime_args.emplace_back(w.core, std::move(r));

        std::vector<uint32_t> c(sha_args::compute_rt::COUNT);
        c[sha_args::compute_rt::BAND] = w.band;
        compute.runtime_args.emplace_back(w.core, std::move(c));

        namespace wrt = sha_args::writer_rt;
        std::vector<uint32_t> wr(wrt::COUNT);
        wr[wrt::QT0] = w.qt0;
        wr[wrt::BAND] = w.band;
        wr[wrt::HEAD0] = w.head0;
        wr[wrt::DEFER_WAIT] = w.defer_wait;
        writer.runtime_args.emplace_back(w.core, std::move(wr));
    }

    // ---- ring reader ----
    KernelDescriptor ring_reader;
    {
        namespace ct = sha_args::ring_reader_ct;
        namespace common_slot = sha_args::ring_reader_common;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_RIN] = sha_args::ring_cb::RIN;
        args[ct::CB_NIN] = sha_args::ring_cb::NIN;
        args[ct::CB_SCALAR] = sha_args::ring_cb::RSCALAR;
        args[ct::SEM_HALO] = sha_args::sem::HALO;
        args[ct::SLOTS] = slots;
        fill_geom(args, ct::GEOM);
        for (const Tensor* tensor : {&t.key_ring, &t.value_ring, &t.kv}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        TensorAccessorArgs(*scratch).append_to(args);
        for (const Tensor* tensor : {&t.slot, &t.start, &t.end}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        ring_reader.kernel_source = swa_kernel_path("swa_halo_attention_ring_reader.cpp");
        ring_reader.core_ranges = ring_crs;
        ring_reader.compile_time_args = std::move(args);
        std::vector<std::variant<uint32_t, Buffer*>> common(common_slot::COUNT, 0u);
        common[common_slot::KR_ADDR] = t.key_ring.buffer();
        common[common_slot::VR_ADDR] = t.value_ring.buffer();
        common[common_slot::KV_ADDR] = t.kv.buffer();
        common[common_slot::SCR_ADDR] = scratch;
        common[common_slot::SLOT_ADDR] = t.slot.buffer();
        common[common_slot::START_ADDR] = t.start.buffer();
        common[common_slot::END_ADDR] = t.end.buffer();
        ring_reader.emplace_common_runtime_args(to_rt_list(common));
        std::vector<uint32_t> r(sha_args::ring_reader_rt::COUNT);
        r[sha_args::ring_reader_rt::SP_ROW] = sp_row;
        ring_reader.runtime_args.emplace_back(plan.ring_core, std::move(r));
        ring_reader.config = ReaderConfigDescriptor{};
    }

    // ---- ring compute ----
    KernelDescriptor ring_compute;
    {
        namespace ct = sha_args::ring_compute_ct;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_RIN] = sha_args::ring_cb::RIN;
        args[ct::CB_ROUT] = sha_args::ring_cb::ROUT;
        args[ct::CB_NIN] = sha_args::ring_cb::NIN;
        args[ct::CB_NOUT] = sha_args::ring_cb::NOUT;
        args[ct::KV_T] = kv_t;
        args[ct::OLD_ROWS] = ring_t * num_kv_heads;
        args[ct::NEW_ROWS] = (sha_args::HALO_ROWS + 1) * num_kv_heads;
        ring_compute.kernel_source = swa_kernel_path("swa_halo_attention_ring_compute.cpp");
        ring_compute.core_ranges = ring_crs;
        ring_compute.compile_time_args = std::move(args);
        ring_compute.config = attrs.compute_kernel_config;
    }

    // ---- ring writer ----
    KernelDescriptor ring_writer;
    {
        namespace ct = sha_args::ring_writer_ct;
        namespace common_slot = sha_args::ring_writer_common;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_ROUT] = sha_args::ring_cb::ROUT;
        args[ct::CB_NOUT] = sha_args::ring_cb::NOUT;
        args[ct::CB_RMW] = sha_args::ring_cb::RMW;
        args[ct::CB_SCALAR] = sha_args::ring_cb::RSCALAR;
        args[ct::SEM_RING_OLD] = sha_args::sem::RING_OLD;
        args[ct::SLOTS] = slots;
        args[ct::BF8_BYTES] = bf8_tile;
        fill_geom(args, ct::GEOM);
        for (const Tensor* tensor : {&t.key_ring, &t.value_ring}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        TensorAccessorArgs(*scratch).append_to(args);
        for (const Tensor* tensor : {&t.slot, &t.start, &t.end}) {
            TensorAccessorArgs(*tensor->buffer()).append_to(args);
        }
        ring_writer.kernel_source = swa_kernel_path("swa_halo_attention_ring_writer.cpp");
        ring_writer.core_ranges = ring_crs;
        ring_writer.compile_time_args = std::move(args);
        std::vector<std::variant<uint32_t, Buffer*>> common(common_slot::COUNT, 0u);
        common[common_slot::KR_ADDR] = t.key_ring.buffer();
        common[common_slot::VR_ADDR] = t.value_ring.buffer();
        common[common_slot::SCR_ADDR] = scratch;
        common[common_slot::SLOT_ADDR] = t.slot.buffer();
        common[common_slot::START_ADDR] = t.start.buffer();
        common[common_slot::END_ADDR] = t.end.buffer();
        common[common_slot::NUM_NOTIFY] = static_cast<uint32_t>(worker_notify.size());
        KernelDescriptor::RTArgList list = to_rt_list(common, worker_notify.size());
        list.append(worker_notify);  // notify tail from ring_writer_common::COUNT
        ring_writer.emplace_common_runtime_args(list);
        ring_writer.config = WriterConfigDescriptor{};
    }

    // ---- fabric ----
    KernelDescriptor fabric;
    {
        namespace ct = sha_args::fabric_ct;
        namespace common_slot = sha_args::fabric_common;
        std::vector<uint32_t> args(ct::COUNT);
        args[ct::CB_STAGE] = sha_args::fabric_cb::STAGE;
        args[ct::CB_SCALAR] = sha_args::fabric_cb::FSCALAR;
        args[ct::SEM_ARRIVED] = sha_args::sem::ARRIVED;
        args[ct::SEM_HALO] = sha_args::sem::HALO;
        args[ct::ALIGNMENT] = hal::get_l1_alignment();
        fill_geom(args, ct::GEOM);
        TensorAccessorArgs(*t.kv.buffer()).append_to(args);
        TensorAccessorArgs(*scratch).append_to(args);
        TensorAccessorArgs(*t.start.buffer()).append_to(args);
        TensorAccessorArgs(*t.end.buffer()).append_to(args);
        fabric.kernel_source = swa_kernel_path("swa_halo_attention_fabric.cpp");
        fabric.core_ranges = fabric_crs;
        fabric.compile_time_args = std::move(args);
        std::vector<std::variant<uint32_t, Buffer*>> common(common_slot::COUNT, 0u);
        common[common_slot::KV_ADDR] = t.kv.buffer();
        common[common_slot::SCR_ADDR] = scratch;
        common[common_slot::START_ADDR] = t.start.buffer();
        common[common_slot::END_ADDR] = t.end.buffer();
        fabric.emplace_common_runtime_args(to_rt_list(common));
        fabric.config = WriterConfigDescriptor{};
    }

    desc.kernels.resize(sha_args::kernel::COUNT);
    desc.kernels[sha_args::kernel::READER] = std::move(reader);
    desc.kernels[sha_args::kernel::COMPUTE] = std::move(compute);
    desc.kernels[sha_args::kernel::WRITER] = std::move(writer);
    desc.kernels[sha_args::kernel::RING_READER] = std::move(ring_reader);
    desc.kernels[sha_args::kernel::RING_COMPUTE] = std::move(ring_compute);
    desc.kernels[sha_args::kernel::RING_WRITER] = std::move(ring_writer);
    desc.kernels[sha_args::kernel::FABRIC] = std::move(fabric);

    for (uint32_t id = 0; id < sha_args::sem::COUNT; ++id) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = union_crs, .initial_value = 0});
    }

    // ---- fabric per-core args: the connection block first, then fabric_rt slots, then the notify tail ----
    ttnn::MeshCoordinate peer = coord;
    peer[static_cast<int32_t>(attrs.cluster_axis)] = 1 - sp_row;
    const auto src_id = mesh_device->get_fabric_node_id(coord);
    const auto route = ttnn::ccl::dataflow::ccl_dm_route(mesh_device, coord, peer, ttnn::ccl::Topology::Linear);
    uint32_t route_mesh = 0;
    uint32_t route_word = route.num_hops;
    if (attrs.fabric_2d) {
        const auto peer_id = mesh_device->get_fabric_node_id(peer);
        route_mesh = *peer_id.mesh_id;
        route_word = peer_id.chip_id;
    }
    const auto ready_addr =
        static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(resources.ready));
    for (uint32_t link = 0; link < num_links; ++link) {
        const CoreCoord& core = plan.fabric_cores[link];
        std::vector<uint32_t> rt = ttnn::ccl::dataflow::build_ccl_fabric_rt_args(
            *mesh_device, src_id, route.neighbor_id, link, desc, core, route.is_forward);
        const CoreCoord partner = mesh_device->worker_core_from_logical_core(core);
        namespace frt = sha_args::fabric_rt;
        std::vector<uint32_t> slots_block(frt::COUNT);
        slots_block[frt::READY_SEM_ADDR] = ready_addr;
        slots_block[frt::PARTNER_X] = partner.x;
        slots_block[frt::PARTNER_Y] = partner.y;
        slots_block[frt::ROUTE_MESH] = route_mesh;
        slots_block[frt::ROUTE_WORD] = route_word;
        slots_block[frt::SP_ROW] = sp_row;
        slots_block[frt::LINK] = link;
        slots_block[frt::NUM_NOTIFY] = static_cast<uint32_t>(fabric_notify.size());
        rt.insert(rt.end(), slots_block.begin(), slots_block.end());
        rt.insert(rt.end(), fabric_notify.begin(), fabric_notify.end());
        desc.kernels[sha_args::kernel::FABRIC].runtime_args.emplace_back(core, std::move(rt));
    }
    return desc;
}

SwaHaloAttentionMeshWorkloadFactory::cached_mesh_workload_t SwaHaloAttentionMeshWorkloadFactory::create_mesh_workload(
    const SwaHaloAttentionParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SwaHaloAttentionInputs& tensor_args,
    Tensor& output) {
    // Owned for the cached workload's whole life; allocated before any program is built.
    const OwnedResources resources = allocate_owned_resources(attrs, tensor_args);
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& coord : tensor_coords.coords()) {
        Program program{build_program_descriptor(attrs, tensor_args, output, resources, coord)};
        workload.add_program(ttnn::MeshCoordinateRange(coord), std::move(program));
        shared.emplace(ttnn::MeshCoordinateRange(coord), shared_variables_t{.resources = resources});
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void SwaHaloAttentionMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SwaHaloAttentionParams& /*attrs*/,
    const SwaHaloAttentionInputs& t,
    Tensor& output) {
    // The call's addresses, read once; the scratch and the ready semaphore are owned and never move.
    const auto q_addr = t.q.buffer()->address();
    const auto kv_addr = t.kv.buffer()->address();
    const auto sink_addr = t.sink.buffer()->address();
    const auto kr_addr = t.key_ring.buffer()->address();
    const auto vr_addr = t.value_ring.buffer()->address();
    const auto slot_addr = t.slot.buffer()->address();
    const auto start_addr = t.start.buffer()->address();
    const auto end_addr = t.end.buffer()->address();
    const auto out_addr = output.buffer()->address();
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        {
            namespace s = sha_args::reader_common;
            auto& args = GetCommonRuntimeArgs(program, sha_args::kernel::READER);
            args[s::Q_ADDR] = q_addr;
            args[s::KV_ADDR] = kv_addr;
            args[s::SINK_ADDR] = sink_addr;
            args[s::START_ADDR] = start_addr;
            args[s::END_ADDR] = end_addr;
        }
        {
            namespace s = sha_args::writer_common;
            auto& args = GetCommonRuntimeArgs(program, sha_args::kernel::WRITER);
            args[s::OUT_ADDR] = out_addr;
            args[s::Q_ADDR] = q_addr;
        }
        {
            namespace s = sha_args::ring_reader_common;
            auto& args = GetCommonRuntimeArgs(program, sha_args::kernel::RING_READER);
            args[s::KR_ADDR] = kr_addr;
            args[s::VR_ADDR] = vr_addr;
            args[s::KV_ADDR] = kv_addr;
            args[s::SLOT_ADDR] = slot_addr;
            args[s::START_ADDR] = start_addr;
            args[s::END_ADDR] = end_addr;
        }
        {
            namespace s = sha_args::ring_writer_common;
            auto& args = GetCommonRuntimeArgs(program, sha_args::kernel::RING_WRITER);
            args[s::KR_ADDR] = kr_addr;
            args[s::VR_ADDR] = vr_addr;
            args[s::SLOT_ADDR] = slot_addr;
            args[s::START_ADDR] = start_addr;
            args[s::END_ADDR] = end_addr;
        }
        {
            namespace s = sha_args::fabric_common;
            auto& args = GetCommonRuntimeArgs(program, sha_args::kernel::FABRIC);
            args[s::KV_ADDR] = kv_addr;
            args[s::START_ADDR] = start_addr;
            args[s::END_ADDR] = end_addr;
        }
    }
}

}  // namespace ttnn::operations::swa_halo_attention
