// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_plan_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

#include <string>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

namespace {
namespace kp = ::sparse_sdpa::kv_plan;

constexpr uint32_t kWorkers = 5;  // per core: both data movement RISCs and the three TRISCs
constexpr uint32_t kSubBinWords = 8;
constexpr uint32_t kMaxDistinct = 1024;
constexpr uint32_t kNumSems = 9;  // ARRIVE, GO, DONE x5, LOADED, SCRATCH (see the kernels)
constexpr tt::tt_metal::KernelHandle kReader = 0, kWriter = 1;
constexpr uint32_t kCommonAddrs = 1;  // common args: [0] unused, [1..3] indices, plan indices, row list

uint32_t align64(uint32_t n) { return (n + 63) / 64 * 64; }

// The scratch layout and work split (kernels/sparse_sdpa_plan_common.hpp reads the same numbers as ct args).
struct Geometry {
    uint32_t G, S, topk, split, max_units, seg, nlkeys, cnt_stride, work_bytes, spo;
    uint32_t o_rows, o_nv, o_bins, o_merged, o_inbox, o_reply, o_cnt, o_dist, o_list, o_work, bytes;

    static Geometry make(const SparseSDPAPlanParams& attrs, const SparseSDPAPlanInputs& args) {
        Geometry g{};
        g.G = attrs.grid.num_cores();
        g.S = args.indices.logical_shape()[2];
        g.topk = args.indices.logical_shape()[3];
        const uint32_t nw = kWorkers * g.G;
        g.spo = kp::PAGE_WORDS / kWorkers;
        g.split = 1;  // units small enough that every worker gets about the same picks
        while (g.split < 16 && g.S * g.split < 4 * nw && g.topk % (2 * g.split * 16) == 0) {
            g.split *= 2;
        }
        g.max_units = tt::div_up(g.S * g.split, nw);
        g.seg = g.topk / g.split;
        g.nlkeys = tt::div_up(attrs.kv_rows, nw);
        g.cnt_stride = tt::round_up(g.nlkeys, 16);
        g.work_bytes = tt::round_up(std::max<uint32_t>(nw, 2 * 16 * 4), 16);
        const uint32_t mbw = (1 + kWorkers * (kSubBinWords - 2) + 3) / 4 * 4;
        const uint32_t block = kWorkers * mbw * 4;
        uint32_t off = 0;
        g.o_rows = off;
        off = align64(off + kWorkers * g.max_units * g.seg * 4);
        g.o_nv = off;
        off = align64(off + kWorkers * g.max_units * 4);
        g.o_bins = off;
        off = align64(off + g.G * kWorkers * kWorkers * kSubBinWords * 4);
        g.o_merged = off;
        off = align64(off + g.G * block);
        g.o_inbox = off;
        off = align64(off + g.G * block);
        g.o_reply = off;
        off = align64(off + g.G * block);
        g.o_cnt = off;
        off = align64(off + kWorkers * g.cnt_stride);
        g.o_dist = off;
        off = align64(off + kWorkers * kMaxDistinct * 2);
        g.o_list = off;
        off = align64(off + 2 * kp::PAGE_WORDS * 4);
        g.o_work = off;
        off = align64(off + kWorkers * g.work_bytes);
        g.bytes = off;
        return g;
    }
};

std::vector<tt::tt_metal::CoreCoord> grid_cores(const tt::tt_metal::CoreRangeSet& grid) {
    std::vector<tt::tt_metal::CoreCoord> out;
    const auto r = *grid.ranges().begin();
    for (uint32_t y = r.start_coord.y; y <= r.end_coord.y; ++y) {
        for (uint32_t x = r.start_coord.x; x <= r.end_coord.x; ++x) {
            out.emplace_back(x, y);
        }
    }
    return out;
}

void validate_runtime(const SparseSDPAPlanInputs& args) {
    const auto& idx = args.indices;
    TT_FATAL(
        idx.storage_type() == StorageType::DEVICE && idx.buffer() != nullptr && !idx.memory_config().is_sharded(),
        "sparse_sdpa_plan: indices must be an interleaved device tensor");
}
}  // namespace

void SparseSDPAPlanOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    validate_runtime(args);
    const auto& idx = args.indices;
    const auto s = idx.logical_shape();
    TT_FATAL(
        idx.dtype() == DataType::UINT32 && idx.layout() == Layout::ROW_MAJOR && s.rank() == 4 && s[0] == 1 && s[1] == 1,
        "sparse_sdpa_plan: indices must be [1, 1, S, TOPK] uint32 row-major");
    TT_FATAL(attrs.grid.ranges().size() == 1, "sparse_sdpa_plan: the grid must be one rectangle");
    const auto g = Geometry::make(attrs, args);
    TT_FATAL(g.G <= kp::PAGES, "sparse_sdpa_plan: at most {} cores", kp::PAGES);
    TT_FATAL(g.seg * 4 % 64 == 0, "sparse_sdpa_plan: TOPK {} too small", g.topk);
    TT_FATAL(g.max_units * g.seg <= 0x10000, "sparse_sdpa_plan: too many picks per worker");
    TT_FATAL(attrs.kv_rows < (1u << 24) && g.nlkeys < 0x10000, "sparse_sdpa_plan: kv_rows {} too large", attrs.kv_rows);
    TT_FATAL(attrs.owner_cap < 128 && attrs.min_count >= 1, "sparse_sdpa_plan: owner_cap < 128, min_count >= 1");
    TT_FATAL(attrs.sample_stride >= 1, "sparse_sdpa_plan: sample_stride >= 1");
}

void SparseSDPAPlanOperation::validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t& args) {
    validate_runtime(args);
}

SparseSDPAPlanOperation::spec_return_value_t SparseSDPAPlanOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& args) {
    const tt::tt_metal::TensorLayout rm(
        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{BufferType::DRAM});
    return {
        tt::tt_metal::TensorSpec(args.indices.logical_shape(), rm),
        tt::tt_metal::TensorSpec(Shape({1, 1, kp::PAGES, kp::PAGE_WORDS}), rm)};
}

SparseSDPAPlanOperation::topology_return_value_t SparseSDPAPlanOperation::compute_output_topologies(
    const operation_attributes_t&, const tensor_args_t& args) {
    const auto& topology = args.indices.tensor_topology();  // each chip plans its own indices
    return {topology, topology};
}

SparseSDPAPlanOperation::tensor_return_value_t SparseSDPAPlanOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    tensor_return_value_t out;
    for (const auto& spec : compute_output_specs(attrs, args)) {
        out.push_back(create_device_tensor(spec, args.indices.device()));
    }
    return out;
}

ttsl::hash::hash_t SparseSDPAPlanOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    return tt::tt_metal::operation::hash_operation<SparseSDPAPlanOperation>(
        attrs.kv_rows,
        attrs.knee_pct,
        attrs.owner_cap,
        attrs.min_count,
        attrs.sample_stride,
        attrs.grid,
        args.indices.logical_shape(),
        args.indices.memory_config().buffer_type());
}

tt::tt_metal::ProgramDescriptor SparseSDPAPlanOperation::ProgramFactory::create_descriptor(
    const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& outputs) {
    const auto g = Geometry::make(attrs, args);
    auto* device = args.indices.device();
    const auto cores = grid_cores(attrs.grid);
    tt::tt_metal::ProgramDescriptor desc;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = g.bytes,
        .core_ranges = attrs.grid,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = 0, .data_format = tt::DataFormat::RawUInt32, .page_size = g.bytes}}},
    });
    for (uint32_t i = 0; i < kNumSems; ++i) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = i, .core_type = tt::CoreType::WORKER, .core_ranges = attrs.grid, .initial_value = 0});
    }
    const bool idx_dram = args.indices.memory_config().buffer_type() == BufferType::DRAM;
    auto ct = [&](uint32_t role) {
        return std::vector<uint32_t>{
            role,
            g.G,
            g.S,
            g.topk,
            g.split,
            g.max_units,
            attrs.knee_pct,
            attrs.owner_cap,
            attrs.min_count,
            kSubBinWords,
            g.nlkeys,
            kMaxDistinct,
            g.o_rows,
            g.o_nv,
            g.o_bins,
            g.o_inbox,
            g.o_reply,
            g.o_cnt,
            g.o_dist,
            g.o_list,
            g.o_work,
            g.work_bytes,
            static_cast<uint32_t>(idx_dram),
            g.spo,
            g.cnt_stride,
            g.o_merged,
            attrs.sample_stride};
    };
    const auto r0 = *attrs.grid.ranges().begin();
    const auto lo = device->worker_core_from_logical_core(r0.start_coord);
    const auto hi = device->worker_core_from_logical_core(r0.end_coord);
    std::vector<uint32_t> common = {
        0,
        args.indices.buffer()->address(),
        outputs[0].buffer()->address(),
        outputs[1].buffer()->address(),
        static_cast<uint32_t>(lo.x),
        static_cast<uint32_t>(lo.y),
        static_cast<uint32_t>(hi.x),
        static_cast<uint32_t>(hi.y)};
    for (const auto& c : cores) {
        const auto p = device->worker_core_from_logical_core(c);
        common.push_back(static_cast<uint32_t>(p.x | (p.y << 16)));
    }
    auto kernel = [&](const char* src, uint32_t role, tt::tt_metal::KernelDescriptor::ConfigDescriptor config) {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = std::string("ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/") + src;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = attrs.grid;
        k.compile_time_args = ct(role);
        k.config = std::move(config);
        k.common_runtime_args = common;
        for (uint32_t i = 0; i < cores.size(); ++i) {
            k.emplace_runtime_args(cores[i], {i});
        }
        return k;
    };
    desc.kernels.push_back(kernel("dataflow/sparse_sdpa_plan5_dm.cpp", 0, tt::tt_metal::ReaderConfigDescriptor{}));
    desc.kernels.push_back(kernel("dataflow/sparse_sdpa_plan5_dm.cpp", 1, tt::tt_metal::WriterConfigDescriptor{}));
    desc.kernels.push_back(kernel("compute/sparse_sdpa_plan5_compute.cpp", 2, tt::tt_metal::ComputeConfigDescriptor{}));
    return desc;
}

void SparseSDPAPlanOperation::ProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t&,
    const tensor_args_t& args,
    tensor_return_value_t& outputs,
    const std::optional<ttnn::MeshCoordinate>&) {
    for (const auto kernel : {kReader, kWriter}) {
        auto& common = tt::tt_metal::GetCommonRuntimeArgs(program, kernel);
        common[kCommonAddrs + 0] = args.indices.buffer()->address();
        common[kCommonAddrs + 1] = outputs[0].buffer()->address();
        common[kCommonAddrs + 2] = outputs[1].buffer()->address();
    }
}

std::vector<Tensor> sparse_sdpa_plan(
    const Tensor& indices,
    uint32_t kv_rows,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    uint32_t knee_pct,
    uint32_t owner_cap,
    uint32_t min_count,
    uint32_t sample_stride) {
    using Op = SparseSDPAPlanOperation;
    auto* device = indices.device();
    const auto full = device->compute_with_storage_grid_size();
    const auto grid = sub_core_grids.value_or(tt::tt_metal::CoreRangeSet(
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(full.x - 1, full.y - 1))));
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .kv_rows = kv_rows, .knee_pct = knee_pct, .owner_cap = owner_cap, .min_count = min_count,
            .sample_stride = sample_stride,
            .grid = grid},
        Op::tensor_args_t{.indices = indices});
}

}  // namespace ttnn::prim
