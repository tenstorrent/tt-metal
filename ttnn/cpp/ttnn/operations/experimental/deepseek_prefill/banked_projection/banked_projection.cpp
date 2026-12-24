// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "banked_projection.hpp"
#include "device/kernels/plan.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <algorithm>
#include <bit>
#include <climits>

namespace ttnn::experimental::prim {
using namespace tt::tt_metal;
using ::banked_projection::Plan;

struct ProjectionParams {
    uint32_t kt;
    DataType dtype;
};
struct ProjectionInputs {
    const Tensor& x;
    const Tensor& w;
};
struct ProjectionFactory {
    static ProgramDescriptor create_descriptor(
        const ProjectionParams&, const ProjectionInputs&, Tensor&, const std::optional<MeshCoordinate>&);
};

struct BankedProjectionDeviceOperation {
    using operation_attributes_t = ProjectionParams;
    using tensor_args_t = ProjectionInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<ProjectionFactory>;

    static void validate_on_program_cache_miss(const ProjectionParams& attrs, const ProjectionInputs& in) {
        using namespace ::banked_projection;
        const Plan p{attrs.kt};
        const auto& x = in.x;
        const auto& w = in.w;
        for (const auto* t : {&x, &w}) {
            TT_FATAL(
                t->storage_type() == StorageType::DEVICE && t->is_allocated() && t->device() == x.device(),
                "banked_projection requires allocated tensors on one device");
            const auto& tile = t->tensor_spec().tile();
            TT_FATAL(
                t->layout() == Layout::TILE && tile == Tile{} && !tile.get_transpose_within_face() &&
                    !tile.get_transpose_of_faces() && t->logical_shape() == t->padded_shape(),
                "banked_projection requires unpadded non-transposed 32x32 tiles");
        }
        auto* device = x.device();
        const auto grid = device->compute_with_storage_grid_size();
        TT_FATAL(
            device->arch() == tt::ARCH::BLACKHOLE && grid.x >= 11 && grid.y >= 10 &&
                device->dram_grid_size().x == banks,
            "banked_projection requires 8-bank Blackhole with 11x10 workers");
        TT_FATAL(
            attrs.dtype == DataType::BFLOAT16 || (!p.dense && attrs.dtype == DataType::BFLOAT8_B),
            "banked_projection output must be BF16 (WQ-B and Engram) or BF16/BFP8_B (WO-A)");
        TT_FATAL(
            (x.dtype() == DataType::BFLOAT16 || x.dtype() == DataType::BFLOAT8_B) &&
                x.logical_shape() == Shape({1, p.dense ? 1u : banks, mt * 32, p.kt * 32}) &&
                x.memory_config() == (p.dense ? ttnn::DRAM_MEMORY_CONFIG : ttnn::L1_MEMORY_CONFIG),
            "banked_projection expects BF16/BFP8_B [1,1,160,1280 or 6144] DRAM or [1,8,160,4096] L1");
        const uint32_t rows = p.kt * p.columns * 32;
        const CoreRangeSet dram({CoreRange({0, 0}, {banks - 1, 0})});
        const MemoryConfig expected(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::DRAM,
            ShardSpec(dram, {rows, 32}, ShardOrientation::ROW_MAJOR));
        TT_FATAL(
            w.dtype() == DataType::BFLOAT8_B && w.logical_shape() == Shape({rows, banks * 32}) &&
                w.memory_config() == expected,
            "banked_projection expects BFP8_B weight with eight [{},32] DRAM shards",
            rows);
    }

    static TensorSpec compute_output_specs(const ProjectionParams& attrs, const ProjectionInputs& in) {
        return TensorSpec(
            Shape({1, 1, 160, Plan{attrs.kt}.columns * ::banked_projection::banks * 32}),
            TensorLayout(attrs.dtype, PageConfig(Layout::TILE), in.x.memory_config()));
    }

    static Tensor create_output_tensors(const ProjectionParams& attrs, const ProjectionInputs& in) {
        return create_device_tensor(compute_output_specs(attrs, in), in.x.device());
    }
};

// Each bank broadcasts its input from the top left of a worker rectangle.
// Assign disjoint rows nearest the banks' preferred NoC 0 workers. WQ-B and Engram
// span the grid. The smaller WO-A rectangles fit on either side.
static std::vector<CoreRange> projection_rectangles(const Plan& p, const std::vector<CoreCoord>& anchors) {
    using namespace ::banked_projection;
    TT_FATAL(anchors.size() == banks, "banked_projection requires one anchor per bank");
    const uint32_t height = p.dense ? 1 : 2;
    const uint32_t width = p.lanes / height;
    std::vector<CoreRange> regions(banks, CoreRange({0, 0}));
    for (uint32_t side = 0; side < (p.dense ? 1u : 2u); ++side) {
        std::vector<uint32_t> ids;
        for (uint32_t b = 0; b < banks; ++b) {
            if (p.dense || (anchors[b].x >= 6) == side) {
                ids.push_back(b);
            }
        }
        std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return anchors[a].y < anchors[b].y; });
        // At most 45 choices (8 of 10 rows), or 5 per side (4 of 5 bands).
        int best_cost = INT_MAX;
        uint32_t best = 0;
        for (uint32_t mask = 0; mask < (1u << (10 / height)); ++mask) {
            if (static_cast<size_t>(std::popcount(mask)) != ids.size()) {
                continue;
            }
            int cost = 0;
            uint32_t rows = mask;
            for (auto b : ids) {
                const int center = (2 * std::countr_zero(rows) + 1) * height - 1;
                cost += std::abs(center - 2 * static_cast<int>(anchors[b].y));
                rows &= rows - 1;
            }
            if (cost < best_cost) {
                best_cost = cost;
                best = mask;
            }
        }
        TT_FATAL(best_cost < INT_MAX, "banked_projection cannot place bank rectangles");
        for (auto b : ids) {
            const uint32_t x = side ? 11 - width : 0;
            const uint32_t y = std::countr_zero(best) * height;
            regions[b] = CoreRange({x, y}, {x + width - 1, y + height - 1});
            best &= best - 1;
        }
    }
    return regions;
}

ProgramDescriptor ProjectionFactory::create_descriptor(
    const ProjectionParams& attrs, const ProjectionInputs& in, Tensor& out, const std::optional<MeshCoordinate>&) {
    using namespace ::banked_projection;
    const Plan p{attrs.kt};
    auto* device = in.x.device();
    const auto regions =
        projection_rectangles(p, device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0));
    const auto cores = CoreRangeSet(regions).merge_ranges();
    ProgramDescriptor desc;
    auto cb = [&](uint8_t id, uint32_t count, tt::DataFormat format) {
        const auto page = tt::tile_size(format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = count * page,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = id, .data_format = format, .page_size = page}}}});
    };
    cb(input,
       p.depth * mt * p.block,
       in.x.dtype() == DataType::BFLOAT16 ? tt::DataFormat::Float16_b : tt::DataFormat::Bfp8_b);
    cb(weight, p.depth * p.block * p.pitch, tt::DataFormat::Bfp8_b);
    cb(partial, mt * p.pitch, tt::DataFormat::Float32);
    cb(output, mt * p.pitch, out.dtype() == DataType::BFLOAT16 ? tt::DataFormat::Float16_b : tt::DataFormat::Bfp8_b);
    for (uint32_t id : {ready, valid}) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }

    const std::string dir = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/banked_projection/device/kernels/";
    KernelDescriptor reader, writer, compute;
    for (auto* kd : {&reader, &writer, &compute}) {
        kd->source_type = KernelDescriptor::SourceType::FILE_PATH;
        kd->core_ranges = cores;
        kd->compile_time_args = {p.kt};
    }
    reader.kernel_source = dir + "reader.cpp";
    reader.config = ReaderConfigDescriptor{};
    TensorAccessorArgs(in.x.mesh_tensor()).append_to(reader.compile_time_args);
    reader.emplace_common_runtime_args({in.x.mesh_tensor(), in.w.mesh_tensor()});
    writer.kernel_source = dir + "writer.cpp";
    writer.config = WriterConfigDescriptor{};
    TensorAccessorArgs(out.mesh_tensor()).append_to(writer.compile_time_args);
    writer.emplace_common_runtime_args({out.mesh_tensor()});
    compute.kernel_source = dir + "compute.cpp";
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    modes[partial] = UnpackToDestMode::UnpackToDestFp32;
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi2,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = p.dense,
        .unpack_to_dest_mode = std::move(modes),
        .math_approx_mode = false};

    for (uint32_t b = 0; b < banks; ++b) {
        const auto& region = regions[b];
        const auto lo = device->worker_core_from_logical_core(region.start_coord);
        const auto hi = device->worker_core_from_logical_core(region.end_coord);
        uint32_t col = 0;
        for (uint32_t lane = 0; lane < p.lanes; ++lane) {
            const auto width = p.width(lane);
            const CoreCoord core{
                region.start_coord.x + lane % region.grid_size().x, region.start_coord.y + lane / region.grid_size().x};
            reader.emplace_runtime_args(core, {b, col, width, lo.x, lo.y, hi.x, hi.y});
            writer.emplace_runtime_args(core, {b * p.columns + col, width});
            compute.emplace_runtime_args(core, {width});
            col += width;
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}
}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::deepseek_prefill::banked_projection {
Tensor banked_projection(const Tensor& x, const Tensor& weight, tt::tt_metal::DataType dtype) {
    using Op = ttnn::experimental::prim::BankedProjectionDeviceOperation;
    const auto& shape = x.logical_shape();
    const uint32_t kt = shape == Shape({1, 1, 160, 6144}) ? 192u : (shape == Shape({1, 1, 160, 1280}) ? 40u : 128u);
    return device_operation::launch<Op>(Op::operation_attributes_t{kt, dtype}, Op::tensor_args_t{x, weight});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::banked_projection
