// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_plan_program_factory.hpp"

#include <algorithm>
#include <string>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/sparse_kv_dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Circular buffers (L1 buffers of every plan core), passed to the kernels as named compile-time args cb_*.
enum PlanCb : uint32_t {
    kPlanTableImage = 0,   // this core's bitmap image (a header's room, then the whole bitmap)
    kPlanIdx = 1,          // this core's indices, rewritten in place
    kPlanDirtyChunks = 2,  // one flag byte per chunk this core touched
    kPlanDirtyMaps = 3,    // the PlanDirtyMap arrays
    kPlanScratch = 4,      // as a reducer: the chunk copies the other cores pushed
    kPlanPartials = 5,     // [range][owner]: the owner's needed rows in the range
    kPlanMisc = 6,         // single words shared by the workers (kPlanMisc* in sparse_kv_plan_constants.hpp)
    kPlanBuckets = 7,      // step 1's buckets, then step 2's copy lists
    kPlanWordRanks = 8,    // [word]: the owner's needed rows before the word, within its range
};

constexpr uint32_t kCbAlignBytes = 64;  // CB sizes are rounded up to whole 64 B
// Kernel handles: create_descriptor pushes the kernels in this order.
constexpr tt::tt_metal::KernelHandle kPlanKernel = 0;    // BRISC
constexpr tt::tt_metal::KernelHandle kHelperKernel = 1;  // NCRISC, the same kernel and runtime args
PlanSplitSource split_source(const SparseKvPlanParams& attrs, const SparseKvPlanInputs& args) {
    if (args.chunk_start_tensor.has_value()) {
        return kPlanSplitTensor;
    }
    return attrs.chunk_start.has_value() ? kPlanSplitValue : kPlanNoSplit;
}

tt::tt_metal::KernelDescriptor plan_kernel(
    const char* source,
    const tt::tt_metal::CoreRangeSet& cores,
    std::vector<uint32_t> compile_args,
    tt::tt_metal::KernelDescriptor::ConfigDescriptor config) {
    constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/plan/device/kernels/";
    tt::tt_metal::KernelDescriptor kernel;
    kernel.kernel_source = std::string(kKernelDir) + source;
    kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    kernel.core_ranges = cores;
    kernel.compile_time_args = std::move(compile_args);
    kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
    kernel.config = std::move(config);
    return kernel;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

tt::tt_metal::ProgramDescriptor SparseKvPlanProgramFactory::create_descriptor(
    const SparseKvPlanParams& attrs, const SparseKvPlanInputs& args, std::vector<Tensor>& outputs) {
    const auto& indices = args.indices;
    auto* idx_buf = indices.buffer();
    auto* table_buf = outputs[0].buffer();
    // (table_only: no compact indices or rank table; the kernels never touch these stand-ins)
    auto* compact_buf = attrs.table_only ? table_buf : outputs[1].buffer();
    auto* rank_buf = attrs.table_only ? table_buf : outputs[2].buffer();
    const auto layout = PlanTableLayout::make(attrs.max_rows, attrs.stripe_chunk);
    const uint32_t rows = indices.padded_shape()[2];
    const uint32_t topk = indices.padded_shape()[3];
    auto* device = indices.device();
    const uint32_t num_devices = device->shape().mesh_size();  // every chip owns a share of the cache

    // The whole worker grid, one multicast rectangle.
    const auto grid = device->compute_with_storage_grid_size();
    const std::vector<tt::tt_metal::CoreCoord> core_list =
        tt::tt_metal::grid_to_cores(plan_cores(device), grid.x, grid.y, true);
    const uint32_t cores = core_list.size();
    const tt::tt_metal::CoreRangeSet all_cores(
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(grid.x - 1, grid.y - 1)));
    const uint32_t total_idx = rows * topk;
    const uint32_t per_core = tt::round_up(tt::div_up(total_idx, cores), kPlanIdxAlign);
    const uint32_t chunks = layout.bitmap_words / kPlanChunkWords;
    const uint32_t max_chunks = tt::div_up(chunks, cores);  // reduce chunks per core
    const uint32_t array_words = plan_dirty_array_words(cores);
    const uint32_t slot_bytes = inbox_slot_bytes(attrs.max_rows, attrs.stripe_chunk, num_devices);
    // A bucket holds one worker's share of a core's indices (+1 for rounding), padded to whole 64 B.
    const uint32_t bucket_cap = plan_pad_words(tt::div_up(per_core, kPlanWorkers) + 1);
    const uint32_t range_blocks = plan_range_blocks(num_devices);
    const uint32_t max_ranges = tt::div_up(layout.num_blocks, range_blocks);

    tt::tt_metal::ProgramDescriptor desc;
    auto add_cb = [&](uint32_t id, uint32_t bytes) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id),
                .data_format = tt::DataFormat::RawUInt32,
                .page_size = bytes}}},
        });
    };
    add_cb(kPlanTableImage, tt::round_up(layout.image_words * sizeof(uint32_t), kCbAlignBytes));
    add_cb(kPlanIdx, per_core * sizeof(uint32_t));
    add_cb(kPlanDirtyChunks, tt::round_up(chunks, kCbAlignBytes));  // one byte per chunk
    add_cb(kPlanDirtyMaps, kPlanNumDirtyMaps * array_words * sizeof(uint32_t));
    // Every core's copy of every reduce chunk this core owns, worst case; core o builds owner o's slot in it after.
    add_cb(kPlanScratch, std::max<uint32_t>(max_chunks * cores * kPlanChunkWords * sizeof(uint32_t), slot_bytes));
    add_cb(kPlanPartials, tt::round_up(max_ranges * plan_owner_stride(num_devices) * sizeof(uint32_t), kCbAlignBytes));
    add_cb(kPlanMisc, plan_misc_words(max_chunks) * sizeof(uint32_t));
    // Step 1's buckets (kPlanWorkers x kPlanWorkers of bucket_cap words), then step 2's copy lists: uint16 core ids,
    // one list of `cores` per reduce chunk; then the core's rank pages and page 0, staged (sparse_kv_plan.cpp).
    const uint32_t bucket_words = kPlanWorkers * kPlanWorkers * bucket_cap;
    const uint32_t list_words = tt::div_up(max_chunks * cores * sizeof(uint16_t), sizeof(uint32_t));
    const uint32_t rank_words = (tt::div_up(layout.num_blocks, cores) + 1) * rank_table_page_words(attrs.stripe_chunk);
    add_cb(kPlanBuckets, std::max({bucket_words, list_words, rank_words}) * sizeof(uint32_t));
    add_cb(kPlanWordRanks, tt::round_up(layout.bitmap_words * sizeof(uint16_t), kCbAlignBytes));
    for (uint32_t i = 0; i < kPlanNumSems; ++i) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = i, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }

    std::vector<uint32_t> ct;
    tt::tt_metal::TensorAccessorArgs(idx_buf).append_to(ct);
    tt::tt_metal::TensorAccessorArgs(table_buf).append_to(ct);
    tt::tt_metal::TensorAccessorArgs(compact_buf).append_to(ct);
    auto* start_buf = args.chunk_start_tensor.has_value() ? args.chunk_start_tensor->buffer() : nullptr;
    if (start_buf != nullptr) {
        tt::tt_metal::TensorAccessorArgs(start_buf).append_to(ct);
    }
    tt::tt_metal::TensorAccessorArgs(rank_buf).append_to(ct);

    auto kernel = plan_kernel(
        "sparse_kv_plan.cpp",
        all_cores,
        std::move(ct),
        tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default});

    auto trisc = plan_kernel("sparse_kv_plan_trisc.cpp", all_cores, {}, tt::tt_metal::ComputeConfigDescriptor{});
    for (uint32_t core_index = 0; core_index < cores; ++core_index) {
        const auto core = core_list[core_index];
        const auto noc_core = device->worker_core_from_logical_core(core);
        kernel.common_runtime_args.push_back(noc_core.x);
        kernel.common_runtime_args.push_back(noc_core.y);

        const uint32_t first_index = std::min(total_idx, core_index * per_core);
        const uint32_t index_count = std::min(per_core, total_idx - first_index);
        tt::tt_metal::KernelDescriptor::RTArgList runtime_args;
        runtime_args.push_back(index_count);
        runtime_args.push_back(core_index);
        trisc.emplace_runtime_args(core, runtime_args);

        runtime_args.push_back(idx_buf);
        runtime_args.push_back(table_buf);
        runtime_args.push_back(compact_buf);
        runtime_args.push_back(first_index);
        runtime_args.push_back(rank_buf);
        if (start_buf != nullptr) {
            runtime_args.push_back(start_buf);
        } else if (attrs.chunk_start.has_value()) {
            runtime_args.push_back(*attrs.chunk_start);
        }
        kernel.emplace_runtime_args(core, runtime_args);
    }
    const tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs geometry = {
        {"num_devices", num_devices},
        {"stripe_chunk", attrs.stripe_chunk},
        {"cores", cores},
        {"total_chunks", chunks},
        {"bitmap_words", layout.bitmap_words},
        {"bucket_cap", bucket_cap},
        {"range_blocks", range_blocks},
        {"rank_page_words", rank_table_page_words(attrs.stripe_chunk)},
        {"active_from", attrs.active_from},
        {"table_only", attrs.table_only},
        {"cb_table_image", kPlanTableImage},
        {"cb_idx", kPlanIdx},
        {"cb_dirty_chunks", kPlanDirtyChunks},
        {"cb_dirty_maps", kPlanDirtyMaps},
        {"cb_scratch", kPlanScratch},
        {"cb_partials", kPlanPartials},
        {"cb_misc", kPlanMisc},
        {"cb_buckets", kPlanBuckets},
        {"cb_word_ranks", kPlanWordRanks}};
    trisc.named_compile_time_args = geometry;
    kernel.named_compile_time_args = geometry;
    kernel.named_compile_time_args.emplace_back("slot_bytes", slot_bytes);
    kernel.named_compile_time_args.emplace_back("split_source", static_cast<uint32_t>(split_source(attrs, args)));
    kernel.named_compile_time_args.emplace_back("topk", topk);
    auto helper = kernel;
    kernel.named_compile_time_args.emplace_back("is_helper", false);
    helper.named_compile_time_args.emplace_back("is_helper", true);
    helper.config = tt::tt_metal::DataMovementConfigDescriptor{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .noc = tt::tt_metal::NOC::RISCV_1_default};
    desc.kernels.push_back(std::move(kernel));
    desc.kernels.push_back(std::move(helper));
    desc.kernels.push_back(std::move(trisc));
    return desc;
}

void SparseKvPlanProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SparseKvPlanParams& attrs,
    const SparseKvPlanInputs& args,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    auto* device = args.indices.device();
    const auto grid = device->compute_with_storage_grid_size();
    const auto core_list = tt::tt_metal::grid_to_cores(plan_cores(device), grid.x, grid.y, true);
    const auto source = split_source(attrs, args);
    const uint32_t split =
        source == kPlanSplitTensor ? args.chunk_start_tensor->buffer()->address() : attrs.chunk_start.value_or(0);
    for (const auto kernel : {kPlanKernel, kHelperKernel}) {
        for (const auto& core : core_list) {
            auto& rt = tt::tt_metal::GetRuntimeArgs(program, kernel, core);
            rt[PlanRuntimeArgs::indices] = args.indices.buffer()->address();
            rt[PlanRuntimeArgs::table] = outputs[0].buffer()->address();
            rt[PlanRuntimeArgs::compact] = outputs[attrs.table_only ? 0 : 1].buffer()->address();
            if (source != kPlanNoSplit) {
                rt[PlanRuntimeArgs::chunk_start] = split;
            }
            rt[PlanRuntimeArgs::rank_table] = outputs[attrs.table_only ? 0 : 2].buffer()->address();
        }
    }
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
