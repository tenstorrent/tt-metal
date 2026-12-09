// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include <algorithm>
#include <array>
#include <type_traits>
#include <sstream>
#include <ranges>
#include <optional>

#include <tt-metalium/mesh/allocator.hpp>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

#include "ttnn/operations/experimental/ccl/composite_common.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_minimal_async_op_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_line_program_factory.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/sharding_addrgen_helper.hpp"
#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"

#include "ttnn/operations/ccl/common/uops/command_lowering.hpp"

#include "ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

// Import types from the new pattern
using ttnn::experimental::prim::ReduceScatterDescriptorArtifacts;

namespace ttnn {

namespace operations::experimental::ccl::detail {

std::unordered_map<std::string, uint32_t> get_ring_reader_named_compile_args(
    const uint32_t ring_index,
    const uint32_t ring_size,
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t intermediate_2_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t output_tensor_num_pages,
    const uint32_t input_batch_num_pages,
    const uint32_t output_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const bool fuse_op,
    const uint32_t normalized_dim) {
    if (normalized_dim == 0) {
        return {
            {"my_chip_id", ring_index},
            {"ring_size", ring_size},
            {"cb_input_id", input_cb_index},
            {"cb_interm_id", intermediate_cb_index},
            {"cb_reader_output_id", reader_output_cb_index},
            {"tile_granularity", tile_granularity},
            {"page_size", page_size},
            {"output_num_pages", output_tensor_num_pages},
            {"batch_num_pages", input_batch_num_pages},
            {"slice_B", slice_B},
        };
    }
    return {
        {"my_chip_id", ring_index},
        {"ring_size", ring_size},
        {"cb_input_id", input_cb_index},
        {"cb_interm_id", intermediate_cb_index},
        {"cb_interm2_id", intermediate_2_cb_index},
        {"cb_reader_output_id", reader_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
        {"input_batch_num_pages", input_batch_num_pages},
        {"output_batch_num_pages", output_batch_num_pages},
        {"input_channel_num_pages", input_channel_num_pages},
        {"output_channel_num_pages", output_channel_num_pages},
        {"input_tensor_B", input_tensor_B},
        {"input_tensor_Wt", input_tensor_Wt},
        {"slice_C", slice_C},
        {"slice_Ht", slice_Ht},
        {"slice_Wt", slice_Wt},
        {"fuse_op", fuse_op},
        {"dim", normalized_dim},
    };
}

std::unordered_map<std::string, uint32_t> get_ring_writer_named_compile_args(
    const uint32_t ring_index,
    const uint32_t ring_size,
    const uint32_t compute_output_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t num_tiles_to_write_per_packet,
    const uint32_t output_tensor_num_pages,
    const uint32_t output_batch_num_pages,
    const uint32_t input_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const uint32_t normalized_dim,
    const bool fuse_op) {
    if (normalized_dim == 0) {
        return {
            {"my_chip_id", ring_index},
            {"ring_size", ring_size},
            {"cb_compute_output_id", compute_output_cb_index},
            {"cb_reader_output_id", reader_output_cb_index},
            {"tile_granularity", tile_granularity},
            {"page_size", page_size},
            {"num_tiles_to_write_per_packet", num_tiles_to_write_per_packet},
            {"output_num_pages", output_tensor_num_pages},
            {"batch_num_pages", input_batch_num_pages},
            {"slice_B", slice_B},
        };
    }
    return {
        {"my_chip_id", ring_index},
        {"ring_size", ring_size},
        {"cb_compute_output_id", compute_output_cb_index},
        {"cb_reader_output_id", reader_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
        {"num_tiles_to_write_per_packet", num_tiles_to_write_per_packet},
        {"output_batch_num_pages", output_batch_num_pages},
        // Batch stride of the tiled (input-shaped) intermediate; the writer needs it to give each
        // batch its own staging region on that layout, as the chunk-paged one already does.
        {"input_batch_num_pages", input_batch_num_pages},
        {"input_channel_num_pages", input_channel_num_pages},
        {"output_channel_num_pages", output_channel_num_pages},
        {"input_tensor_B", input_tensor_B},
        {"input_tensor_Wt", input_tensor_Wt},
        {"slice_C", slice_C},
        {"slice_Ht", slice_Ht},
        {"slice_Wt", slice_Wt},
        {"dim", normalized_dim},
        {"fuse_op", fuse_op},
    };
}

std::unordered_map<std::string, uint32_t> get_ring_compute_named_compile_args(
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t intermediate_2_cb_index,
    const uint32_t compute_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t ring_size,
    const uint32_t input_tensor_B,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t normalized_dim,
    const bool fuse_op) {
    if (normalized_dim == 0) {
        return {
            {"cb_input_id", input_cb_index},
            {"cb_interm_id", intermediate_cb_index},
            {"cb_compute_output_id", compute_output_cb_index},
            {"tile_granularity", tile_granularity},
            {"ring_size", ring_size},
            {"slice_B", slice_B},
        };
    }
    return {
        {"cb_input_id", input_cb_index},
        {"cb_interm_id", intermediate_cb_index},
        {"cb_interm2_id", intermediate_2_cb_index},
        {"cb_compute_output_id", compute_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"ring_size", ring_size},
        {"input_tensor_B", input_tensor_B},
        {"slice_C", slice_C},
        {"fuse_op", fuse_op},
    };
}

std::vector<uint32_t> get_line_reader_compile_args(
    const uint32_t ring_index,
    const uint32_t ring_size,
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t input_tensor_num_pages,
    const uint32_t output_tensor_num_pages,
    const uint32_t input_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_batch_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const bool fuse_op,
    const uint32_t sync_with_other_direction,
    const uint32_t normalized_dim,
    const bool runtime_rows) {
    if (normalized_dim == 0) {
        return {
            ring_index,                // my_chip_id
            ring_size,                 // ring_size
            input_cb_index,            // cb_input_id
            intermediate_cb_index,     // cb_intermediate_id
            reader_output_cb_index,    // cb_reader_output_id
            tile_granularity,          // tile_granularity
            page_size,                 // page_size
            input_tensor_num_pages,    // input_num_pages
            output_tensor_num_pages,   // output_num_pages
            input_batch_num_pages,     // batch_num_pages
            slice_B,                   // slice_B
            sync_with_other_direction  // sync_with_other_direction
        };
    }
    return {
        ring_index,                 // my_chip_id
        ring_size,                  // ring_size
        input_cb_index,             // cb_input_id
        intermediate_cb_index,      // cb_intermediate_id
        reader_output_cb_index,     // cb_reader_output_id
        tile_granularity,           // tile_granularity
        page_size,                  // page_size
        input_tensor_num_pages,     // input_num_pages
        input_batch_num_pages,      // input_batch_num_pages
        input_channel_num_pages,    // input_channel_num_pages
        output_batch_num_pages,     // output_batch_num_pages
        output_channel_num_pages,   // output_channel_num_pages
        input_tensor_B,             // input_tensor_B
        input_tensor_Wt,            //         input_tensor_Wt
        slice_C,                    // slice_C
        slice_Ht,                   // slice_Ht
        slice_Wt,                   // slice_Wt
        fuse_op,                    //         fuse_op
        sync_with_other_direction,  // sync_with_other_direction
        normalized_dim,             // dim
        runtime_rows,               // runtime_rows
    };
}

std::vector<uint32_t> get_line_writer_compile_args(
    const uint32_t ring_size,
    const uint32_t compute_output_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t tiles_to_write_per_packet,
    const uint32_t input_tensor_num_pages,
    const uint32_t output_tensor_num_pages,
    const uint32_t input_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_batch_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const uint32_t normalized_dim,
    const uint32_t sync_with_other_direction) {
    if (normalized_dim == 0) {
        return {
            ring_size,                  // ring_size
            compute_output_cb_index,    // cb_compute_output_id
            reader_output_cb_index,     // cb_reader_output_id
            tile_granularity,           // tile_granularity
            page_size,                  // page_size
            tiles_to_write_per_packet,  // contig_pages_advanced
            input_tensor_num_pages,     // input_num_pages
            output_tensor_num_pages,    // output_num_pages
            input_batch_num_pages,      // batch_num_pages
            slice_B,                    // slice_B
            sync_with_other_direction,  // sync_with_other_direction
        };
    }
    return {
        ring_size,                  // ring_size
        compute_output_cb_index,    // cb_compute_output_id
        reader_output_cb_index,     // cb_reader_output_id
        tile_granularity,           // tile_granularity
        page_size,                  // page_size
        tiles_to_write_per_packet,  //         contig_pages_advanced
        input_tensor_num_pages,     // input_num_pages
        input_batch_num_pages,      // input_batch_num_pages
        input_channel_num_pages,    // input_channel_num_pages
        output_batch_num_pages,     // output_batch_num_pages
        output_channel_num_pages,   // output_channel_num_pages
        input_tensor_B,             //         input_tensor_b
        input_tensor_Wt,            // input_tensor_Wt
        slice_C,                    // slice_C
        slice_Ht,                   // slice_Ht
        slice_Wt,                   //         slice_Wt
        normalized_dim,             // dim
        sync_with_other_direction   // sync_with_other_direction
    };
}

std::vector<uint32_t> get_line_reduce_compile_args(
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t compute_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t input_tensor_B,
    const uint32_t slice_B,
    const uint32_t slice_C,
    const uint32_t normalized_dim,
    const uint32_t slice_Wt,
    const bool runtime_rows) {
    if (normalized_dim == 0) {
        return {input_cb_index, intermediate_cb_index, compute_output_cb_index, tile_granularity, slice_B};
    }
    return {
        input_cb_index,
        intermediate_cb_index,
        compute_output_cb_index,
        tile_granularity,
        input_tensor_B,
        slice_C,
        slice_Wt,
        runtime_rows};
}

}  // namespace operations::experimental::ccl::detail

using namespace ccl;
using ttnn::experimental::ccl::append_fabric_mux_connection_ct_args;
using ttnn::experimental::ccl::append_fabric_mux_connection_rt_args;

namespace {

void add_cb(
    tt::tt_metal::ProgramDescriptor& desc,
    const tt::tt_metal::CoreRangeSet& cores,
    const tt::tt_metal::CircularBufferConfig& config) {
    tt::tt_metal::CBDescriptor::FormatDescriptors format_descriptors;
    const auto& data_formats = config.data_formats();
    const auto& page_sizes = config.page_sizes();
    for (uint8_t buffer_index : config.local_buffer_indices()) {
        format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
            .buffer_index = buffer_index,
            .data_format = data_formats.at(buffer_index).value(),
            .page_size = page_sizes.at(buffer_index).value(),
        });
    }
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = config.total_size(),
        .core_ranges = cores,
        .format_descriptors = std::move(format_descriptors),
    });
}

uint32_t add_semaphore(
    tt::tt_metal::ProgramDescriptor& desc, const tt::tt_metal::CoreRangeSet& cores, uint32_t initial_value) {
    return ttnn::experimental::ccl::add_semaphore_descriptor(desc, cores.merge_ranges(), initial_value);
}

template <typename Config>
tt::tt_metal::KernelHandle add_kernel(
    tt::tt_metal::ProgramDescriptor& desc,
    const std::string& kernel_path,
    const tt::tt_metal::CoreRangeSet& cores,
    const Config& config) {
    tt::tt_metal::KernelDescriptor kernel;
    kernel.kernel_source = kernel_path;
    kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    kernel.core_ranges = cores;
    kernel.compile_time_args = config.compile_args;
    kernel.defines.reserve(config.defines.size());
    for (const auto& [name, value] : config.defines) {
        kernel.defines.emplace_back(name, value);
    }
    kernel.named_compile_time_args.reserve(config.named_compile_args.size());
    for (const auto& [name, value] : config.named_compile_args) {
        kernel.named_compile_time_args.emplace_back(name, value);
    }
    kernel.compiler_include_paths = config.compiler_include_paths;
    if constexpr (std::is_same_v<std::decay_t<Config>, tt::tt_metal::ComputeConfig>) {
        kernel.opt_level = config.opt_level;
        kernel.config = tt::tt_metal::ComputeConfigDescriptor{
            .math_fidelity = config.math_fidelity,
            .fp32_dest_acc_en = config.fp32_dest_acc_en,
            .dst_full_sync_en = config.dst_full_sync_en,
            .unpack_to_dest_mode = config.unpack_to_dest_mode,
            .bfp8_pack_precise = config.bfp8_pack_precise,
            .math_approx_mode = config.math_approx_mode,
            .enable_trisc2_rvv = config.enable_trisc2_rvv,
        };
    } else if constexpr (std::is_base_of_v<tt::tt_metal::DataMovementConfig, std::decay_t<Config>>) {
        kernel.opt_level = config.opt_level;
        if constexpr (std::is_same_v<std::decay_t<Config>, tt::tt_metal::ReaderDataMovementConfig>) {
            kernel.config = tt::tt_metal::ReaderConfigDescriptor{};
        } else if constexpr (std::is_same_v<std::decay_t<Config>, tt::tt_metal::WriterDataMovementConfig>) {
            kernel.config = tt::tt_metal::WriterConfigDescriptor{};
        } else {
            kernel.config = tt::tt_metal::DataMovementConfigDescriptor{
                .processor = config.processor,
                .noc = config.noc,
                .noc_mode = config.noc_mode,
            };
        }
    }
    const tt::tt_metal::KernelHandle kernel_id = static_cast<tt::tt_metal::KernelHandle>(desc.kernels.size());
    desc.kernels.push_back(std::move(kernel));
    return kernel_id;
}

void set_runtime_args(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::KernelHandle kernel_id,
    const tt::tt_metal::CoreCoord& core,
    const std::vector<uint32_t>& runtime_args) {
    tt::tt_metal::KernelDescriptor::RTArgList args;
    args.append(runtime_args);
    desc.kernels[kernel_id].emplace_runtime_args(core, args);
}

tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs sorted_named_args(
    const std::unordered_map<std::string, uint32_t>& named_args) {
    // Sorted so the descriptor (and with it the program hash) does not depend on unordered_map iteration order.
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs sorted(named_args.begin(), named_args.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

// Values of the ReduceScatterCommonArgs::barrier..ack slots. The line kernels take no semaphore_1 / ack, so those
// slots stay 0 on Linear.
std::array<uint32_t, 4> reduce_scatter_semaphore_args(
    bool is_ring,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    using Args = ttnn::ccl::ReduceScatterCommonArgs;
    static_assert(
        Args::semaphore_0 == Args::barrier + 1 && Args::semaphore_1 == Args::barrier + 2 &&
        Args::ack == Args::barrier + 3 && Args::input_Ht == Args::ack + 1 &&
        Args::intermediate_half_pages == Args::ack + 2 && Args::count == Args::barrier + 6);
    return {
        barrier_semaphore.has_value() ? static_cast<uint32_t>(barrier_semaphore->address()) : 0u,
        static_cast<uint32_t>(semaphore.at(0).address()),
        is_ring ? static_cast<uint32_t>(semaphore.at(1).address()) : 0u,
        is_ring ? static_cast<uint32_t>(semaphore.at(2).address()) : 0u,
    };
}

// The input's rows in tiles.
uint32_t input_Ht(const Tensor& input) {
    const auto& shape = input.padded_shape();
    const uint32_t rows = shape.rank() >= 2 ? shape[-2] : 1u;
    return input.layout() == tt::tt_metal::Layout::TILE ? rows / tt::constants::TILE_HEIGHT : rows;
}

// Common runtime args of the reduce-scatter kernels, in ReduceScatterCommonArgs order: input, intermediate, output,
// penult (0 when absent), the semaphore slots, then input_Ht and half the intermediate's pages (line kernels only).
void append_reduce_scatter_common_args(
    tt::tt_metal::KernelDescriptor::RTArgList& common_args,
    bool is_ring,
    const std::optional<GlobalSemaphore>& barrier,
    const std::vector<GlobalSemaphore>& semaphores,
    const Tensor& input,
    const Tensor& intermediate,
    const Tensor& output,
    const std::optional<Tensor>& penult) {
    TT_FATAL(input.is_allocated(), "reduce_scatter input buffer is null");
    TT_FATAL(intermediate.is_allocated(), "reduce_scatter intermediate buffer is null");
    TT_FATAL(output.is_allocated(), "reduce_scatter output buffer is null");
    common_args.push_back(input.buffer());
    common_args.push_back(intermediate.buffer());
    common_args.push_back(output.buffer());
    if (penult.has_value()) {
        TT_FATAL(penult->is_allocated(), "reduce_scatter penult intermediate buffer is null");
        common_args.push_back(penult->buffer());
    } else {
        common_args.push_back(0u);
    }
    for (const uint32_t semaphore_arg : reduce_scatter_semaphore_args(is_ring, barrier, semaphores)) {
        // Semaphore addresses are not tensor addresses, so they cannot be bindings.
        common_args.push_back(
            semaphore_arg);  // smuggled-rta-ok: GlobalSemaphore address, workload-scoped or re-applied
    }
    common_args.push_back(input_Ht(input));
    common_args.push_back(static_cast<uint32_t>(intermediate.mesh_buffer().num_pages() / 2));
}

// Cache-hit counterpart of append_reduce_scatter_common_args: re-writes every ReduceScatterCommonArgs slot of the
// reader and writer by role. The caller-owned semaphores are not in the program hash, so their slots are stale on a
// hit. The tensor slots are re-written too: the adapter's bindings map each Buffer* to its first tensor, so a buffer
// filling two roles on the miss (e.g. input as the persistent intermediate) binds both slots to one tensor on a hit.
void apply_reduce_scatter_common_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    bool is_ring,
    const std::optional<GlobalSemaphore>& barrier,
    const std::vector<GlobalSemaphore>& semaphores,
    const Tensor& input,
    const Tensor& intermediate,
    const Tensor& output,
    const std::optional<Tensor>& penult) {
    using Args = ttnn::ccl::ReduceScatterCommonArgs;
    std::array<uint32_t, Args::count> values{};
    values[Args::input] = input.mesh_buffer().address();
    values[Args::intermediate] = intermediate.mesh_buffer().address();
    values[Args::output] = output.mesh_buffer().address();
    values[Args::penult] = penult.has_value() ? penult->mesh_buffer().address() : 0u;
    const auto semaphore_args = reduce_scatter_semaphore_args(is_ring, barrier, semaphores);
    std::copy(semaphore_args.begin(), semaphore_args.end(), values.begin() + Args::barrier);
    values[Args::input_Ht] = input_Ht(input);
    values[Args::intermediate_half_pages] = static_cast<uint32_t>(intermediate.mesh_buffer().num_pages() / 2);
    for (const size_t kernel_index :
         {artifacts.reader_kernel_index, artifacts.writer_kernel_index, artifacts.reduce_kernel_index}) {
        if (kernel_index == ReduceScatterDescriptorArtifacts::no_kernel) {
            continue;
        }
        auto& common_args = tt::tt_metal::GetCommonRuntimeArgs(program, kernel_index);
        TT_FATAL(
            common_args.size() == Args::count,
            "reduce_scatter kernel {} has {} common runtime args, expected {}",
            kernel_index,
            common_args.size(),
            static_cast<uint32_t>(Args::count));
        std::copy(values.begin(), values.end(), common_args.data());
    }
}

}  // namespace

ReduceScatterDescriptorArtifacts build_ring_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    const uint32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::experimental::prim::RingReduceScatterL1Stream>& l1_stream = std::nullopt) {
    auto* mesh_device = input_tensor.device();
    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;

    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    TT_FATAL(ring_size % 2 == 0, "reduce_scatter_minimal_async ring implementation doesn't support odd ring size");

    bool fuse_op = fused_op_signaler.has_value();
    // Fused with a batched producer, the ring kernels make one traversal per batch so each batch's
    // reduce-scatter overlaps the matmul producing the next; every worker then has to hold a share of
    // every batch, which the page-major split gives and the unit-major split does not.

    // op hyperparams
    // Get worker cores
    // 2 senders per direction (2: forward, backward) per link (num_links)
    // Each sender is reader + compute + writer
    uint32_t num_directions_per_link = 2;
    uint32_t num_mux_cores_per_direction_per_link = 1;
    uint64_t input_data_size_bytes = input_tensor.mesh_buffer().device_local_size();
    uint32_t num_workers_per_direction =
        num_workers_per_direction_opt.value_or(ttnn::experimental::ccl::reduce_scatter_default_workers(
            *mesh_device,
            sub_device_id,
            topology,
            input_data_size_bytes,
            num_links,
            ring_size,
            num_directions_per_link,
            num_mux_cores_per_direction_per_link,
            core_grid_offset));
    if (num_workers_per_direction == 1) {
        num_mux_cores_per_direction_per_link = 0;
    }
    uint32_t num_buffers_full_size_channels = num_buffers_per_channel.value_or(1);
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);

    uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);

    // Get OP Config, topology config
    uint32_t page_size = input_tensor.mesh_buffer().page_size();
    auto [unicast_forward_args, unicast_backward_args] = ccl::get_forward_backward_line_unicast_configuration(
        sender_device_coord, forward_coord, backward_coord, mesh_device);
    auto [mcast_forward_args, mcast_backward_args] = ccl::get_forward_backward_line_mcast_configuration(
        sender_device_coord, forward_coord, backward_coord, ring_size - 1, ring_size - 1, mesh_device);

    const auto [all_core_range, all_cores] =
        choose_worker_cores(num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset);

    const auto mux_connection_valid = [&backward_coord, &forward_coord](const uint32_t dir) {
        return (!dir && backward_coord.has_value()) || (dir && forward_coord.has_value());
    };

    std::vector<CoreRange> sender_worker_core_ranges;
    sender_worker_core_ranges.reserve(num_links * num_directions_per_link * num_workers_per_direction);
    std::vector<CoreRange> mux_core_ranges;
    mux_core_ranges.reserve(num_links * num_directions_per_link);
    if (num_mux_cores_per_direction_per_link) {
        uint32_t core_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                const auto& mux_core = all_cores[core_id++];
                if (mux_connection_valid(dir)) {
                    mux_core_ranges.emplace_back(mux_core);
                }
                for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                    const auto& worker_core = all_cores[core_id++];
                    sender_worker_core_ranges.emplace_back(worker_core);
                }
            }
        }
    } else {
        uint32_t core_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                    const auto& worker_core = all_cores[core_id++];
                    sender_worker_core_ranges.emplace_back(worker_core);
                }
            }
        }
    }

    CoreRangeSet sender_worker_core_range_set = CoreRangeSet(sender_worker_core_ranges);
    CoreRangeSet mux_core_range_set = CoreRangeSet(mux_core_ranges);

    // Tensor Info
    const auto& input_tensor_shape = input_tensor.padded_shape();
    TT_FATAL(
        !(input_tensor_shape[-2] % tt::constants::TILE_HEIGHT),
        "Input tensor height ({}) must be divisible by tile height ({}).",
        input_tensor_shape[-2],
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        !(input_tensor_shape[-1] % tt::constants::TILE_WIDTH),
        "Input tensor width ({}) must be divisible by tile width ({}).",
        input_tensor_shape[-1],
        tt::constants::TILE_WIDTH);

    const auto [normalized_dim, input_tensor_C, input_tensor_B] =
        (input_tensor_shape.rank() == 2)
            ? ttnn::experimental::ccl::reduce_scatter_map_2d_to_4d(dim)
            : ttnn::experimental::ccl::reduce_scatter_map_nd_to_4d(input_tensor_shape, dim);
    const uint32_t input_tensor_Ht = input_tensor_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;

    uint32_t slice_B = input_tensor_B;
    uint32_t slice_C = input_tensor_C;
    uint32_t slice_Ht = input_tensor_Ht;
    uint32_t slice_Wt = input_tensor_Wt;
    if (normalized_dim == 0) {
        slice_B /= ring_size;
    } else if (normalized_dim == 1) {
        slice_C /= ring_size;
    } else if (normalized_dim == 2) {
        slice_Ht /= ring_size;
    } else if (normalized_dim == 3) {
        slice_Wt /= ring_size;
    } else {
        TT_FATAL(
            false, "reduce_scatter_minimal_async ring implementation only supports scattering on dim 0, 1, 2, or 3");
    }

    TT_FATAL(
        !(fuse_op && normalized_dim == 0),
        "reduce_scatter_minimal_async ring implementation can't be fused with matmul when scattering on dim 0");

    const uint32_t input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t output_tensor_num_pages = input_tensor_num_pages / ring_size;
    const uint32_t input_batch_num_pages = input_tensor_num_pages / input_tensor_B;
    const bool per_batch_traversals = fuse_op && input_tensor_B > 1;
    const uint32_t output_batch_num_pages = output_tensor_num_pages / slice_B;
    const uint32_t input_channel_num_pages = input_batch_num_pages / input_tensor_C;
    const uint32_t output_channel_num_pages = output_batch_num_pages / slice_C;

    // Extract compute kernel config parameters
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(compute_kernel_config);
    const tt::tt_metal::MathFidelity math_fidelity = compute_kernel_config.has_value()
                                                         ? ttnn::get_math_fidelity(compute_kernel_config)
                                                         : tt::tt_metal::MathFidelity::HiFi4;
    // Hardware constraint: FP32 destination accumulator can only hold 4 tiles vs 8 for FP16
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4 : 8;

    // scatter-write currently only supports 4 distinct noc addresses
    uint32_t max_target_noc_addresses_per_packet = 4;

    // L1 Scratch CB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    uint32_t tile_granularity = std::min(4 * num_tiles_to_write_per_packet, max_dst_size);
    uint32_t cb_num_pages = 2 * tile_granularity;  // double buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    // Contiguous fast path: when enabled, the intermediate is a chunk-paged row-major staging tensor
    // and the writer sends whole chunks with fused-unicast writes instead of scatter. The sizing must
    // match compute_output_specs exactly, so both derive it from the same helper. Which layout applies
    // is read off the intermediate tensor actually in use (either caller-provided or the one
    // compute_output_specs sized), so this cannot disagree with what was allocated. See
    // rs-contiguous-interm-design.
    const auto staging = ttnn::experimental::ccl::reduce_scatter_ring_interm_staging_params(
        input_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    const bool use_contiguous_interm = ttnn::experimental::ccl::reduce_scatter_use_contiguous_interm(
        input_tensor, intermediate_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    if (use_contiguous_interm) {
        TT_FATAL(
            staging.tile_granularity == tile_granularity,
            "contiguous-interm tile_granularity mismatch: {} vs {}",
            staging.tile_granularity,
            tile_granularity);
        const uint32_t dram_alignment =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).dram_alignment();
        TT_FATAL(
            staging.page_bytes % dram_alignment == 0,
            "contiguous-interm page bytes ({}) must be a multiple of DRAM alignment ({}); otherwise the "
            "device page stride (aligned_page_size) would not match chunk_id*page_bytes addressing",
            staging.page_bytes,
            dram_alignment);
    } else if (input_tensor_B > 1) {
        // The tiled staging layout gives every batch its own region at b * input_batch_num_pages, and all
        // batches are in flight within one ring step, so the intermediate has to hold the whole input. The
        // shared-region layout this replaced only needed one batch's worth, and a caller-provided buffer
        // sized that way (the fused matmul + reduce-scatter test did this) is otherwise overrun silently
        // into whatever follows it in DRAM. The public op already rejects such a buffer in validate; this
        // covers callers that reach the builder directly, such as matmul_reduce_scatter_async.
        TT_FATAL(
            intermediate_tensor.mesh_buffer().num_pages() >= input_tensor_num_pages,
            "reduce_scatter_minimal_async: the tiled intermediate must hold the whole input ({} pages) so that "
            "each of the {} batches can stage into its own region; got {} pages. Allocate it with the input "
            "tensor's shape.",
            input_tensor_num_pages,
            input_tensor_B,
            intermediate_tensor.mesh_buffer().num_pages());
    }

    // input_tensor from reader -> compute
    uint32_t input_cb_index = tt::CB::c_in0;
    // interm_tensor from reader -> compute
    uint32_t intermediate_cb_index = tt::CB::c_in1;
    // output_tensor from reader -> compute
    uint32_t intermediate_2_cb_index = tt::CB::c_in2;
    // input_tensor from reader -> writer
    uint32_t reader_output_cb_index = tt::CB::c_in3;
    // reduced tensor from compute -> writer
    uint32_t compute_output_cb_index = tt::CB::c_in4;
    for (const uint32_t cb_index :
         {input_cb_index,
          intermediate_cb_index,
          intermediate_2_cb_index,
          reader_output_cb_index,
          compute_output_cb_index}) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = cb_num_pages * l1_scratch_cb_page_size_bytes,
            .core_ranges = sender_worker_core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = df,
                .page_size = l1_scratch_cb_page_size_bytes,
            }}},
        });
    }

    std::map<std::string, std::string> writer_defines;
    if (num_mux_cores_per_direction_per_link) {
        writer_defines["USE_WORKER_MUX"] = "1";
    }

    if (l1_stream.has_value()) {
        TT_FATAL(
            num_mux_cores_per_direction_per_link > 0 && normalized_dim != 0 && !use_contiguous_interm &&
                ring_size >= 4,
            "reduce_scatter L1 stream: needs a mux (more than 1 worker a link), dims 1-3, the tiled staging layout and "
            "a ring of at least 4 (got {} workers, dim {}, ring {})",
            num_workers_per_direction,
            normalized_dim,
            ring_size);
        TT_FATAL(
            l1_stream->rx_slots >= (l1_stream->skew + 1) * (ring_size / 2),
            "reduce_scatter L1 stream: {} slots a stream cannot keep a skew of {} moving on a ring of {} (needs {})",
            l1_stream->rx_slots,
            l1_stream->skew,
            ring_size,
            (l1_stream->skew + 1) * (ring_size / 2));
        // Receive buffers: rx_slots chunks per stream, 2 streams (by the sender's direction).
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = 2 * l1_stream->rx_slots * tile_granularity * l1_scratch_cb_page_size_bytes,
            .core_ranges = sender_worker_core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(l1_stream->rx_cb_index),
                .data_format = df,
                .page_size = tile_granularity * l1_scratch_cb_page_size_bytes,
            }}},
        });
    }
    const auto add_l1_stream_args = [&](std::unordered_map<std::string, uint32_t>& named) {
        if (l1_stream.has_value()) {
            named["rx_cb_id"] = l1_stream->rx_cb_index;
            named["rx_slots"] = l1_stream->rx_slots;
            named["rs_skew"] = l1_stream->skew;
        }
    };

    // KERNEL CREATION
    if (fuse_op) {
        fused_op_signaler->init_reduce_scatter(desc, mesh_device, sender_worker_core_range_set);
    }

    // Kernel Runtime Args
    const auto buffer_size_bytes_full_size_channel =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    // Transient Fabric Mux V2: one mux core per (link, direction), serving num_workers_per_direction
    // client channels (one channel per sender worker). The V2 mux auto-terminates once all of its
    // clients close their connections, so no explicit termination signalling is required. The mux
    // kernels themselves are created per-core in the loop below via add_fabric_mux_v2_to_program (each
    // needs the src/dst fabric node ids + link for the direction it forwards to).
    // The mux's map goes in program-local L1 (a circular buffer on the mux cores), so it stays clear of persistent
    // L1 there, and the program's L1 validation keeps it below L1 buffers such as carried semaphores (#56769).
    tt::tt_fabric::FabricMuxV2Config mux_config(
        *mesh_device,
        // L1-streamed partials: each reader also takes a client channel on both directions' muxes (credits).
        static_cast<uint8_t>(num_workers_per_direction * (l1_stream.has_value() ? 3 : 1)),
        static_cast<uint8_t>(num_buffers_full_size_channels),
        buffer_size_bytes_full_size_channel,
        /*base_l1_address=*/0);
    if (!mux_core_range_set.empty()) {
        mux_config.place_in_program_local_l1(desc, mux_core_range_set);
    }

    auto reader_named_compile_args = operations::experimental::ccl::detail::get_ring_reader_named_compile_args(
        ring_index,
        ring_size,
        input_cb_index,
        intermediate_cb_index,
        intermediate_2_cb_index,
        reader_output_cb_index,
        tile_granularity,
        page_size,
        output_tensor_num_pages,
        input_batch_num_pages,
        output_batch_num_pages,
        input_channel_num_pages,
        output_channel_num_pages,
        input_tensor_B,
        input_tensor_Wt,
        slice_B,
        slice_C,
        slice_Ht,
        slice_Wt,
        fuse_op,
        normalized_dim);
    if (normalized_dim != 0) {
        // Staging-layout switch consumed by the unified ring reader. chunks_per_channel is only read
        // by the chunk-paged branch, but the named arg must always be present for the kernel to
        // compile, so it is passed unconditionally.
        reader_named_compile_args["contiguous_interm"] = use_contiguous_interm ? 1 : 0;
        reader_named_compile_args["chunks_per_channel"] = staging.chunks_per_channel;
    }
    add_l1_stream_args(reader_named_compile_args);

    // Positional args: TensorAccessorArgs
    std::vector<uint32_t> reader_compile_args;
    tt::tt_metal::TensorAccessorArgs(input_tensor.buffer()).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediate_tensor.buffer()).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(output_tensor.buffer()).append_to(reader_compile_args);
    if (normalized_dim != 0) {
        TT_FATAL(
            !use_contiguous_interm || penult_intermediate_tensor.has_value(),
            "contiguous-interm path requires a penult intermediate staging tensor");
        // Penult intermediate staging accessor. Only the chunk-paged branch reads it; the tiled branch gets the
        // output tensor's args as a placeholder (paired with a null address below) so that both
        // branches share one compile-time/runtime arg layout.
        const auto& penult_intermediate_accessor_source =
            use_contiguous_interm ? *penult_intermediate_tensor : output_tensor;
        tt::tt_metal::TensorAccessorArgs(penult_intermediate_accessor_source.buffer()).append_to(reader_compile_args);
    }
    if (l1_stream.has_value()) {
        // The L1-stream reader returns credits in both directions.
        reader_compile_args.insert(reader_compile_args.end(), unicast_forward_args.begin(), unicast_forward_args.end());
        reader_compile_args.insert(
            reader_compile_args.end(), unicast_backward_args.begin(), unicast_backward_args.end());
    }

    std::string reader_kernel_path = l1_stream.has_value() ? l1_stream->reader_kernel
                                     : normalized_dim == 0
                                         ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                           "device/kernels/dim_zero_ring_reduce_scatter_minimal_async_reader.cpp"
                                         : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                           "device/kernels/ring_reduce_scatter_minimal_async_reader.cpp";

    const size_t reader_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor reader;
        reader.kernel_source = reader_kernel_path;
        reader.core_ranges = sender_worker_core_range_set;
        reader.compile_time_args = reader_compile_args;
        reader.named_compile_time_args = sorted_named_args(reader_named_compile_args);
        reader.config = tt::tt_metal::ReaderConfigDescriptor{};
        desc.kernels.push_back(std::move(reader));
    }

    // Writer
    auto writer_named_compile_args = operations::experimental::ccl::detail::get_ring_writer_named_compile_args(
        ring_index,
        ring_size,
        compute_output_cb_index,
        reader_output_cb_index,
        tile_granularity,
        page_size,
        num_tiles_to_write_per_packet,
        output_tensor_num_pages,
        output_batch_num_pages,
        input_batch_num_pages,
        input_channel_num_pages,
        output_channel_num_pages,
        input_tensor_B,
        input_tensor_Wt,
        slice_B,
        slice_C,
        slice_Ht,
        slice_Wt,
        normalized_dim,
        fuse_op);
    if (normalized_dim != 0) {
        // Staging-layout switch consumed by the unified ring writer. The chunk-paged sizing args are
        // only read by that branch, but must always be present for the kernel to compile.
        writer_named_compile_args["contiguous_interm"] = use_contiguous_interm ? 1 : 0;
        writer_named_compile_args["chunks_per_channel"] = staging.chunks_per_channel;
        writer_named_compile_args["interm_tiles_per_packet"] = staging.interm_tiles_per_packet;
    }
    add_l1_stream_args(writer_named_compile_args);

    // Positional args: routing info, TensorAccessorArgs. The V2 fabric mux client needs no worker-side
    // compile-time args (the device-side FabricMuxV2Sender is built entirely from runtime args).
    std::vector<uint32_t> writer_compile_args;
    // Each TensorAccessorArgs always emits args_config and aligned_page_size; a sharded accessor reserves the
    // extra space for its own shape/bank words when appending.
    constexpr uint32_t min_args_per_tensor_accessor = 2;
    writer_compile_args.reserve(
        unicast_forward_args.size() + mcast_forward_args.size() + unicast_backward_args.size() +
        mcast_backward_args.size() + 2 * min_args_per_tensor_accessor);

    writer_compile_args.insert(writer_compile_args.end(), unicast_forward_args.begin(), unicast_forward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), mcast_forward_args.begin(), mcast_forward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), unicast_backward_args.begin(), unicast_backward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), mcast_backward_args.begin(), mcast_backward_args.end());
    tt::tt_metal::TensorAccessorArgs(intermediate_tensor.buffer()).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(output_tensor.buffer()).append_to(writer_compile_args);
    if (normalized_dim != 0) {
        // See the reader above: placeholder accessor args keep one arg layout for both branches.
        const auto& penult_intermediate_accessor_source =
            use_contiguous_interm ? *penult_intermediate_tensor : output_tensor;
        tt::tt_metal::TensorAccessorArgs(penult_intermediate_accessor_source.buffer()).append_to(writer_compile_args);
    }

    std::string writer_kernel_path = l1_stream.has_value() ? l1_stream->writer_kernel
                                     : normalized_dim == 0
                                         ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                           "device/kernels/dim_zero_ring_reduce_scatter_minimal_async_writer.cpp"
                                         : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                           "device/kernels/ring_reduce_scatter_minimal_async_writer.cpp";

    const size_t writer_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor writer;
        writer.kernel_source = writer_kernel_path;
        writer.core_ranges = sender_worker_core_range_set;
        writer.compile_time_args = writer_compile_args;
        writer.named_compile_time_args = sorted_named_args(writer_named_compile_args);
        writer.defines = {writer_defines.begin(), writer_defines.end()};
        writer.config = tt::tt_metal::WriterConfigDescriptor{};
        desc.kernels.push_back(std::move(writer));
    }

    // Compute kernel
    auto compute_named_compile_args = operations::experimental::ccl::detail::get_ring_compute_named_compile_args(
        input_cb_index,
        intermediate_cb_index,
        intermediate_2_cb_index,
        compute_output_cb_index,
        tile_granularity,
        ring_size,
        input_tensor_B,
        slice_B,
        slice_C,
        normalized_dim,
        fuse_op);
    add_l1_stream_args(compute_named_compile_args);

    std::string compute_kernel_path = l1_stream.has_value() ? l1_stream->compute_kernel
                                      : normalized_dim == 0
                                          ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                            "device/kernels/dim_zero_ring_reduction.cpp"
                                          : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                                            "device/kernels/ring_reduction.cpp";

    const size_t compute_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor compute;
        compute.kernel_source = compute_kernel_path;
        compute.core_ranges = sender_worker_core_range_set;
        compute.named_compile_time_args = sorted_named_args(compute_named_compile_args);
        compute.config = tt::tt_metal::ComputeConfigDescriptor{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
        };
        desc.kernels.push_back(std::move(compute));
    }

    auto worker_core_iter = sender_worker_core_range_set.ranges().cbegin();
    auto mux_core_iter = mux_core_range_set.ranges().cbegin();
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            CoreCoord mux_virtual_core = CoreCoord{0, 0};
            if (mux_connection_valid(dir) && num_mux_cores_per_direction_per_link) {
                auto mux_logical_core = *((mux_core_iter++)->begin());
                mux_virtual_core = mesh_device->worker_core_from_logical_core(mux_logical_core);

                // Create the V2 mux kernel on this core, forwarding toward this direction's neighbor
                // (forward_coord when dir==1, backward_coord when dir==0).
                const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                const auto dst_node_id =
                    mesh_device->get_fabric_node_id(dir ? forward_coord.value() : backward_coord.value());
                tt::tt_fabric::add_fabric_mux_v2_to_program(
                    *mesh_device, desc, mux_config, mux_logical_core, src_node_id, dst_node_id, link);
            }

            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                auto core = *((worker_core_iter++)->begin());
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                // FWD core needs BWD core coordinate (and vice-versa) to send sem incrs in 2nd last iter
                uint32_t opposite_mux_core_offset =
                    (link * num_cores_per_link) +
                    ((1 - dir) * (num_mux_cores_per_direction_per_link + num_workers_per_direction));
                uint32_t opposite_core_idx = opposite_mux_core_offset + num_mux_cores_per_direction_per_link + worker;
                auto opposite_core = all_cores[opposite_core_idx];
                auto opposite_core_coord = mesh_device->worker_core_from_logical_core(opposite_core);

                uint32_t worker_id = (link * num_workers_per_direction) + worker;
                uint32_t num_workers = num_links * num_workers_per_direction;

                const auto
                    [unit_start,
                     unit_end,
                     start_tiles_read,
                     start_tiles_to_read,
                     start_pages_read_in_row,
                     start_row_offset] =
                        ttnn::experimental::ccl::reduce_scatter_get_worker_split(
                            worker_id,
                            num_workers,
                            input_tensor_B,
                            slice_C,
                            /*allow_unit_major=*/!per_batch_traversals,
                            output_batch_num_pages,
                            output_channel_num_pages,
                            slice_Wt,
                            input_tensor_Wt,
                            normalized_dim);

                // for dim 0 scatters we process each slice in batches
                // for all other dims we process each slice in the (batch, channel) units this worker owns,
                // all of them inside every ring step -- or, fused with a batched producer, one batch's units
                // per traversal
                uint32_t tiles_per_worker_per_repeat = start_tiles_to_read - start_tiles_read;
                uint32_t num_repeats =
                    (normalized_dim == 0) ? slice_B : (per_batch_traversals ? slice_C : (unit_end - unit_start));
                uint32_t chunks_per_sync_val =
                    chunks_per_sync.value_or(ttnn::experimental::ccl::reduce_scatter_default_chunks_per_sync(
                        topology, tiles_per_worker_per_repeat, num_repeats, tile_granularity));
                if (!chunks_per_sync.has_value() && normalized_dim != 0 && !fuse_op) {
                    // The dims 1-3 kernels carry the worker's whole share of the slice per step; see the
                    // constants' comments for why their default interval is capped, why a short step syncs
                    // on every chunk, and why dim 0 and the fused path are exempt.
                    const uint32_t chunks_per_step = ttnn::experimental::ccl::reduce_scatter_chunks_per_step(
                        tiles_per_worker_per_repeat, num_repeats, tile_granularity);
                    chunks_per_sync_val =
                        chunks_per_step <= ttnn::experimental::ccl::RING_UNIT_STEP_SHORT_STEP_CHUNKS
                            ? 1
                            : std::min(
                                  chunks_per_sync_val, ttnn::experimental::ccl::RING_UNIT_STEP_MAX_CHUNKS_PER_SYNC);
                }
                log_trace(tt::LogOp, "DEBUG: chunks_per_sync_val: {}", chunks_per_sync_val);

                std::vector<uint32_t> reader_rt_args;
                if (normalized_dim == 0) {
                    reader_rt_args = {
                        dir,                  // direction
                        chunks_per_sync_val,  // chunks_per_sync
                        start_tiles_read,     // start_tiles_read
                        start_tiles_to_read,  // start_tiles_to_read
                    };
                } else {
                    reader_rt_args = {
                        dir,                      // direction
                        chunks_per_sync_val,      // chunks_per_sync
                        start_tiles_read,         // start_tiles_read
                        start_tiles_to_read,      // start_tiles_to_read
                        start_pages_read_in_row,  // start_pages_read_in_row
                        start_row_offset,         // start_row_offset
                        unit_start,               // unit_start
                        unit_end,                 // unit_end
                    };
                }
                if (fuse_op) {
                    fused_op_signaler->push_reduce_scatter_fused_op_rt_args(reader_rt_args);
                }
                if (l1_stream.has_value()) {
                    // This core and its opposite (the twins of its senders), then a client channel on the backward
                    // and on the forward mux of this link: channel W + dir * W + worker (the writers have 0 .. W - 1).
                    reader_rt_args.insert(
                        reader_rt_args.end(),
                        {static_cast<uint32_t>(virtual_core.x),
                         static_cast<uint32_t>(virtual_core.y),
                         static_cast<uint32_t>(opposite_core_coord.x),
                         static_cast<uint32_t>(opposite_core_coord.y)});
                    for (uint32_t mux_dir = 0; mux_dir < num_directions_per_link; mux_dir++) {
                        const auto mux_logical_core =
                            all_cores[(link * num_cores_per_link) +
                                      (mux_dir * (num_mux_cores_per_direction_per_link + num_workers_per_direction))];
                        const auto flow_control_sem_id =
                            ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                        const auto teardown_sem_id =
                            ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                        mux_config.append_client_connection_rt_args(
                            mesh_device->worker_core_from_logical_core(mux_logical_core),
                            static_cast<uint8_t>(num_workers_per_direction * (1 + dir) + worker),
                            tt::tt_fabric::FabricMuxV2Config::ClientSemaphores{
                                .flow_control_sem_id = flow_control_sem_id,
                                .teardown_sem_id = teardown_sem_id,
                            },
                            reader_rt_args);
                    }
                }

                desc.kernels[reader_kernel_index].runtime_args.emplace_back(core, reader_rt_args);

                // Writer RT args
                std::vector<uint32_t> writer_rt_args;
                if (normalized_dim == 0) {
                    writer_rt_args = {
                        virtual_core.x,                                              // this core.x
                        virtual_core.y,                                              // this core.y
                        opposite_core_coord.x,                                       // opposite direction core.x
                        opposite_core_coord.y,                                       // opposite direction core.y
                        barrier_semaphore.has_value() && !using_persistent_buffers,  // use_barrier_sem
                        dir,                                                         // direction
                        chunks_per_sync_val,                                         // chunks_per_sync
                        start_tiles_read,                                            // start_tiles_read
                        start_tiles_to_read,                                         // tiles_to_read
                    };
                } else {
                    writer_rt_args = {
                        virtual_core.x,                                              // this core.x
                        virtual_core.y,                                              // this core.y
                        opposite_core_coord.x,                                       // opposite direction core.x
                        opposite_core_coord.y,                                       // opposite direction core.y
                        barrier_semaphore.has_value() && !using_persistent_buffers,  // use_barrier_sem
                        dir,                                                         // direction
                        chunks_per_sync_val,                                         // chunks_per_sync
                        start_pages_read_in_row,                                     // start_pages_read_in_row
                        start_row_offset,                                            // start_row_offset
                        start_tiles_read,                                            // start_tiles_read
                        start_tiles_to_read,                                         // tiles_to_read
                        unit_start,                                                  // unit_start
                        unit_end,                                                    // unit_end
                    };
                }
                if (num_mux_cores_per_direction_per_link) {
                    // V2 fabric mux client connection: this worker is channel `worker` on its
                    // direction's mux. Two per-worker semaphores (flow control + teardown) back the
                    // connection; append_client_connection_rt_args serializes exactly the client args
                    // the device-side FabricMuxV2Sender::build_from_args expects.
                    const auto flow_control_sem_id =
                        ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                    const auto teardown_sem_id =
                        ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                    mux_config.append_client_connection_rt_args(
                        mux_virtual_core,
                        static_cast<uint8_t>(worker),
                        tt::tt_fabric::FabricMuxV2Config::ClientSemaphores{
                            .flow_control_sem_id = flow_control_sem_id,
                            .teardown_sem_id = teardown_sem_id,
                        },
                        writer_rt_args);
                }
                if (!num_mux_cores_per_direction_per_link) {
                    if (dir) {  // forward
                        writer_rt_args.push_back(forward_coord.has_value());
                        if (forward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                        writer_rt_args.push_back(false);
                    } else {
                        writer_rt_args.push_back(false);
                        writer_rt_args.push_back(backward_coord.has_value());
                        if (backward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                    }
                }
                desc.kernels[writer_kernel_index].runtime_args.emplace_back(core, writer_rt_args);

                // Shared by both compute kernels. dim_zero_ring_reduction.cpp has no unit loop and
                // stops reading after dir, leaving the two trailing values unread; the split helper
                // still reports the full span for dim 0, so nothing depends on them there.
                std::vector<uint32_t> compute_rt_args = {
                    start_tiles_read,     // start_tiles_read
                    start_tiles_to_read,  // start_tiles_to_read
                    dir,                  // dir
                    unit_start,           // unit_start
                    unit_end};            // unit_end
                desc.kernels[compute_kernel_index].runtime_args.emplace_back(core, compute_rt_args);
            }
        }
    }

    tt::tt_metal::KernelDescriptor::RTArgList common_args;
    append_reduce_scatter_common_args(
        common_args,
        /*is_ring=*/true,
        barrier_semaphore,
        semaphore,
        input_tensor,
        intermediate_tensor,
        output_tensor,
        penult_intermediate_tensor);
    desc.kernels[reader_kernel_index].emplace_common_runtime_args(common_args);
    desc.kernels[writer_kernel_index].emplace_common_runtime_args(common_args);
    return ReduceScatterDescriptorArtifacts{
        .reader_kernel_index = reader_kernel_index,
        .writer_kernel_index = writer_kernel_index,
    };
}

void apply_ring_reduce_scatter_semaphore_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    using Args = ttnn::ccl::ReduceScatterCommonArgs;
    const auto semaphore_args = reduce_scatter_semaphore_args(/*is_ring=*/true, barrier_semaphore, semaphore);
    for (const size_t kernel_index : {artifacts.reader_kernel_index, artifacts.writer_kernel_index}) {
        auto& common_args = tt::tt_metal::GetCommonRuntimeArgs(program, kernel_index);
        std::copy(semaphore_args.begin(), semaphore_args.end(), common_args.data() + Args::barrier);
    }
}

ReduceScatterDescriptorArtifacts build_line_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& program,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    // Unused (Line never takes the Ring-only contiguous penult intermediate path); present only for call-signature
    // parity with build_ring_reduce_scatter_minimal_async_program_descriptor.
    [[maybe_unused]] const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    const uint32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    /**
     * Line Reduce Scatter
     *
     *   IN 0     IN 1     IN 2     IN 3            OUT 0    OUT 1    OUT 2    OUT 3
     *   C0       C1       C2       C3              C0       C1       C2       C3
     *  ┌────┐   ┌────┐   ┌────┐   ┌────┐          ┌────┐   ......   ......   ......
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤          └────┘   ┌────┐   ......   ......
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤  ────►   ......   └────┘   ┌────┐   ......
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤          ......   ......   └────┘   ┌────┐
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  └────┘   └────┘   └────┘   └────┘          ......   ......   ......   └────┘
     *
     *
     * There are (ring_size - 1) algorithmic steps in Line Reduce Scatter.
     * Each device must send (num_forward_targets) partials forward and
     * (num_backward_targets) partials backward.
     *
     * On each step, a device will:
     * - if first device in a direction, send a slice in that direction
     * - otherwise, receive a slice, locally reduce it, and send the result in that direction
     *
     */
    auto* mesh_device = input_tensor.device();
    bool is_first_chip = ring_index == 0;
    bool is_last_chip = ring_index == ring_size - 1;

    // op hyperparams
    // Get worker cores
    // 2 senders (reader + core + writer) per direction (forward, backward) per link
    uint32_t num_directions_per_link = 2;
    uint32_t num_mux_cores_per_direction_per_link = 1;
    uint64_t input_data_size_bytes = input_tensor.mesh_buffer().device_local_size();
    uint32_t num_workers_per_direction =
        num_workers_per_direction_opt.value_or(ttnn::experimental::ccl::reduce_scatter_default_workers(
            *mesh_device,
            sub_device_id,
            topology,
            input_data_size_bytes,
            num_links,
            ring_size,
            num_directions_per_link,
            num_mux_cores_per_direction_per_link,
            core_grid_offset));
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);
    uint32_t num_buffers_full_size_channels = num_buffers_per_channel.value_or(1);

    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    bool fuse_op = fused_op_signaler.has_value();
    TT_FATAL(!fuse_op, "reduce_scatter_minimal_async line implementation does not support fusion");

    // Get OP Config, topology config
    uint32_t page_size = input_tensor.mesh_buffer().page_size();
    auto [unicast_forward_args, unicast_backward_args] = ccl::get_forward_backward_line_unicast_configuration(
        sender_device_coord, forward_coord, backward_coord, mesh_device);
    auto [num_targets_forward, num_targets_backward] =
        ccl::get_forward_backward_line_mcast_distance(ring_size, ring_index, topology, true);
    const bool use_fabric_2d_neighbor_barrier =
        topology == ccl::Topology::Linear &&
        tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device));
    // A logical line embedded in a 2D fabric can turn at an intermediate device. A single line
    // multicast range follows the physical direction selected by its first hop, so it cannot
    // represent such a turn. The reduce-scatter data path already relays through immediate logical
    // neighbors; use the same one-hop connectivity for its startup barrier on Fabric2D.
    const uint32_t barrier_targets_forward =
        use_fabric_2d_neighbor_barrier ? std::min(num_targets_forward, 1u) : num_targets_forward;
    const uint32_t barrier_targets_backward =
        use_fabric_2d_neighbor_barrier ? std::min(num_targets_backward, 1u) : num_targets_backward;
    auto [mcast_forward_args, mcast_backward_args] = ccl::get_forward_backward_line_mcast_configuration(
        sender_device_coord,
        forward_coord,
        backward_coord,
        barrier_targets_forward,
        barrier_targets_backward,
        mesh_device);

    uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);

    const auto [all_core_range, all_cores] =
        choose_worker_cores(num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset);

    const auto mux_connection_valid = [&backward_coord, &forward_coord](const uint32_t dir) {
        return (!dir && backward_coord.has_value()) || (dir && forward_coord.has_value());
    };

    std::vector<CoreRange> sender_worker_core_ranges;
    sender_worker_core_ranges.reserve(num_links * num_directions_per_link * num_workers_per_direction);
    std::vector<CoreRange> mux_core_ranges;
    mux_core_ranges.reserve(num_links * num_directions_per_link);
    std::vector<CoreRange> termination_master_core_ranges;
    termination_master_core_ranges.reserve(num_links * num_directions_per_link);
    uint32_t core_id = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const auto& mux_core = all_cores[core_id++];
            if (mux_connection_valid(dir)) {
                mux_core_ranges.emplace_back(mux_core);
            }
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const auto& worker_core = all_cores[core_id++];
                sender_worker_core_ranges.emplace_back(worker_core);
                if (worker == 0) {
                    termination_master_core_ranges.emplace_back(worker_core);
                }
            }
        }
    }
    CoreRangeSet sender_worker_core_range_set = CoreRangeSet(sender_worker_core_ranges);
    CoreRangeSet mux_core_range_set = CoreRangeSet(mux_core_ranges);

    // Extract compute kernel config parameters
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(compute_kernel_config);
    const tt::tt_metal::MathFidelity math_fidelity = compute_kernel_config.has_value()
                                                         ? ttnn::get_math_fidelity(compute_kernel_config)
                                                         : tt::tt_metal::MathFidelity::HiFi4;
    // Hardware constraint: FP32 destination accumulator can only hold 4 tiles vs 8 for FP16
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4 : 8;

    // L1 Scratch CB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t max_scatter_write_pages = 2;
    uint32_t tiles_to_write_per_packet = std::min(num_pages_per_packet, max_scatter_write_pages);
    uint32_t tile_granularity = std::min(4 * num_pages_per_packet, max_dst_size);
    uint32_t cb_num_pages = 3 * tile_granularity;  // triple buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    uint32_t input_cb_index = tt::CB::c_in0;
    tt::tt_metal::CircularBufferConfig cb_input_config =
        tt::tt_metal::CircularBufferConfig(cb_num_pages * l1_scratch_cb_page_size_bytes, {{input_cb_index, df}})
            .set_page_size(input_cb_index, l1_scratch_cb_page_size_bytes);
    add_cb(program, sender_worker_core_range_set, cb_input_config);
    uint32_t intermediate_cb_index = tt::CB::c_in1;
    tt::tt_metal::CircularBufferConfig cb_intermediate_config =
        tt::tt_metal::CircularBufferConfig(cb_num_pages * l1_scratch_cb_page_size_bytes, {{intermediate_cb_index, df}})
            .set_page_size(intermediate_cb_index, l1_scratch_cb_page_size_bytes);
    add_cb(program, sender_worker_core_range_set, cb_intermediate_config);
    uint32_t reader_output_cb_index = tt::CB::c_in2;
    tt::tt_metal::CircularBufferConfig cb_reader_output_config =
        tt::tt_metal::CircularBufferConfig(cb_num_pages * l1_scratch_cb_page_size_bytes, {{reader_output_cb_index, df}})
            .set_page_size(reader_output_cb_index, l1_scratch_cb_page_size_bytes);
    add_cb(program, sender_worker_core_range_set, cb_reader_output_config);
    uint32_t compute_output_cb_index = tt::CB::c_in3;
    tt::tt_metal::CircularBufferConfig cb_compute_output_config =
        tt::tt_metal::CircularBufferConfig(
            cb_num_pages * l1_scratch_cb_page_size_bytes, {{compute_output_cb_index, df}})
            .set_page_size(compute_output_cb_index, l1_scratch_cb_page_size_bytes);
    add_cb(program, sender_worker_core_range_set, cb_compute_output_config);

    // Tensor Info
    const auto& input_tensor_shape = input_tensor.padded_shape();
    TT_FATAL(
        !(input_tensor_shape[-2] % tt::constants::TILE_HEIGHT),
        "Input tensor height ({}) must be divisible by tile height ({}).",
        input_tensor_shape[-2],
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        !(input_tensor_shape[-1] % tt::constants::TILE_WIDTH),
        "Input tensor width ({}) must be divisible by tile width ({}).",
        input_tensor_shape[-1],
        tt::constants::TILE_WIDTH);

    const auto [normalized_dim, input_tensor_C, input_tensor_B] =
        (input_tensor_shape.rank() == 2)
            ? ttnn::experimental::ccl::reduce_scatter_map_2d_to_4d(dim)
            : ttnn::experimental::ccl::reduce_scatter_map_nd_to_4d(input_tensor_shape, dim);
    const uint32_t input_tensor_Ht = input_tensor_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;

    uint32_t slice_B = input_tensor_B;
    uint32_t slice_C = input_tensor_C;
    uint32_t slice_Ht = input_tensor_Ht;
    uint32_t slice_Wt = input_tensor_Wt;
    if (normalized_dim == 0) {
        slice_B /= ring_size;
    } else if (normalized_dim == 1) {
        slice_C /= ring_size;
    } else if (normalized_dim == 2) {
        slice_Ht /= ring_size;
    } else if (normalized_dim == 3) {
        slice_Wt /= ring_size;
    } else {
        TT_FATAL(
            false, "reduce_scatter_minimal_async line implementation only supports scattering on dim 0, 1, 2, or 3");
    }

    TT_FATAL(
        !(fuse_op && normalized_dim == 0),
        "reduce_scatter_minimal_async line implementation can't be fused with matmul when scattering on dim 0");

    const uint32_t input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t output_tensor_num_pages = input_tensor_num_pages / ring_size;
    const uint32_t input_batch_num_pages = input_tensor_num_pages / input_tensor_B;
    const uint32_t output_batch_num_pages = output_tensor_num_pages / slice_B;
    const uint32_t input_channel_num_pages = input_batch_num_pages / input_tensor_C;
    const uint32_t output_channel_num_pages = output_batch_num_pages / slice_C;

    bool input_is_sharded = input_tensor.is_sharded();
    bool intermediate_is_sharded = intermediate_tensor.is_sharded();
    bool output_is_sharded = output_tensor.is_sharded();
    const bool runtime_rows = ttnn::experimental::ccl::reduce_scatter_line_runtime_rows(
        topology,
        normalized_dim,
        input_tensor_B,
        slice_C,
        input_tensor.layout() == tt::tt_metal::Layout::TILE && !input_is_sharded && !intermediate_is_sharded &&
            !output_is_sharded,
        chunks_per_sync,
        num_workers_per_direction_opt);

    std::map<std::string, std::string> reader_compute_defines;
    std::map<std::string, std::string> writer_compute_defines;

    if (input_is_sharded) {
        reader_compute_defines["INPUT_IS_SHARDED"] = "1";
    }
    if (intermediate_is_sharded) {
        reader_compute_defines["INTERMEDIATE_IS_SHARDED"] = "1";
        writer_compute_defines["INTERMEDIATE_IS_SHARDED"] = "1";
    }
    if (output_is_sharded) {
        reader_compute_defines["OUTPUT_IS_SHARDED"] = "1";
        writer_compute_defines["OUTPUT_IS_SHARDED"] = "1";
    }
    // KERNEL CREATION
    // Common Kernel Runtime Args
    const bool sync_with_other_direction = !(is_first_chip || is_last_chip);
    uint32_t fwd_bwd_semaphore_address = add_semaphore(program, sender_worker_core_range_set, 0);

    const auto num_full_size_channels = num_workers_per_direction;
    const auto num_header_only_channels = 0;
    const auto buffer_size_bytes_full_size_channel =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);

    // Fabric mux kernel. The mux's map goes in program-local L1 (a circular buffer on the mux cores), so it stays
    // clear of persistent L1 there; its addresses are offsets until the mux publishes the map's base.
    auto mux_kernel_config = tt::tt_fabric::FabricMuxConfig(
        *mesh_device,
        num_full_size_channels,
        num_header_only_channels,
        num_buffers_full_size_channels,
        0,
        buffer_size_bytes_full_size_channel,
        /*base_l1_address=*/0);
    if (!mux_core_range_set.empty()) {
        mux_kernel_config.place_in_program_local_l1(program, mux_core_range_set);
    }

    // mux kernel
    auto mux_kernel_id = add_kernel(
        program,
        "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
        mux_core_range_set,
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
            .compile_args = mux_kernel_config.get_fabric_mux_compile_time_args(),
            .opt_level = tt::tt_metal::KernelBuildOptLevel::O3});

    // Reader
    std::vector<uint32_t> sender_reader_compile_args =
        operations::experimental::ccl::detail::get_line_reader_compile_args(
            ring_index,
            ring_size,
            input_cb_index,
            intermediate_cb_index,
            reader_output_cb_index,
            tile_granularity,
            page_size,
            input_tensor_num_pages,
            output_tensor_num_pages,
            input_batch_num_pages,
            input_channel_num_pages,
            output_batch_num_pages,
            output_channel_num_pages,
            input_tensor_B,
            input_tensor_Wt,
            slice_B,
            slice_C,
            slice_Ht,
            slice_Wt,
            fuse_op,
            sync_with_other_direction,
            normalized_dim,
            runtime_rows);

    if (input_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(input_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(input_tensor.buffer()).append_to(sender_reader_compile_args);
    }
    if (intermediate_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(intermediate_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(intermediate_tensor.buffer()).append_to(sender_reader_compile_args);
    }
    if (output_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(output_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(output_tensor.buffer()).append_to(sender_reader_compile_args);
    }

    std::string sender_reader_kernel_path =
        normalized_dim == 0 ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/dim_zero_line_reduce_scatter_minimal_async_reader.cpp"
                            : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/line_reduce_scatter_minimal_async_reader.cpp";

    auto reader_kernel_id = add_kernel(
        program,
        sender_reader_kernel_path,
        sender_worker_core_range_set,
        tt::tt_metal::ReaderDataMovementConfig(sender_reader_compile_args, reader_compute_defines));

    // Writer
    std::vector<uint32_t> sender_writer_compile_args =
        operations::experimental::ccl::detail::get_line_writer_compile_args(
            ring_size,
            compute_output_cb_index,
            reader_output_cb_index,
            tile_granularity,
            page_size,
            tiles_to_write_per_packet,
            input_tensor_num_pages,
            output_tensor_num_pages,
            input_batch_num_pages,
            input_channel_num_pages,
            output_batch_num_pages,
            output_channel_num_pages,
            input_tensor_B,
            input_tensor_Wt,
            slice_B,
            slice_C,
            slice_Ht,
            slice_Wt,
            normalized_dim,
            sync_with_other_direction);

    append_fabric_mux_connection_ct_args(
        tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
        mux_kernel_config,
        num_workers_per_direction,
        sender_writer_compile_args);

    sender_writer_compile_args.push_back(
        use_fabric_2d_neighbor_barrier ? static_cast<uint32_t>((num_targets_forward != 0) + (num_targets_backward != 0))
                                       : ring_size - 1);  // barrier_target_count
    if (normalized_dim != 0) {
        sender_writer_compile_args.push_back(runtime_rows);  // runtime_rows
    }

    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), unicast_forward_args.begin(), unicast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), mcast_forward_args.begin(), mcast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), unicast_backward_args.begin(), unicast_backward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), mcast_backward_args.begin(), mcast_backward_args.end());

    if (intermediate_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(intermediate_tensor, sender_writer_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(intermediate_tensor.buffer()).append_to(sender_writer_compile_args);
    }
    if (output_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(output_tensor, sender_writer_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(output_tensor.buffer()).append_to(sender_writer_compile_args);
    }

    std::string sender_writer_kernel_path =
        normalized_dim == 0 ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/dim_zero_line_reduce_scatter_minimal_async_writer.cpp"
                            : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/line_reduce_scatter_minimal_async_writer.cpp";

    auto writer_kernel_id = add_kernel(
        program,
        sender_writer_kernel_path,
        sender_worker_core_range_set,
        tt::tt_metal::WriterDataMovementConfig(sender_writer_compile_args, writer_compute_defines));

    // Reduce kernel
    auto sender_reduce_kernel_config = tt::tt_metal::ComputeConfig{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .compile_args = operations::experimental::ccl::detail::get_line_reduce_compile_args(
            input_cb_index,
            intermediate_cb_index,
            compute_output_cb_index,
            tile_granularity,
            input_tensor_B,
            slice_B,
            slice_C,
            normalized_dim,
            slice_Wt,
            runtime_rows)};

    std::string sender_reduce_kernel_path =
        normalized_dim == 0 ? "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/dim_zero_line_reduction.cpp"
                            : "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/"
                              "device/kernels/line_reduction.cpp";

    auto reduce_kernel_id =
        add_kernel(program, sender_reduce_kernel_path, sender_worker_core_range_set, sender_reduce_kernel_config);

    auto worker_core_iter = sender_worker_core_range_set.ranges().cbegin();
    auto mux_core_iter = mux_core_range_set.ranges().cbegin();
    auto termination_master_core_iter = termination_master_core_ranges.cbegin();
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const bool is_forward = dir;
            CoreCoord mux_virtual_core = {0, 0};
            if (mux_connection_valid(dir)) {
                auto mux_logical_core = *((mux_core_iter++)->begin());
                mux_virtual_core = mesh_device->worker_core_from_logical_core(mux_logical_core);
                std::vector<uint32_t> mux_rt_args = {};
                const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                if (dir) {  // forward
                    const auto dst_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                    mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args(
                        *mesh_device, src_node_id, dst_node_id, link, program, {mux_logical_core});
                } else {
                    const auto dst_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                    mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args(
                        *mesh_device, src_node_id, dst_node_id, link, program, {mux_logical_core});
                }
                set_runtime_args(program, mux_kernel_id, mux_logical_core, mux_rt_args);
            }

            auto termination_master_logical_core = *((termination_master_core_iter++)->begin());
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                auto core = *((worker_core_iter++)->begin());
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                // FWD core needs BWD core coordinate for fwd/bwd final reduction sync.
                // For final synchronization, each core needs to know the coordinate of the opposite direction's core.
                uint32_t opposite_mux_core_offset =
                    (link * num_cores_per_link) +
                    ((1 - dir) * (num_mux_cores_per_direction_per_link + num_workers_per_direction));
                uint32_t opposite_core_idx = opposite_mux_core_offset + num_mux_cores_per_direction_per_link + worker;
                auto opposite_core = all_cores[opposite_core_idx];
                auto opposite_core_coord = mesh_device->worker_core_from_logical_core(opposite_core);

                /**
                 * Every chip has a final reduction step. On the ends, there is only one input to reduce.
                 * In the middle, you must reduce from both input directions.
                 * FWD/BWD readers need to synchronize in order to avoid race conditions.
                 *
                 * We'll say that FWD always leads, then signals BWD to follow.
                 */
                const bool is_first_device_in_direction = is_forward ? is_first_chip : is_last_chip;
                const int num_targets_in_direction = is_forward ? num_targets_forward : num_targets_backward;
                // The number of reduction steps is 0 for chips on the ends, or num_targets_in_direction for chips in
                // the middle
                const int num_intermediate_reduction_steps =
                    is_first_device_in_direction ? 0 : num_targets_in_direction;
                const bool do_final_reduction = !is_first_device_in_direction;
                const int num_total_reduction_steps = num_intermediate_reduction_steps + (do_final_reduction ? 1 : 0);

                const uint32_t worker_id = (link * num_workers_per_direction) + worker;
                const uint32_t num_workers = num_links * num_workers_per_direction;
                const auto [start_tiles_read, start_tiles_to_read, start_pages_read_in_row, start_row_offset] =
                    ttnn::experimental::ccl::reduce_scatter_get_tile_offsets(
                        worker_id,
                        num_workers,
                        output_batch_num_pages,
                        output_channel_num_pages,
                        slice_Wt,
                        input_tensor_Wt,
                        normalized_dim);

                // for dim 0 scatters we process each slice in batches
                // for all other dims we process each slice in channels
                uint32_t tiles_per_worker_per_repeat = start_tiles_to_read - start_tiles_read;
                uint32_t num_repeats = (normalized_dim == 0) ? slice_B : slice_C;
                uint32_t chunks_per_sync_val =
                    chunks_per_sync.value_or(ttnn::experimental::ccl::reduce_scatter_default_chunks_per_sync(
                        topology, tiles_per_worker_per_repeat, num_repeats, tile_granularity));
                log_trace(tt::LogOp, "DEBUG: chunks_per_sync_val: {}", chunks_per_sync_val);

                // Reader RT args
                std::vector<uint32_t> reader_rt_args = {
                    fwd_bwd_semaphore_address,
                    is_forward,                    // is_forward
                    is_first_device_in_direction,  // is_first_device_in_direction
                    num_targets_in_direction,      // num_targets_in_direction
                    do_final_reduction,            // do_final_reduction
                    chunks_per_sync_val,           // chunks_per_sync
                    start_tiles_read,              // start_tiles_read
                    start_tiles_to_read,           // start_tiles_to_read
                    start_pages_read_in_row,       // start_pages_read_in_row (unused by dim0 kernel)
                    start_row_offset,              // start_row_offset (unused by dim0 kernel)
                };
                if (normalized_dim != 0) {
                    reader_rt_args.push_back(worker_id);
                    reader_rt_args.push_back(num_workers);
                }

                if (input_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(input_tensor, reader_rt_args);
                }
                if (intermediate_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(intermediate_tensor, reader_rt_args);
                }
                if (output_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(output_tensor, reader_rt_args);
                }
                set_runtime_args(program, reader_kernel_id, core, reader_rt_args);

                CoreCoord termination_master_virtual_core =
                    mesh_device->worker_core_from_logical_core(termination_master_logical_core);

                std::vector<uint32_t> writer_rt_args = {
                    virtual_core.x,  // out_ready_sem_noc0_x
                    virtual_core.y,  // out_ready_sem_noc0_y
                    fwd_bwd_semaphore_address,
                    opposite_core_coord.x,
                    opposite_core_coord.y,
                    barrier_semaphore.has_value() && !using_persistent_buffers,  // use_barrier_sem
                    is_forward,                                                  // is_forward
                    is_first_device_in_direction,                                // is_first_device_in_direction
                    num_targets_in_direction,                                    // num_targets_in_direction
                    do_final_reduction,                                          // do_final_reduction
                    chunks_per_sync_val,                                         // chunks_per_sync
                    start_pages_read_in_row,                                     // start_pages_read_in_row
                    start_row_offset,                                            // start_row_offset
                    start_tiles_read,                                            // start_tiles_read
                    start_tiles_to_read,                                         // start_tiles_to_read
                };
                if (normalized_dim != 0) {
                    writer_rt_args.push_back(worker_id);
                    writer_rt_args.push_back(num_workers);
                }
                tt::tt_metal::KernelDescriptor::RTArgList writer_args;
                writer_args.append(writer_rt_args);
                append_fabric_mux_connection_rt_args(
                    mux_connection_valid(dir),
                    mux_virtual_core,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_kernel_config,
                    core,
                    worker,
                    worker == 0,
                    termination_master_virtual_core,
                    program,
                    writer_args);
                if (intermediate_is_sharded || output_is_sharded) {
                    std::vector<uint32_t> sharding_rt_args;
                    if (intermediate_is_sharded) {
                        shard_builder::extend_sharding_run_time_args(intermediate_tensor, sharding_rt_args);
                    }
                    if (output_is_sharded) {
                        shard_builder::extend_sharding_run_time_args(output_tensor, sharding_rt_args);
                    }
                    writer_args.append(sharding_rt_args);
                }
                program.kernels[writer_kernel_id].emplace_runtime_args(core, writer_args);

                std::vector<uint32_t> reduce_rt_args = {
                    num_total_reduction_steps,
                    start_tiles_read,
                    start_tiles_to_read,
                };
                if (normalized_dim != 0) {
                    reduce_rt_args.push_back(worker_id);
                    reduce_rt_args.push_back(num_workers);
                }
                set_runtime_args(program, reduce_kernel_id, core, reduce_rt_args);
            }
        }
    }

    tt::tt_metal::KernelDescriptor::RTArgList common_args;
    append_reduce_scatter_common_args(
        common_args,
        /*is_ring=*/false,
        barrier_semaphore,
        semaphore,
        input_tensor,
        intermediate_tensor,
        output_tensor,
        std::nullopt);
    program.kernels[reader_kernel_id].emplace_common_runtime_args(common_args);
    program.kernels[writer_kernel_id].emplace_common_runtime_args(common_args);
    program.kernels[reduce_kernel_id].emplace_common_runtime_args(common_args);
    return ReduceScatterDescriptorArtifacts{
        .reader_kernel_index = reader_kernel_id,
        .writer_kernel_index = writer_kernel_id,
        .reduce_kernel_index = reduce_kernel_id,
    };
}

}  // namespace ttnn

// Implementations for the prim namespace - wrappers to ttnn namespace functions
namespace ttnn::experimental::prim {

ReduceScatterDescriptorArtifacts build_ring_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<RingReduceScatterL1Stream>& l1_stream) {
    return ::ttnn::build_ring_reduce_scatter_minimal_async_program_descriptor(
        desc,
        input_tensor,
        intermediate_tensor,
        penult_intermediate_tensor,
        sender_device_coord,
        forward_coord,
        backward_coord,
        output_tensor,
        dim,
        num_links,
        ring_size,
        ring_index,
        topology,
        semaphore,
        barrier_semaphore,
        using_persistent_buffers,
        sub_device_id,
        fused_op_signaler,
        chunks_per_sync,
        num_workers_per_direction_opt,
        num_buffers_per_channel,
        core_grid_offset,
        compute_kernel_config,
        l1_stream);
}

void apply_ring_reduce_scatter_semaphore_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    ::ttnn::apply_ring_reduce_scatter_semaphore_args(program, artifacts, barrier_semaphore, semaphore);
}

ReduceScatterDescriptorArtifacts build_line_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    return ::ttnn::build_line_reduce_scatter_minimal_async_program_descriptor(
        desc,
        input_tensor,
        intermediate_tensor,
        penult_intermediate_tensor,
        sender_device_coord,
        forward_coord,
        backward_coord,
        output_tensor,
        dim,
        num_links,
        ring_size,
        ring_index,
        topology,
        semaphore,
        barrier_semaphore,
        using_persistent_buffers,
        sub_device_id,
        fused_op_signaler,
        chunks_per_sync,
        num_workers_per_direction_opt,
        num_buffers_per_channel,
        core_grid_offset,
        compute_kernel_config);
}

namespace {

// Kernel indices of the reader and writer in each per-coordinate descriptor. A Program built from the descriptor
// uses the same indices as kernel handles; the cache-hit overrides rely on that to find the common args, and the
// factories check it against what the builders return.
constexpr ReduceScatterDescriptorArtifacts kRingReduceScatterKernels{
    .reader_kernel_index = 0, .writer_kernel_index = 1};
// The line builder adds the fabric mux kernel first.
constexpr ReduceScatterDescriptorArtifacts kLineReduceScatterKernels{
    .reader_kernel_index = 1, .writer_kernel_index = 2, .reduce_kernel_index = 3};

void check_reduce_scatter_kernels(
    const ReduceScatterDescriptorArtifacts& built, const ReduceScatterDescriptorArtifacts& expected) {
    TT_FATAL(
        built.reader_kernel_index == expected.reader_kernel_index &&
            built.writer_kernel_index == expected.writer_kernel_index &&
            built.reduce_kernel_index == expected.reduce_kernel_index,
        "reduce_scatter_minimal_async: expected reader/writer kernels {}/{} in the descriptor, got {}/{}; the "
        "cache-hit override depends on them",
        expected.reader_kernel_index,
        expected.writer_kernel_index,
        built.reader_kernel_index,
        built.writer_kernel_index);
}

// Contiguous staging layout only: the penult intermediate the 2nd-last iteration stages one direction's contribution
// into, instead of scatter-writing it directly into the tiled output tensor. compute_output_specs declares it as a
// third output on exactly the configurations that use it (and create_output_tensors either allocates it or adopts the
// caller's persistent buffer), so its presence is the signal that the contiguous layout is in play; the factory
// never allocates it. Absent on the tiled layout (Linear, Ring with scatter dim 0, or a caller-provided input-shaped
// intermediate). See rs-contiguous-interm-design.
std::optional<Tensor> ring_penult_intermediate(const std::vector<Tensor>& tensor_return_value) {
    return tensor_return_value.size() > 2 ? std::optional<Tensor>(tensor_return_value.at(2)) : std::nullopt;
}

template <typename DescriptorBuilder>
tt::tt_metal::WorkloadDescriptor build_workload_descriptor(
    DescriptorBuilder build_program_descriptor,
    const ReduceScatterDescriptorArtifacts& expected_kernels,
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& input_tensor = tensor_args.input_tensor;
    auto& intermediate_tensor = tensor_return_value.at(0);
    auto& output_tensor = tensor_return_value.at(1);

    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        const auto forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
        const auto backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
        TT_FATAL(forward_coord.has_value() || backward_coord.has_value(), "forward_coord or backward_coord is null");

        const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            input_tensor, coord, operation_attributes.cluster_axis);

        std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> fused_op_signaler = std::nullopt;
        tt::tt_metal::ProgramDescriptor desc;
        const auto kernels = build_program_descriptor(
            desc,
            input_tensor,
            intermediate_tensor,
            penult_intermediate_tensor,
            coord,
            forward_coord,
            backward_coord,
            output_tensor,
            operation_attributes.dim,
            operation_attributes.num_links,
            operation_attributes.ring_size,
            ring_index,
            operation_attributes.topology,
            operation_attributes.semaphore,
            operation_attributes.barrier_semaphore,
            operation_attributes.using_persistent_buffers,
            operation_attributes.sub_device_id,
            fused_op_signaler,
            operation_attributes.chunks_per_sync,
            operation_attributes.num_workers_per_link,
            operation_attributes.num_buffers_per_channel,
            CoreCoord(0, 0),
            operation_attributes.compute_kernel_config);
        check_reduce_scatter_kernels(kernels, expected_kernels);
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return workload;
}

}  // namespace

tt::tt_metal::WorkloadDescriptor RingReduceScatterProgramFactory::create_workload_descriptor(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    return build_workload_descriptor(
        [](auto&&... args) {
            return ttnn::experimental::prim::build_ring_reduce_scatter_minimal_async_program_descriptor(
                std::forward<decltype(args)>(args)...);
        },
        kRingReduceScatterKernels,
        operation_attributes,
        tensor_args,
        tensor_return_value,
        ring_penult_intermediate(tensor_return_value),
        tensor_coords);
}

void RingReduceScatterProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    // The penult intermediate is reallocated per invocation like the intermediate, so it is re-published too.
    ::ttnn::apply_reduce_scatter_common_args(
        program,
        kRingReduceScatterKernels,
        /*is_ring=*/true,
        operation_attributes.barrier_semaphore,
        operation_attributes.semaphore,
        tensor_args.input_tensor,
        tensor_return_value.at(0),
        tensor_return_value.at(1),
        ring_penult_intermediate(tensor_return_value));
}

tt::tt_metal::WorkloadDescriptor LineReduceScatterProgramFactory::create_workload_descriptor(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    return build_workload_descriptor(
        build_line_reduce_scatter_minimal_async_program_descriptor,
        kLineReduceScatterKernels,
        operation_attributes,
        tensor_args,
        tensor_return_value,
        /*penult_intermediate_tensor=*/std::nullopt,
        tensor_coords);
}

void LineReduceScatterProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    TT_FATAL(
        operation_attributes.topology == ttnn::ccl::Topology::Linear,
        "LineReduceScatterProgramFactory expects Linear topology");
    ::ttnn::apply_reduce_scatter_common_args(
        program,
        kLineReduceScatterKernels,
        /*is_ring=*/false,
        operation_attributes.barrier_semaphore,
        operation_attributes.semaphore,
        tensor_args.input_tensor,
        tensor_return_value.at(0),
        tensor_return_value.at(1),
        /*penult=*/std::nullopt);
}

}  // namespace ttnn::experimental::prim
