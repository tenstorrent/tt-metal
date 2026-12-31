// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/matmul/device/utilities/matmul_utilities.hpp"

#include <algorithm>
#include <set>

#include "tt-metalium/mesh/allocator.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include "tt-metalium/utils/work_split.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include <internal/mesh_device.hpp>

namespace ttnn::operations::experimental::quasar::matmul::utilities {

uint32_t get_estimated_size_of_cbs(
    uint32_t per_core_M,
    uint32_t per_core_N,
    uint32_t in0_block_w,
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const bool transpose_a,
    const bool /*transpose_b*/,
    uint32_t interm_single_tile_size,
    uint32_t bias_single_tile_size) {
    // Circular Buffer sizes:
    // src0   CB: per_core_M * in0_block_w * 2 (for double buffer)
    // src1   CB: per_core_N * in0_block_w * 2 (for double buffer)
    // interm CB: per_core_M * per_core_N * interm_single_tile_size
    // out    CB: per_core_M * per_core_N
    // bias   CB: per_core_N
    // Ignore optional intermediate CB because not needed when need to create a
    // program config.
    tt::DataFormat in0_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_a.dtype());
    tt::DataFormat in1_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_b.dtype());
    uint32_t in0_single_tile_size = tt::tile_size(in0_data_format);  // use as estimate for output as well
    uint32_t in1_single_tile_size = tt::tile_size(in1_data_format);
    uint32_t output_single_tile_size = in0_single_tile_size;
    uint32_t in2_block_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    if (input_tensor_a.is_sharded()) {
        auto* in0_buffer = input_tensor_a.buffer();
        const auto in0_tile = utilities::get_matmul_tile(input_tensor_a, transpose_a);
        in0_shard_width_in_tiles = in0_buffer->shard_spec().shape()[1] / in0_tile.get_width();
    }
    in2_block_tiles = per_core_M * in0_shard_width_in_tiles;

    // Calculate individual buffer sizes in bytes - use constant for buffering depth
    uint32_t in0_size = per_core_M * in0_block_w * MCAST_INPUT_BUFFERING_DEPTH * in0_single_tile_size;
    uint32_t in1_size = per_core_N * in0_block_w * MCAST_INPUT_BUFFERING_DEPTH * in1_single_tile_size;
    uint32_t out_size = per_core_M * per_core_N * output_single_tile_size;
    uint32_t in2_size = in2_block_tiles * in0_single_tile_size;
    uint32_t interm_size = per_core_M * per_core_N * interm_single_tile_size;
    uint32_t bias_size = per_core_N * bias_single_tile_size;

    uint32_t in0_transpose_size = 0;
    if (transpose_a) {
        // An extra intermediate CB (c_10) is needed to hold the transposed A data
        in0_transpose_size = input_tensor_a.is_sharded() ? in2_size : in0_size;
    }
    return in0_size + in1_size + out_size + interm_size + bias_size + in2_size + in0_transpose_size;
}

uint32_t estimate_interm_tile_size(
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const tt::tt_metal::DataType output_dtype) {
    if (get_fp32_dest_acc_en(compute_kernel_config)) {
        return tt::tile_size(tt::DataFormat::Float32);
    }
    uint32_t result = tt::tile_size(tt::DataFormat::Float16_b);  // packer l1 acc
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_dtype);
    uint32_t output_tile_size = tt::tile_size(output_data_format);
    result = std::max(output_tile_size, result);
    return result;
}

tt::DataFormat get_interm_data_format(bool packer_l1_acc_en, bool fp32_dest_acc_en, tt::DataFormat output_data_format) {
    if (fp32_dest_acc_en) {
        return tt::DataFormat::Float32;
    }
    if (packer_l1_acc_en) {
        return tt::DataFormat::Float16_b;
    }
    switch (output_data_format) {
        case tt::DataFormat::MxFp8R:
        case tt::DataFormat::MxFp8P:
        case tt::DataFormat::MxFp6R:
        case tt::DataFormat::MxFp6P:
        case tt::DataFormat::MxFp4:
        case tt::DataFormat::MxInt8:
        case tt::DataFormat::MxInt4:
        case tt::DataFormat::MxInt2: return tt::DataFormat::Float16_b;
        default: return output_data_format;
    }
}

uint32_t get_interleaved_tile_stride(const tt::tt_metal::distributed::MeshDevice& device, uint32_t tile_size) {
    // NOC_DRAM_READ_ALIGNMENT_BYTES (noc_parameters.h), which the readers use. Hal::get_read_alignment is not
    // reachable from TTNN (all_gather / concat note the same gap); Quasar is the one architecture whose NOC reads
    // at a finer grain than its DRAM allocation alignment.
    const uint32_t noc_dram_read_alignment =
        device.arch() == tt::ARCH::QUASAR ? 1
                                          : tt::tt_metal::experimental::get_device_properties(device).dram_alignment();
    return tt::align(tile_size, noc_dram_read_alignment);
}

uint32_t get_compute_num_threads(
    tt::ARCH arch, bool untilize_into_dfb, bool in0_transpose_tile, std::initializer_list<uint32_t> shared_ring_tiles) {
    return arch == tt::ARCH::QUASAR && !untilize_into_dfb && !in0_transpose_tile
               ? engines_for_shared_rings(4, shared_ring_tiles)
               : 1;
}

uint32_t engines_for_shared_rings(uint32_t engines, std::initializer_list<uint32_t> shared_ring_tiles) {
    return std::ranges::all_of(shared_ring_tiles, [](uint32_t tiles) { return tiles <= QUASAR_SHARED_RING_MAX_TILES; })
               ? engines
               : 1;
}

void bind_compute_engines(
    tt::tt_metal::KernelSpec& compute,
    uint32_t num_threads,
    const tt::tt_metal::DFBSpecName& out_dfb,
    uint32_t out_subblock_num_tiles) {
    if (num_threads == 1) {
        return;
    }
    compute.num_threads = num_threads;
    for (auto& binding : compute.dfb_bindings) {
        if (binding.endpoint_type == tt::tt_metal::DFBEndpointType::CONSUMER) {
            binding.access_pattern = tt::tt_metal::DFBAccessPattern::ALL;
        } else if (binding.dfb_spec_name == out_dfb) {
            binding.access_pattern = tt::tt_metal::DFBAccessPattern::BLOCKED;
            binding.block_size = out_subblock_num_tiles;
        }
    }
}

namespace m2 = tt::tt_metal;
using namespace mcast_names;

m2::KernelSpec::CompilerOptions::Defines to_m2_defines(const std::map<std::string, std::string>& m) {
    m2::KernelSpec::CompilerOptions::Defines result;
    for (const auto& [k, v] : m) {
        result.insert({k, v});
    }
    return result;
}

m2::KernelSpec make_mcast_compute_kernel(
    uint32_t in0_block_w,
    uint32_t in0_num_subblocks,
    uint32_t in0_block_num_tiles,
    uint32_t in0_subblock_num_tiles,
    uint32_t in1_num_subblocks,
    uint32_t in1_block_num_tiles,
    uint32_t in1_per_core_w,
    uint32_t num_blocks,
    uint32_t out_num_blocks_x,
    uint32_t out_num_blocks_y,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_subblock_num_tiles,
    uint32_t batch,
    uint32_t out_block_tiles,
    bool untilize_out,
    bool in0_transpose_tile,
    bool has_bias,
    uint32_t bias_ntiles,
    bool row_broadcast_bias,
    const std::map<std::string, std::string>& mm_kernel_defines,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& fused_activation,
    const m2::ComputeHardwareConfig& compute_hw_config,
    uint32_t num_threads,
    bool in0_resident,
    bool out_resident,
    bool partials_on_out) {
    auto defines = to_m2_defines(mm_kernel_defines);
    std::vector<m2::DFBBinding> dfb_bindings = {m2::ConsumerOf(RO_IN1_DFB, "cb_in1")};
    std::vector<m2::TensorBinding> tensor_bindings;
    if (in0_resident) {
        defines.insert({"IN0_RESIDENT", "1"});
        tensor_bindings.push_back(m2::TensorBinding{.tensor_parameter_name = RO_IN0_TENSOR, .accessor_name = "in0"});
    } else {
        dfb_bindings.push_back(m2::ConsumerOf(RO_IN0_DFB, "cb_in0"));
    }
    if (out_resident) {
        defines.insert({"OUT_RESIDENT", "1"});
        tensor_bindings.push_back(m2::TensorBinding{.tensor_parameter_name = RO_OUT_TENSOR, .accessor_name = "out"});
    } else {
        dfb_bindings.push_back(m2::ProducerOf(RO_OUT_DFB, "cb_out"));
    }
    std::vector<m2::ScratchpadBinding> scratchpad_bindings;
    if (partials_on_out) {
        defines.insert({"PARTIALS_ON_OUT", "1"});
    } else {
        scratchpad_bindings.push_back(
            m2::ScratchpadBinding{.scratchpad_spec_name = RO_INTERM0_SCRATCH, .accessor_name = "cb_intermed0"});
    }
    if (has_bias) {
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_BIAS_DFB, .accessor_name = "cb_bias", .endpoint_type = m2::DFBEndpointType::CONSUMER});
    }
    if (in0_transpose_tile) {
        // The compute kernel both produces (transposes into) and consumes the transposed in0 DFB.
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_IN0_TRANSPOSE_DFB,
            .accessor_name = "cb_in0_transposed",
            .endpoint_type = m2::DFBEndpointType::PRODUCER});
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_IN0_TRANSPOSE_DFB,
            .accessor_name = "cb_in0_transposed",
            .endpoint_type = m2::DFBEndpointType::CONSUMER});
    }

    m2::KernelSpec::CompileTimeArgs cta = {
        {"in0_block_w", in0_block_w},
        {"in0_num_subblocks", in0_num_subblocks},
        {"in0_block_num_tiles", in0_block_num_tiles},
        {"in0_subblock_num_tiles", in0_subblock_num_tiles},
        {"in1_num_subblocks", in1_num_subblocks},
        {"in1_block_num_tiles", in1_block_num_tiles},
        {"in1_block_w", in1_per_core_w},
        {"num_blocks_inner_dim", num_blocks},
        {"num_blocks_w_dim", out_num_blocks_x},
        {"num_blocks_h_dim", out_num_blocks_y},
        {"out_subblock_h", out_subblock_h},
        {"out_subblock_w", out_subblock_w},
        {"out_subblock_num_tiles", out_subblock_num_tiles},
        {"batch", batch},
        {"out_block_num_tiles", out_block_tiles},
        {"untilize_out", (uint32_t)untilize_out},
        {"get_batch_from_reader", 0u},
        {"bias_ntiles", bias_ntiles},
    };
    if (has_bias) {
        cta.insert({"row_broadcast_bias", row_broadcast_bias ? 1u : 0u});
    }
    if (mm_kernel_defines.contains("SFPU_ACTIVATION")) {
        const auto params = get_activation_params(fused_activation.value());
        cta.insert({"activation_type", static_cast<uint32_t>(params.type)});
        cta.insert({"activation_param0", params.param0});
        cta.insert({"activation_param1", params.param1});
        cta.insert({"activation_param2", params.param2});
    }

    // The matmul compute reads every input it consumes (in0, in1, bias, transposed in0) through SrcA/SrcB.
    // With 32-bit Dest, Metal 2.0 needs an explicit unpack mode for each Float32 one, so state UnpackToSrc
    // (the TT-1.x default) for all of them.
    auto hw_config = compute_hw_config;
    for (const auto& binding : dfb_bindings) {
        if (binding.endpoint_type == m2::DFBEndpointType::CONSUMER) {
            hw_config.unpack_modes.emplace(binding.dfb_spec_name, m2::UnpackMode::UnpackToSrc);
        }
    }

    m2::KernelSpec compute{
        .unique_id = RO_COMPUTE_KERNEL,
        .source = std::filesystem::path(COMPUTE_KERNEL_PATH),
        .compiler_options = {.defines = std::move(defines)},
        .dfb_bindings = std::move(dfb_bindings),
        .semaphore_bindings = {m2::SemaphoreBinding{.semaphore_spec_name = RO_PACKED_SEM, .accessor_name = "packed"}},
        .scratchpad_bindings = std::move(scratchpad_bindings),
        .tensor_bindings = std::move(tensor_bindings),
        .compile_time_args = std::move(cta),
        .hw_config = std::move(hw_config),
    };
    bind_compute_engines(compute, num_threads, RO_OUT_DFB, out_subblock_num_tiles);
    return compute;
}

m2::Group<m2::ScratchpadSpec> make_partials_scratchpad(
    const m2::ScratchpadSpecName& name,
    bool partials_on_out,
    bool packs_partials,
    uint32_t tiles,
    uint32_t tile_size,
    tt::DataFormat format,
    const tt::tt_metal::Tile& tile) {
    if (partials_on_out) {
        return {};
    }
    return {m2::ScratchpadSpec{
        .unique_id = name,
        .size_per_node = (packs_partials ? tiles : 1) * tile_size,
        .data_format_metadata = format,
        .tile_format_metadata = tile,
    }};
}

m2::SemaphoreSpec make_packed_semaphore(const m2::SemaphoreSpecName& name, const m2::CoreRangeSet& nodes) {
    m2::SemaphoreSpec packed{.unique_id = name, .target_nodes = nodes};
    packed.advanced_options.max_value = 1;
    return packed;
}

uint32_t get_max_l1_space(const ttnn::Tensor& input_tensor_a) {
    auto* device = input_tensor_a.device();
    auto lowest_address = device->lowest_occupied_compute_l1_address();
    uint32_t max_l1_space = lowest_address.has_value() ? lowest_address.value() : device->l1_size_per_core();
    max_l1_space = max_l1_space - device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    return max_l1_space;
}

bool is_input_batched(const ttnn::Shape& shape) {
    if (shape.rank() < 2) [[unlikely]] {
        return false;
    }

    auto is_batched = false;
    for (auto i = 0; i < shape.rank() - 2; ++i) {
        if (shape[i] > 1) {
            is_batched = true;
            break;
        }
    }
    return is_batched;
}

std::optional<ttnn::operations::unary::UnaryWithParam> get_fused_activation(
    const std::optional<const Activation>& activation) {
    if (!activation.has_value()) {
        return std::nullopt;
    }
    const auto& act = activation.value();
    if (std::holds_alternative<std::string>(act)) {
        return ttnn::operations::unary::utils::string_to_unary_with_param(std::get<std::string>(act));
    }
    return std::get<ttnn::operations::unary::UnaryWithParam>(act);
}

ttnn::Shape compute_matmul_output_shape(
    const Tensor& input_tensor_a, const Tensor& input_tensor_b, bool transpose_a, bool transpose_b) {
    const auto& input_shape_a = get_matmul_tensor_logical_shape(input_tensor_a, transpose_a);
    const auto& input_shape_b = get_matmul_tensor_logical_shape(input_tensor_b, transpose_b);

    const auto a_rank = input_shape_a.rank();
    const auto b_rank = input_shape_b.rank();

    // Rank difference will be used to align batch dimensions
    const int32_t out_rank = std::max<int32_t>(a_rank, b_rank) - (a_rank == 1 || b_rank == 1);
    const int32_t rank_difference = std::max<int32_t>(0, out_rank - a_rank);

    // Initialize output shape based on the tensor with higher rank
    ttnn::Shape output_shape = (b_rank > a_rank) ? input_shape_b : input_shape_a;

    // Handle batch dimensions for the case where b_rank > a_rank
    for (auto index = 0; index < rank_difference; ++index) {
        TT_FATAL(input_shape_b[index] == 1, "When in1 rank greater than in0 rank front dimensions need to be 1");
        output_shape[index] = input_shape_b[index];
    }

    // Copy dimensions from input_shape_a except the last one
    for (auto index = 0; index < a_rank - 1; ++index) {
        output_shape[rank_difference + index] = input_shape_a[index];
    }

    // The last dimension comes from input_tensor_b
    output_shape[-1] = input_shape_b[-1];

    // Handle the vector matmul case: if a_rank == 1, remove the second-to-last dimension
    if (a_rank == 1 && output_shape.rank() > 1) [[unlikely]] {
        ttsl::SmallVector<uint32_t> new_shape(output_shape.rank() - 1);
        // Copy all elements except the second-to-last dimension
        size_t dst_idx = 0;
        for (size_t src_idx = 0; src_idx < output_shape.rank(); ++src_idx) {
            if (src_idx != output_shape.rank() - 2) {
                new_shape[dst_idx++] = output_shape[src_idx];
            }
        }
        output_shape = ttnn::Shape(new_shape);
    }

    // Handle the case where b_rank == 1, remove the last dimension
    if (b_rank == 1) [[unlikely]] {
        ttsl::SmallVector<uint32_t> new_shape(output_shape.rank() - 1);
        for (auto index = 0; index < output_shape.rank() - 1; ++index) {
            new_shape[index] = output_shape[index];
        }
        output_shape = ttnn::Shape(new_shape);
    }

    // Optimization: Reuse input A (in0) across batches when A's batch dimension is 1
    // and B's batch dimension is > 1. For matmul shapes BxHaxMxK / BxHbxKxN where Ha=1 and Hb>1,
    // the same A tensor can be reused for each batch element of B rather than reading A repeatedly.
    // Restrict to rank-4 tensors to ensure dim 1 is correctly identified as the batch dimension
    // and to prevent out-of-bounds indexing with lower-rank shapes.
    if (a_rank == 4 && b_rank == 4 && input_shape_a[1] == 1 && input_shape_b[1] > 1) {
        output_shape[1] = input_shape_b[1];
    }
    return output_shape;
}

ttnn::Shape compute_matmul_with_bias_output_shape(const ttnn::Shape& matmul_shape, const ttnn::Shape& bias_shape) {
    int rank_a = static_cast<int>(matmul_shape.rank());
    int rank_b = static_cast<int>(bias_shape.rank());
    int max_rank = std::max(rank_a, rank_b);

    std::vector<uint32_t> result_shape(max_rank);

    for (int i = 0; i < max_rank; ++i) {
        int idx_a = rank_a - max_rank + i;
        int idx_b = rank_b - max_rank + i;

        uint32_t dim_a = (idx_a >= 0) ? matmul_shape[idx_a] : 1;
        uint32_t dim_b = (idx_b >= 0) ? bias_shape[idx_b] : 1;

        TT_FATAL(dim_a == dim_b || dim_a == 1 || dim_b == 1, "Broadcast error: Invalid dimension");

        result_shape[i] = std::max(dim_a, dim_b);
    }

    return ttnn::Shape(result_shape);
}

tt::tt_metal::Tile get_output_tile(
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<const tt::tt_metal::Tile>& optional_output_tensor_tile) {
    using namespace tt;
    if (output_tile.has_value() or optional_output_tensor_tile.has_value()) {
        TT_FATAL(
            !(optional_output_tensor_tile.has_value() && output_tile.has_value()),
            "Matmul cannot have both an output_tile and an optional_output_tensor. Configure the tile type of the "
            "output tensor instead if both are required.");
        const auto& override_output_tile =
            output_tile.has_value() ? output_tile.value() : optional_output_tensor_tile.value();
        const auto& out_tile_shape = override_output_tile.get_tile_shape();

        const uint32_t in0_tile_h = in0_tile.get_height();
        const uint32_t in1_tile_w = in1_tile.get_width();

        TT_FATAL(out_tile_shape[1] > 0, "the override output tile width needs to be greater than zero");
        TT_FATAL(
            out_tile_shape[1] % in1_tile_w == 0,
            "the override output tile width ({}) must be a multiple of in1 tile width ({})",
            out_tile_shape[1],
            in1_tile_w);
        TT_FATAL(out_tile_shape[0] > 0, "the override output tile height needs to be greater than zero");
        TT_FATAL(
            out_tile_shape[0] == in0_tile_h,
            "the override output tile height ({}) must equal to the in0 tile height ({})",
            out_tile_shape[0],
            in0_tile_h);
        if (out_tile_shape[1] != in1_tile_w) {
            TT_FATAL(
                out_tile_shape[0] <= constants::FACE_HEIGHT,
                "the override output tile height ({}) must equal or less to face height ({})",
                out_tile_shape[0],
                constants::FACE_HEIGHT);
        }
        if (!output_mem_config.is_sharded()) {
            TT_FATAL(
                out_tile_shape[1] == in1_tile_w,
                "the override output tile width ({}) must equal the in0 tile width ({})",
                out_tile_shape[1],
                in1_tile_w);
        }

        return override_output_tile;
    }
    return tt::tt_metal::Tile({in0_tile.get_height(), in1_tile.get_width()});
}

tt::tt_metal::Tile get_matmul_tile(const Tensor& input_tensor, bool transpose) {
    auto curr_tile = input_tensor.tensor_spec().tile();
    if (!transpose) {
        return curr_tile;
    }

    // If the tile is already transposed and we are asked to transpose it again,
    // the result should be the original orientation (double-transpose cancels out).
    // Therefore, we negate the transpose flag.
    const auto transpose_was_set = curr_tile.get_transpose_of_faces();
    TT_FATAL(
        (!transpose_was_set) || curr_tile.get_transpose_within_face(),
        "The tile spec must have both transpose_within_face {} and transpose_of_faces {} set or neither set",
        curr_tile.get_transpose_within_face(),
        curr_tile.get_transpose_of_faces());
    return tt::tt_metal::Tile({curr_tile.get_width(), curr_tile.get_height()}, !transpose_was_set);
}

void validate_matmul_reuse_work_split(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const ttnn::Shape& a_shape_padded,
    const ttnn::Shape& b_shape_padded,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const MatmulMultiCoreReuseProgramConfig& program_config,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& core_range_set) {
    const uint32_t B = ttnn::get_batch_size(a_shape_padded);
    const uint32_t Mt = get_M_dim(a_shape_padded, in0_tile, false);
    const uint32_t Nt = get_N_dim(b_shape_padded, in1_tile);
    const uint32_t per_core_M = program_config.per_core_M;
    const uint32_t per_core_N = program_config.per_core_N;
    TT_FATAL((B * Mt) % per_core_M == 0, "B * Mt ({}) must be divisible by per_core_M ({})", B * Mt, per_core_M);
    TT_FATAL(Nt % per_core_N == 0, "Nt ({}) must be divisible by per_core_N ({})", Nt, per_core_N);
    const uint32_t num_output_blocks_total = (B * Mt / per_core_M) * (Nt / per_core_N);
    TT_FATAL(
        num_output_blocks_total > 0,
        "matmul reuse produced zero output blocks (B={}, Mt={}, Nt={}, per_core_M={}, per_core_N={})",
        B,
        Mt,
        Nt,
        per_core_M,
        per_core_N);

    std::optional<tt::tt_metal::ShardSpec> shard_spec = std::nullopt;
    if (input_tensor_a.is_sharded()) {
        shard_spec = input_tensor_a.shard_spec().value();
    } else if (input_tensor_b.is_sharded()) {
        shard_spec = input_tensor_b.shard_spec().value();
    } else if (
        output_mem_config.is_sharded() && output_mem_config.buffer_type() != tt::tt_metal::BufferType::DRAM &&
        output_mem_config.shard_spec().has_value()) {
        shard_spec = output_mem_config.shard_spec().value();
    }

    uint32_t num_cores = 0;
    if (shard_spec.has_value()) {
        num_cores = shard_spec->grid.num_cores();
    } else if (core_range_set.has_value()) {
        std::tie(num_cores, std::ignore, std::ignore, std::ignore, std::ignore, std::ignore) =
            tt::tt_metal::split_work_to_cores(core_range_set.value(), num_output_blocks_total);
    } else {
        const tt::tt_metal::CoreCoord grid = program_config.compute_with_storage_grid_size;
        std::tie(num_cores, std::ignore, std::ignore, std::ignore, std::ignore, std::ignore) =
            tt::tt_metal::split_work_to_cores(grid, num_output_blocks_total);
    }

    TT_FATAL(
        num_cores > 0,
        "matmul reuse requires at least one active core, got 0 (num_output_blocks_total={})",
        num_output_blocks_total);
    const uint32_t num_evenly_divided_output_blocks = num_output_blocks_total / num_cores;
    TT_FATAL(
        num_evenly_divided_output_blocks > 0,
        "num_output_blocks_total ({}) must be >= num_cores ({}); some cores would have no work",
        num_output_blocks_total,
        num_cores);
}

}  // namespace ttnn::operations::experimental::quasar::matmul::utilities

namespace ttnn::prim::qsr::dram_sharded_helpers {

tt::tt_metal::IDevice* get_device_for_dram_banks(const ttnn::Tensor& a, const ttnn::MeshCoordinate& coord) {
    ttnn::distributed::MeshDevice* device = a.device();
    const ttnn::distributed::MeshDeviceView& view = device->get_view();
    if (!view.contains(coord) || !view.is_local(coord)) {
        return device;
    }
    return tt::tt_metal::internal::get_device(*a.device(), coord);
}

void get_max_page_size_and_num_pages(
    const tt::tt_metal::distributed::MeshDevice& /*device*/,
    uint32_t num_tiles,
    uint32_t tile_size,
    uint32_t& page_size,
    uint32_t& num_pages) {
    uint64_t total_size = static_cast<uint64_t>(num_tiles) * tile_size;

    // NOC_MAX_BURST_SIZE from the architecture's noc_parameters.h, via the HAL:
    // Wormhole = 8192, Blackhole = 16384, Quasar = 65536.
    const uint32_t noc_max_page_size = tt::tt_metal::hal::get_noc_max_burst_size_bytes();

    page_size = (noc_max_page_size / tile_size) * tile_size;
    while (total_size % page_size != 0 && page_size >= tile_size) {
        page_size -= tile_size;
    }
    num_pages = total_size / page_size;
}

void move_common_entries(
    std::vector<tt::tt_metal::CoreCoord>& v1,
    std::vector<tt::tt_metal::CoreCoord>& v2,
    std::vector<tt::tt_metal::CoreCoord>& commons) {
    for (const tt::tt_metal::CoreCoord& item : v2) {
        if (std::find(v1.begin(), v1.end(), item) != v1.end()) {
            commons.push_back(item);
        }
    }

    for (const tt::tt_metal::CoreCoord& item : commons) {
        v2.erase(std::remove(v2.begin(), v2.end(), item), v2.end());
    }
}

void get_optimal_dram_bank_to_reader_assignment(
    const tt::tt_metal::distributed::MeshDevice& device,
    std::vector<tt::tt_metal::CoreCoord>& all_worker_cores_ordered,
    tt::tt_metal::CoreRangeSet& all_worker_cores,
    tt::tt_metal::NOC noc) {
    all_worker_cores_ordered = device.get_optimal_dram_bank_to_logical_worker_assignment(noc);
    std::set<tt::tt_metal::CoreRange> all_cores_set;
    for (const auto& worker_core : all_worker_cores_ordered) {
        all_cores_set.insert(tt::tt_metal::CoreRange(worker_core));
    }
    all_worker_cores = tt::tt_metal::CoreRangeSet(all_cores_set);
}
}  // namespace ttnn::prim::qsr::dram_sharded_helpers
