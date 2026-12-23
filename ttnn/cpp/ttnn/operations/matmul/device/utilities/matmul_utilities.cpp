// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/matmul/device/utilities/matmul_utilities.hpp"

#include <algorithm>
#include <numeric>
#include <limits>
#include <set>

#include "tt-metalium/mesh/allocator.hpp"
#include "tt-metalium/workload/specification/kernel_spec.hpp"
#include "tt-metalium/experimental/device.hpp"
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include "tt-metalium/discovery/hal.hpp"
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "tt-metalium/utils/work_split.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include <internal/mesh_device.hpp>

namespace ttnn::operations::matmul::utilities {

bool fused_bias_sharded_like_dram_width_sharded_in1(
    const tt::tt_metal::TensorSpec& bias_spec, const tt::tt_metal::TensorSpec& in1_spec) {
    const auto is_dram_width_sharded = [](const tt::tt_metal::MemoryConfig& memory_config) {
        return memory_config.buffer_type() == tt::tt_metal::BufferType::DRAM &&
               memory_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED &&
               memory_config.shard_spec().has_value();
    };
    if (!is_dram_width_sharded(bias_spec.memory_config()) || !is_dram_width_sharded(in1_spec.memory_config())) {
        return false;
    }
    const auto& bias_shard_spec = bias_spec.memory_config().shard_spec().value();
    const auto& in1_shard_spec = in1_spec.memory_config().shard_spec().value();
    return bias_shard_spec.grid == in1_shard_spec.grid && bias_shard_spec.orientation == in1_shard_spec.orientation &&
           bias_shard_spec.shape[1] == in1_shard_spec.shape[1] &&
           bias_spec.tile().get_width() == in1_spec.tile().get_width();
}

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

uint32_t get_max_l1_space(const ttnn::Tensor& input_tensor_a) {
    return static_cast<uint32_t>(ttnn::operations::core::available_program_l1_capacity(input_tensor_a.device()));
}

uint32_t get_fixed_l1_budget(const ttnn::Tensor& input_tensor_a) {
    const auto* device = input_tensor_a.device();
    // available_program_l1_capacity with nothing occupied: the lowest occupied address is the end of L1
    return static_cast<uint32_t>(ttnn::operations::core::available_program_l1_capacity(
        device->l1_size_per_core(),
        device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
        device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1)));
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
        TT_FATAL(
            a_rank > 1 || input_shape_b[index] == 1,
            "When in1 rank greater than in0 rank front dimensions need to be 1");
        output_shape[index] = input_shape_b[index];
    }

    // Copy dimensions from input_shape_a except the last one
    for (auto index = 0; index < a_rank - 1; ++index) {
        output_shape[rank_difference + index] = input_shape_a[index];
    }

    // Torch-style batch broadcasting: batch dims align from the right, and a size-1 dim takes the other's size.
    if (a_rank >= 2 && b_rank >= 2) {
        const auto batch_dims = get_output_batch_dims(input_shape_a, input_shape_b);
        for (size_t index = 0; index < batch_dims.size(); ++index) {
            output_shape[index] = batch_dims[index];
        }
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

ttsl::SmallVector<uint32_t> get_output_batch_dims(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape) {
    const auto batch_rank = [](const ttnn::Shape& shape) -> size_t { return shape.rank() > 2 ? shape.rank() - 2 : 0; };
    const size_t rank = std::max(batch_rank(a_shape), batch_rank(b_shape));
    // A shape with fewer batch dims reads as size 1 in the leading ones.
    const auto batch_dim = [&](const ttnn::Shape& shape, size_t index) -> uint32_t {
        const size_t missing = rank - batch_rank(shape);
        return index < missing ? 1u : shape[static_cast<int>(index - missing)];
    };
    ttsl::SmallVector<uint32_t> dims(rank);
    for (size_t index = 0; index < rank; ++index) {
        const uint32_t a_dim = batch_dim(a_shape, index);
        const uint32_t b_dim = batch_dim(b_shape, index);
        TT_FATAL(
            a_dim == b_dim || a_dim == 1 || b_dim == 1,
            "Batch dims of {} and {} are not broadcastable",
            a_shape,
            b_shape);
        dims[index] = a_dim == 1 ? b_dim : a_dim;
    }
    return dims;
}

uint32_t get_output_batch_size(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape) {
    const auto dims = get_output_batch_dims(a_shape, b_shape);
    return std::accumulate(dims.begin(), dims.end(), 1u, std::multiplies<>());
}

std::optional<BatchBroadcast> get_batch_broadcast(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape) {
    const bool batch_dims_differ_with_batched_b = a_shape.rank() == b_shape.rank() && get_batch_size(b_shape) > 1 &&
                                                  !std::equal(a_shape.cbegin(), a_shape.cend() - 2, b_shape.cbegin());
    if (!batch_dims_differ_with_batched_b) {
        return std::nullopt;
    }
    // Built innermost dim first. Size-1 dims are dropped and neighbours that broadcast alike are merged, since the
    // readers pay a division per dim for every batch.
    const auto output_dims = get_output_batch_dims(a_shape, b_shape);
    BatchBroadcast broadcast;
    uint32_t a_stride = 1;
    uint32_t b_stride = 1;
    for (size_t index = output_dims.size(); index-- > 0;) {
        const uint32_t dim = output_dims[index];
        const uint32_t in0_stride = a_shape[index] == 1 ? 0 : a_stride;
        const uint32_t in1_stride = b_shape[index] == 1 ? 0 : b_stride;
        a_stride *= a_shape[index];
        b_stride *= b_shape[index];
        if (dim == 1) {
            continue;
        }
        const bool same_pattern = !broadcast.dims.empty() && (broadcast.in0_strides.back() == 0) == (in0_stride == 0) &&
                                  (broadcast.in1_strides.back() == 0) == (in1_stride == 0);
        if (same_pattern) {
            broadcast.dims.back() *= dim;
        } else {
            broadcast.dims.push_back(dim);
            broadcast.in0_strides.push_back(in0_stride);
            broadcast.in1_strides.push_back(in1_stride);
        }
    }
    std::reverse(broadcast.dims.begin(), broadcast.dims.end());
    std::reverse(broadcast.in0_strides.begin(), broadcast.in0_strides.end());
    std::reverse(broadcast.in1_strides.begin(), broadcast.in1_strides.end());
    return broadcast;
}

void add_batch_broadcast_args(
    tt::tt_metal::KernelSpec& kernel,
    const BatchBroadcast& broadcast,
    std::optional<uint32_t> in0_tiles_per_batch,
    std::optional<uint32_t> in1_tiles_per_batch) {
    const auto tile_strides = [](const std::vector<uint32_t>& strides, uint32_t tiles_per_batch) {
        std::vector<uint32_t> result;
        result.reserve(strides.size());
        for (const uint32_t stride : strides) {
            result.push_back(stride * tiles_per_batch);
        }
        return result;
    };
    kernel.compiler_options.defines.insert({"BATCH_BROADCAST", "1"});
    kernel.compile_time_array_args.insert({"batch_dims", broadcast.dims});
    if (in0_tiles_per_batch.has_value()) {
        kernel.compile_time_array_args.insert(
            {"in0_batch_strides", tile_strides(broadcast.in0_strides, *in0_tiles_per_batch)});
    }
    if (in1_tiles_per_batch.has_value()) {
        kernel.compile_time_array_args.insert(
            {"in1_batch_strides", tile_strides(broadcast.in1_strides, *in1_tiles_per_batch)});
    }
}

bool supports_batch_broadcast(
    const MatmulProgramConfig& program_config,
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    if (input_tensor_a.is_sharded() || input_tensor_b.is_sharded() || output_mem_config.is_sharded()) {
        return false;
    }
    if (const auto* mcast_2d = std::get_if<MatmulMultiCoreReuseMultiCastProgramConfig>(&program_config)) {
        return !mcast_2d->fuse_batch;
    }
    if (const auto* mcast_1d = std::get_if<MatmulMultiCoreReuseMultiCast1DProgramConfig>(&program_config)) {
        return !mcast_1d->fuse_batch && !mcast_1d->gather_in0;
    }
    return std::holds_alternative<MatmulMultiCoreReuseProgramConfig>(program_config) ||
           std::holds_alternative<MatmulMultiCoreProgramConfig>(program_config);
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
    const uint32_t B = get_output_batch_size(a_shape_padded, b_shape_padded);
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

}  // namespace ttnn::operations::matmul::utilities

namespace ttnn::prim::dram_sharded_helpers {

void validate_num_workers_per_dram_bank(std::size_t workers_per_bank) {
    TT_FATAL(
        workers_per_bank >= 1 && workers_per_bank <= 3,
        "num_workers_per_dram_bank must be in [1, 3], got {}",
        workers_per_bank);
}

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

    // NOC_MAX_BURST_SIZE from the architecture's noc_parameters.h, via the HAL (resolves #32477):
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

namespace {

// Per DRAM bank, its NOC-optimal reader core on the chip at coord (the chips of a mesh can be harvested differently,
// and logical columns skip harvested ones, so the best reader's logical column can differ per chip).
std::vector<tt::tt_metal::CoreCoord> dram_bank_workers(
    const tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::NOC noc,
    const tt::tt_metal::distributed::MeshCoordinate& coord) {
    const auto per_bank = device.get_optimal_dram_bank_to_logical_worker_assignment(noc, coord);
    std::vector<tt::tt_metal::CoreCoord> workers(per_bank.size());
    for (const auto& [bank, core] : per_bank) {
        TT_FATAL(bank < workers.size(), "DRAM bank id {} out of range", bank);
        workers[bank] = core;
    }
    return workers;
}

}  // namespace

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

std::vector<DramBankReaderAssignment> get_dram_bank_reader_assignments(
    tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::NOC noc,
    uint32_t workers_per_bank,
    const tt::tt_metal::CoreRangeSet& secondary_reader_excluded_cores,
    const tt::tt_metal::distributed::MeshCoordinate& coord) {
    validate_num_workers_per_dram_bank(workers_per_bank);

    const auto primary_workers = dram_bank_workers(device, noc, coord);
    std::vector<DramBankReaderAssignment> assignments;
    assignments.reserve(primary_workers.size() * workers_per_bank);

    if (workers_per_bank == 1) {
        for (uint32_t bank = 0; bank < primary_workers.size(); ++bank) {
            assignments.push_back({primary_workers[bank], bank, 0});
        }
        return assignments;
    }

    TT_FATAL(
        noc == tt::tt_metal::NOC::NOC_0,
        "Multiple readers per DRAM bank currently require a NOC0 data-movement kernel");

    const auto worker_grid = device.compute_with_storage_grid_size();
    std::set<tt::tt_metal::CoreCoord> used(primary_workers.begin(), primary_workers.end());

    for (uint32_t bank = 0; bank < primary_workers.size(); ++bank) {
        const auto primary = primary_workers[bank];
        assignments.push_back({primary, bank, 0});

        for (uint32_t worker_index = 1; worker_index < workers_per_bank; ++worker_index) {
            bool found = false;
            uint32_t best_cost = std::numeric_limits<uint32_t>::max();
            tt::tt_metal::CoreCoord best_worker{};
            for (uint32_t x = 0; x < worker_grid.x; ++x) {
                for (uint32_t y = 0; y < worker_grid.y; ++y) {
                    const tt::tt_metal::CoreCoord candidate{x, y};
                    if (used.contains(candidate) || secondary_reader_excluded_cores.contains(candidate)) {
                        continue;
                    }
                    // All readers address the bank by allocator bank id on the same NOC and therefore target the same
                    // firmware-approved endpoint. Rank candidates by the route the bank's data takes to them: NOC0
                    // delivers a read response from the endpoint east, then south. No worker row or column lies
                    // between the endpoint and the primary reader, so hops from the primary to a candidate equal the
                    // endpoint -> candidate route length minus a fixed per-bank amount. Counting hops the other way
                    // (candidate -> primary) favours the core just north of the primary, which the data reaches only
                    // by wrapping south round the whole column, through column links other banks' readers use too.
                    // Hops are measured on the chip at `coord`; differently harvested chips can get different extra
                    // readers, and the program factory then builds one program per chip.
                    const uint32_t hops = tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                        &device, coord, primary, candidate, noc);
                    // Ties: prefer the primary's own row (fewest rows south of it), so the bank's stream stays on
                    // its row segment; then the first candidate in ascending x/y scan order (deterministic).
                    const uint32_t rows_south = (y + worker_grid.y - primary.y) % worker_grid.y;
                    const uint32_t cost = hops * worker_grid.y + rows_south;
                    if (cost < best_cost) {
                        found = true;
                        best_cost = cost;
                        best_worker = candidate;
                    }
                }
            }
            TT_FATAL(found, "No free DRAM reader {} core for bank {}", worker_index, bank);
            used.insert(best_worker);
            assignments.push_back({best_worker, bank, worker_index});
        }
    }
    return assignments;
}

bool use_dram_sharded_multicore(
    bool use_multicore_pipeline,
    std::size_t workers_per_bank,
    bool has_bias,
    bool has_fused_activation,
    bool untilize_out,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    uint32_t k_logical,
    tt::tt_metal::BufferType a_buffer_type,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    auto full_tile = [](const tt::tt_metal::Tile& t) {
        return t.get_height() == tt::constants::TILE_HEIGHT && t.get_width() == tt::constants::TILE_WIDTH &&
               !t.get_transpose_within_face() && !t.get_transpose_of_faces();
    };
    return use_multicore_pipeline && workers_per_bank >= 2 && !has_bias && !has_fused_activation && !untilize_out &&
           full_tile(in0_tile) && full_tile(in1_tile) && k_logical % tt::constants::TILE_WIDTH == 0 &&
           a_buffer_type == tt::tt_metal::BufferType::L1 &&
           output_mem_config.buffer_type() == tt::tt_metal::BufferType::L1 &&
           output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED &&
           (!output_mem_config.shard_spec().has_value() ||
            output_mem_config.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
}

std::vector<std::vector<tt::tt_metal::CoreCoord>> get_dram_bank_adjacent_workers(
    tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::NOC noc,
    uint32_t cores_per_bank,
    uint32_t num_banks,
    const tt::tt_metal::distributed::MeshCoordinate& coord) {
    const auto anchors = dram_bank_workers(device, noc, coord);
    TT_FATAL(num_banks <= anchors.size(), "{} banks requested, the device has {}", num_banks, anchors.size());
    const auto grid = device.compute_with_storage_grid_size();
    TT_FATAL(
        static_cast<std::size_t>(cores_per_bank) * num_banks <= grid.x * grid.y,
        "{} cores per bank over {} banks do not fit the {}x{} worker grid",
        cores_per_bank,
        num_banks,
        grid.x,
        grid.y);
    std::vector<std::vector<tt::tt_metal::CoreCoord>> cores(num_banks);
    std::set<tt::tt_metal::CoreCoord> taken;
    auto dist = [](uint32_t a, uint32_t b) { return a > b ? a - b : b - a; };
    for (uint32_t c = 0; c < cores_per_bank; ++c) {
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            const auto& anchor = anchors[bank];
            std::pair<uint32_t, uint32_t> best_key{std::numeric_limits<uint32_t>::max(), 0};
            tt::tt_metal::CoreCoord best{};
            // Row-major scan: among equal keys the first core in (y, x) order wins.
            for (uint32_t y = 0; y < grid.y; ++y) {
                for (uint32_t x = 0; x < grid.x; ++x) {
                    const tt::tt_metal::CoreCoord candidate{x, y};
                    if (taken.contains(candidate)) {
                        continue;
                    }
                    const std::pair<uint32_t, uint32_t> key{
                        dist(x, anchor.x) + dist(y, anchor.y), dist(y, anchor.y)};
                    if (key < best_key) {
                        best_key = key;
                        best = candidate;
                    }
                }
            }
            taken.insert(best);
            cores[bank].push_back(best);
        }
    }
    return cores;
}
}  // namespace ttnn::prim::dram_sharded_helpers
