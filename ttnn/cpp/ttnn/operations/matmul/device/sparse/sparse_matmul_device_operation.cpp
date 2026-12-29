// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/matmul/device/sparse/sparse_matmul_device_operation.hpp"
#include "ttnn/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/matmul/device/utilities/matmul_utilities.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation_types.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"
#include "ttnn/global_circular_buffer.hpp"
#include "ttnn/prefetcher_pipe.hpp"

#include <variant>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/work_split.hpp>

namespace {

/**
 * @brief Computes the output shape of a sparse matmul operation given two input tensors.
 *
 * The output shape for a sparse matmul is the same as for a dense matmul, but allows for
 * batching on both input tensors.
 * The final output shape as batched dimensions from input B first (inner), then input A (outer).
 * @param input_tensor_a First input tensor
 * @param input_tensor_b Second input tensor
 * @return Shape of the resulting tensor after sparse matmul
 */
ttnn::Shape compute_sparse_matmul_output_shape(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    std::optional<uint32_t> num_active = std::nullopt) {
    const auto& input_shape_a = input_tensor_a.logical_shape();
    const auto& input_shape_b = input_tensor_b.logical_shape();

    const auto a_rank = input_shape_a.rank();
    const auto b_rank = input_shape_b.rank();

    // Decide the rank of the output shape based on batch dimensions in input tensors
    // Find batched dimensions in both. Add batched dimensions from both to output rank and then add 2
    // Batched dimensions are all dimensions except the last two
    uint32_t a_batched_dims = ((is_input_a_sparse && is_input_b_sparse) || (a_rank <= 2)) ? 0 : (a_rank - 2);
    uint32_t b_batched_dims = ((is_input_a_sparse && !is_input_b_sparse) || (b_rank <= 2)) ? 0 : (b_rank - 2);
    uint32_t output_rank = a_batched_dims + b_batched_dims + 2;

    // Initialize output shape with zeros based on the output rank
    ttnn::Shape output_shape(std::vector<uint32_t>(output_rank, 0));

    // First pick the M and N dimensions from the input tensors
    output_shape[-2] = input_shape_a[-2];
    output_shape[-1] = input_shape_b[-1];

    // Add batched dims from input B to output shape
    for (uint32_t i = 0; i < b_batched_dims; ++i) {
        output_shape[-3 - i] = input_shape_b[-3 - i];
    }

    // Add batched dims from input A to output shape
    for (uint32_t i = 0; i < a_batched_dims; ++i) {
        output_shape[-3 - b_batched_dims - i] = input_shape_a[-3 - i];
    }

    // Indexed/gather mode: the expert/batch axis is COMPACT (only the num_active selected experts).
    // For every supported mode here input B is sparse with layout [..., E, K, N], so the E batch
    // length lives at output_shape[-3]; overwrite it with num_active. (M/N are unchanged.)
    if (num_active.has_value()) {
        output_shape[-3] = num_active.value();
    }

    return output_shape;
}

ttnn::Shape compute_sparse_matmul_compact_output_shape(
    const ttnn::Tensor& input_tensor_a, const ttnn::Tensor& input_tensor_b, uint32_t nnz) {
    return ttnn::Shape{1U, nnz, input_tensor_a.logical_shape()[-2], input_tensor_b.logical_shape()[-1]};
}
}  // namespace

namespace ttnn::prim {

namespace {

// in1 over the Tensor prefetcher's PrefetcherPipes. The pipes deliver, per worker, one K-block stream per
// expert the sparsity mask selects, in ascending expert order -- exactly what the in1 reader consumes when
// it skips the experts the mask zeroes -- or, in indexed mode, one per id in `indices`, in list order, which
// is the output slot order. Everything the dense matmul over pipes checks applies, plus what keeps the
// prefetcher's and the matmul's views of the selection the same.
void validate_sparse_matmul_prefetcher_pipes(
    const SparseMatmulParams& attributes, const SparseMatmulInputs& tensor_args, uint32_t batch_length_A) {
    using namespace operations::matmul::utilities;
    const auto& input_tensor_a = tensor_args.input_tensors.at(0);
    const auto& input_tensor_b = tensor_args.input_tensors.at(1);
    TT_FATAL(
        !attributes.global_cb.has_value(),
        "sparse_matmul: global_cb and prefetcher_pipes are alternative in1 transports; supply at most one");
    TT_FATAL(
        !attributes.use_bias,
        "sparse_matmul over prefetcher_pipes does not support a per-group bias; add the bias after the matmul");
    TT_FATAL(
        attributes.is_input_b_sparse,
        "sparse_matmul over prefetcher_pipes needs is_input_b_sparse=true: the pipes stream the experts of input B");
    const auto& b_padded = input_tensor_b.padded_shape();
    TT_FATAL(
        b_padded.rank() >= 3 && b_padded.volume() / (b_padded[-1] * b_padded[-2]) == b_padded[-3],
        "sparse_matmul over prefetcher_pipes needs input B's expert axis to be its only batch dim, got shape {}",
        b_padded);
    // Validation of the shapes above leaves the mask holding batch_length_A pages of experts; the
    // prefetcher reads exactly one.
    const uint32_t outer_batch = attributes.is_input_a_sparse ? 1u : batch_length_A;
    TT_FATAL(
        outer_batch == 1,
        "sparse_matmul over prefetcher_pipes reads one sparsity page, so input A's batch dims must not add an outer "
        "batch: got {} outer batches (input A shape {})",
        outer_batch,
        input_tensor_a.padded_shape());
    TT_FATAL(
        !input_tensor_a.is_sharded(),
        "sparse_matmul over prefetcher_pipes needs an interleaved input A, got {}",
        input_tensor_a.memory_config());
    TT_FATAL(
        !attributes.output_mem_config.is_sharded(),
        "sparse_matmul over prefetcher_pipes writes an interleaved output, got {}",
        attributes.output_mem_config);
    const bool output_given =
        !tensor_args.optional_output_tensors.empty() && tensor_args.optional_output_tensors.at(0).has_value();
    if (output_given) {
        TT_FATAL(
            !tensor_args.optional_output_tensors.at(0)->is_sharded(),
            "sparse_matmul over prefetcher_pipes writes an interleaved output, but the optional output tensor is {}",
            tensor_args.optional_output_tensors.at(0)->memory_config());
    }

    TT_FATAL(
        attributes.program_config.has_value(),
        "sparse_matmul over prefetcher_pipes needs a MatmulMultiCoreReuseMultiCast1DProgramConfig");
    const auto* program_config = std::get_if<operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
        &attributes.program_config.value());
    TT_FATAL(
        program_config != nullptr && program_config->mcast_in0 && !program_config->gather_in0,
        "sparse_matmul over prefetcher_pipes needs a MatmulMultiCoreReuseMultiCast1DProgramConfig with mcast_in0=True");
    validate_prefetcher_pipes_mcast_in0_geometry(
        attributes.prefetcher_pipes,
        input_tensor_b,
        get_matmul_tile(input_tensor_b, /*transpose=*/false),
        *program_config);

    // With DRAM-sender pipes this op queues the request, and the prefetcher reads its group selector --
    // `indices` in indexed mode, else `sparsity` -- from one NoC endpoint: a DRAM or L1 interleaved page 0, or
    // the one L1 core a sharded selector sits on.
    const ttnn::PrefetcherPipeRefList pipes = ttnn::prefetcher_pipe_refs(attributes.prefetcher_pipes);
    if (pipes.front().get().sender_core_type() == tt::tt_metal::experimental::SenderCoreType::Dram) {
        const Tensor* indices = sparse_matmul_indices(attributes, tensor_args);
        const Tensor& selector = indices != nullptr ? *indices : tensor_args.input_tensors[2];
        const tt::tt_metal::MemoryConfig& selector_memory_config = selector.memory_config();
        const tt::tt_metal::BufferType buffer_type = selector_memory_config.buffer_type();
        const bool interleaved =
            !selector_memory_config.is_sharded() &&
            (buffer_type == tt::tt_metal::BufferType::DRAM || buffer_type == tt::tt_metal::BufferType::L1);
        const bool on_one_l1_core = buffer_type == tt::tt_metal::BufferType::L1 && selector.shard_spec().has_value() &&
                                    selector.shard_spec()->grid.num_cores() == 1;
        TT_FATAL(
            interleaved || on_one_l1_core,
            "sparse_matmul over prefetcher_pipes: the Tensor prefetcher reads `{}` on device, so it must be DRAM "
            "interleaved, L1 interleaved or sharded onto a single L1 core, got {}",
            indices != nullptr ? "indices" : "sparsity",
            selector_memory_config);
    }
}

// Over the Tensor prefetcher's pipes this op queues the request that feeds them. Its own arguments name
// all of it: the weight, the K-blocking its program config implies, and the group selector -- `indices` as
// an index list in indexed mode, else `sparsity` as a mask -- so the prefetcher streams exactly the experts
// the in1 reader waits for, in the order it waits for them. A worker-sender pipe's producer is the caller's.
void queue_in1_tensor_prefetcher_request(const SparseMatmulParams& attributes, const SparseMatmulInputs& tensor_args) {
    namespace metal_exp = tt::tt_metal::experimental;
    const ttnn::PrefetcherPipeRefList pipes = ttnn::prefetcher_pipe_refs(attributes.prefetcher_pipes);
    if (pipes.front().get().sender_core_type() != metal_exp::SenderCoreType::Dram) {
        return;
    }
    // A NO_DISPATCH graph capture runs this op without launching its program, so nothing would drain the
    // request.
    if (ttnn::device_operation::detail::graph_capture_blocks_dispatch()) {
        return;
    }
    const auto& weight = tensor_args.input_tensors.at(1);
    const auto& sparsity = tensor_args.input_tensors.at(2);
    const auto& program_config =
        std::get<operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(attributes.program_config.value());
    const uint32_t block_count = ttnn::global_circular_buffer::tensor_prefetcher_block_count_for_matmul_1d(
        program_config, weight, attributes.prefetcher_pipes);
    const Tensor* indices = sparse_matmul_indices(attributes, tensor_args);
    const metal_exp::TensorPrefetcherGroupSelector selector =
        indices != nullptr
            ? metal_exp::
                  TensorPrefetcherGroupSelector{indices->mesh_tensor(), metal_exp::TensorPrefetcherGroupSelectorMode::IndexList}
            : metal_exp::TensorPrefetcherGroupSelector{sparsity.mesh_tensor()};
    // Rotation-free: mcast_in0 consumes each expert's K-blocks in natural order.
    const std::vector<metal_exp::TensorPrefetcherInput> request = {
        {weight.mesh_tensor(), block_count, /*rotation=*/{}, selector}};
    auto* mesh_device = weight.device();
    // The calling thread's current queue is the one launch dispatches on, so a trace recording there
    // captures the request with the program and re-sends it on every replay.
    metal_exp::QueueTensorPrefetcherRequest(
        *mesh_device, pipes, std::nullopt, request, &ttnn::core::current_mesh_command_queue(*mesh_device));
}

}  // namespace

SparseMatmulDeviceOperation::program_factory_t SparseMatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    if (!operation_attributes.prefetcher_pipes.empty()) {
        return SparseMatmulMultiCoreReuseMcast1DSpecFactory{};
    }
    return SparseMatmulMultiCoreReuseMcast1DProgramFactory{};
}

void SparseMatmulDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_on_program_cache_miss(operation_attributes, tensor_args);
}

void SparseMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace operations::matmul::utilities;
    const auto& input_tensor_a = tensor_args.input_tensors.at(0);
    const auto& input_tensor_b = tensor_args.input_tensors.at(1);
    const auto& sparsity = tensor_args.input_tensors.at(2);

    TT_FATAL(
        input_tensor_a.storage_type() == ttnn::StorageType::DEVICE &&
            input_tensor_b.storage_type() == ttnn::StorageType::DEVICE &&
            sparsity.storage_type() == ttnn::StorageType::DEVICE,
        "All sparse matmul inputs must be on device");
    TT_FATAL(
        input_tensor_a.is_allocated() && input_tensor_b.is_allocated() && sparsity.is_allocated(),
        "All sparse matmul inputs must be allocated in buffers");
    TT_FATAL(
        input_tensor_a.device() == input_tensor_b.device() && input_tensor_a.device() == sparsity.device(),
        "All sparse matmul inputs must be on the same device");
    TT_FATAL(
        input_tensor_a.layout() == ttnn::Layout::TILE,
        "Input tensor A must be TILE layout, got {}",
        input_tensor_a.layout());
    TT_FATAL(
        input_tensor_b.layout() == ttnn::Layout::TILE,
        "Input tensor B must be TILE layout, got {}",
        input_tensor_b.layout());
    TT_FATAL(
        is_floating_point(input_tensor_a.dtype()),
        "Input tensor A must be a floating point type, got {}",
        input_tensor_a.dtype());
    TT_FATAL(
        is_floating_point(input_tensor_b.dtype()),
        "Input tensor B must be a floating point type, got {}",
        input_tensor_b.dtype());
    if (operation_attributes.output_dtype.has_value()) {
        ttnn::operations::matmul::validate_matmul_output_dtype(operation_attributes.output_dtype.value());
    }
    if (tt::tt_metal::is_mx(input_tensor_a.dtype()) || tt::tt_metal::is_mx(input_tensor_b.dtype())) {
        const auto& a_tile = input_tensor_a.tensor_spec().tile();
        const auto& b_tile = input_tensor_b.tensor_spec().tile();
        TT_FATAL(
            (input_tensor_a.dtype() == tt::tt_metal::DataType::MXFP4) ==
                (input_tensor_b.dtype() == tt::tt_metal::DataType::MXFP4),
            "sparse_matmul: MXFP4 requires both operands in MXFP4 (the 2x-packed src format pairs FP4 with FP4), "
            "got in0 {} and in1 {}",
            input_tensor_a.dtype(),
            input_tensor_b.dtype());
        TT_FATAL(
            !a_tile.get_transpose_of_faces() && !a_tile.get_transpose_within_face() &&
                !b_tile.get_transpose_of_faces() && !b_tile.get_transpose_within_face(),
            "sparse_matmul: transposed tiles are not supported with MX operands (in0 {}, in1 {})",
            input_tensor_a.dtype(),
            input_tensor_b.dtype());
        TT_FATAL(
            input_tensor_a.logical_shape()[-1] % a_tile.get_width() == 0,
            "sparse_matmul: MX operands require K to be a tile multiple, got K = {}",
            input_tensor_a.logical_shape()[-1]);
        const bool has_bias = operation_attributes.use_bias && tensor_args.optional_input_tensors.size() > 1 &&
                              tensor_args.optional_input_tensors.at(1).has_value();
        TT_FATAL(
            !has_bias || !tt::tt_metal::is_mx(tensor_args.optional_input_tensors.at(1)->dtype()),
            "sparse_matmul: MX bias tensors are not supported, got {}",
            tensor_args.optional_input_tensors.at(1)->dtype());
    }
    TT_FATAL(
        sparsity.layout() == ttnn::Layout::ROW_MAJOR,
        "Sparsity tensor must be ROW_MAJOR layout, got {}",
        sparsity.layout());
    TT_FATAL(
        operation_attributes.is_input_a_sparse || operation_attributes.is_input_b_sparse,
        "sparse_matmul requires at least one of is_input_a_sparse or is_input_b_sparse to be true");

    const auto& a_shape_padded = get_matmul_tensor_padded_shape(input_tensor_a, /*transpose=*/false);
    const auto& b_shape_padded = get_matmul_tensor_padded_shape(input_tensor_b, /*transpose=*/false);
    auto in0_tile = get_matmul_tile(input_tensor_a, /*transpose=*/false);
    auto in1_tile = get_matmul_tile(input_tensor_b, /*transpose=*/false);

    TT_FATAL(
        a_shape_padded[-1] == b_shape_padded[-2],
        "Dimension K (A.shape[-1] {}) and B.shape[-2] ({}) must match for A and B",
        a_shape_padded[-1],
        b_shape_padded[-2]);
    TT_FATAL(
        a_shape_padded[-2] % in0_tile.get_height() == 0,
        "a_shape_padded[-2] (A's rows: {}) must be divisible by in0_tile.get_height() (A's tile height: {}) for "
        "tilization. "
        "a_shape_padded: {}, in0_tile: {}",
        a_shape_padded[-2],
        in0_tile.get_height(),
        a_shape_padded,
        in0_tile);
    TT_FATAL(
        a_shape_padded[-1] % in0_tile.get_width() == 0,
        "a_shape_padded[-1] (A's cols: {}) must be divisible by in0_tile.get_width() (A's tile width: {}) for "
        "tilization. "
        "a_shape_padded: "
        "{}, in0_tile: {}",
        a_shape_padded[-1],
        in0_tile.get_width(),
        a_shape_padded,
        in0_tile);
    TT_FATAL(
        b_shape_padded[-2] % in1_tile.get_height() == 0,
        "b_shape_padded[-2] (B's rows: {}) must be divisible by in1_tile.get_height() (B's tile height: {}) for "
        "tilization. "
        "b_shape_padded: {}, in1_tile_shape: {}",
        b_shape_padded[-2],
        in1_tile.get_height(),
        b_shape_padded,
        in1_tile);
    TT_FATAL(
        b_shape_padded[-1] % in1_tile.get_width() == 0,
        "b_shape_padded[-1] (B's cols: {}) must be divisible by in1_tile_shape[1] (B's tile width: {}) for tilization. "
        "b_shape_padded: "
        "{}, in1_tile: {}",
        b_shape_padded[-1],
        in1_tile.get_width(),
        b_shape_padded,
        in1_tile);
    TT_FATAL(
        operation_attributes.nnz.value_or(1) > 0,
        "nnz ({}) must be greater than 0",
        operation_attributes.nnz.value_or(1));

    // Check that nnz is less than or equal to the length of all batch dimensions
    uint32_t batch_length_A = 1;
    if (a_shape_padded.rank() > 2) {
        for (int i = 0; i < a_shape_padded.rank() - 2; ++i) {
            batch_length_A *= a_shape_padded[i];
        }
    }

    uint32_t batch_length_B = 1;
    if (b_shape_padded.rank() > 2) {
        for (int i = 0; i < b_shape_padded.rank() - 2; ++i) {
            batch_length_B *= b_shape_padded[i];
        }
    }

    uint32_t batch_length = 0;
    if (operation_attributes.is_input_a_sparse && operation_attributes.is_input_b_sparse) {
        batch_length = batch_length_B;
    } else if (operation_attributes.is_input_a_sparse) {
        batch_length = batch_length_A;
    } else {
        batch_length = batch_length_A * batch_length_B;
    }

    // Check that sparsity has enough entries
    TT_FATAL(
        sparsity.logical_volume() == batch_length,
        "sparsity logical_volume ({}) must equal batch_length ({}) "
        "[sparsity_shape={}, is_input_a_sparse={}, is_input_b_sparse={}]",
        sparsity.logical_volume(),
        batch_length,
        sparsity.logical_shape(),
        operation_attributes.is_input_a_sparse,
        operation_attributes.is_input_b_sparse);

    // The in0 sender reads the sparsity mask as one ROW_MAJOR page per outer batch (page_id = b) and
    // indexes entry bB of that page for every B batch slot, so each page must hold exactly batch_length_B
    // entries. A tensor of the right volume but another layout, e.g. [1, 1, 1, 32] or [32, 1, 1, 1] for an
    // expected [1, 4, 1, 8], is otherwise read with the wrong stride. Indexed/gather mode never reads it.
    if (!operation_attributes.use_indices) {
        const auto& sparsity_shape = sparsity.logical_shape();
        TT_FATAL(
            sparsity_shape[-1] == batch_length_B,
            "sparsity must hold one ROW_MAJOR page of batch_length_B ({}) entries per outer batch, so its last "
            "dimension ({}) must equal {} and the other dimensions must multiply to {} "
            "[sparsity_shape={}, is_input_a_sparse={}, is_input_b_sparse={}]",
            batch_length_B,
            sparsity_shape[-1],
            batch_length_B,
            batch_length / batch_length_B,
            sparsity_shape,
            operation_attributes.is_input_a_sparse,
            operation_attributes.is_input_b_sparse);
    }

    TT_FATAL(
        operation_attributes.nnz.value_or(1) <= batch_length,
        "nnz ({}) must be less than or equal to the length of all batch dimensions ({})",
        operation_attributes.nnz.value_or(1),
        batch_length);

    // When nnz is supplied, the receiver and compute kernels loop exactly nnz times while the in0 sender
    // only multicasts once per non-zero sparsity entry. The op therefore requires
    // count_nonzero(sparsity) == nnz; a mismatch deadlocks the device (see issue #45943).
    // count_nonzero(sparsity) is data-dependent and lives on device, so it cannot be checked here on the
    // host -- it is the caller's responsibility to pass an exact nnz, and the contract is validated
    // on-device in reader_bmm_tile_layout_in0_sender_padding.cpp (asserts loudly under watcher instead of
    // hanging).
    // Indexed/gather mode validation. `indices` (optional_input_tensors[0]) is a compacted list of
    // active sparse-group (expert) ids; the kernels iterate it directly (bB = indices[i]) instead of
    // scanning all batch slots, and the output group axis becomes num_active = indices.logical_volume().
    std::optional<uint32_t> indexed_num_active = std::nullopt;
    if (operation_attributes.use_indices) {
        TT_FATAL(
            !tensor_args.optional_input_tensors.empty() && tensor_args.optional_input_tensors.at(0).has_value(),
            "use_indices is set but no indices tensor was provided");
        const auto& indices = tensor_args.optional_input_tensors.at(0).value();
        TT_FATAL(
            operation_attributes.is_input_b_sparse,
            "Indexed/gather mode requires is_input_b_sparse=true (the indexed operand is the expert "
            "weight tensor B, laid out as [..., E, K, N]).");
        // The indices operand is dispatched on input A's device by the program factory, so it must be
        // a device tensor with a live buffer on that same device -- is_allocated() alone is also true
        // for a host tensor, and says nothing about device affinity.
        TT_FATAL(indices.storage_type() == ttnn::StorageType::DEVICE, "indices tensor must be on device");
        TT_FATAL(indices.is_allocated(), "indices tensor must be allocated in a buffer");
        TT_FATAL(
            indices.device() == input_tensor_a.device(),
            "indices tensor must be on the same device as the other sparse matmul inputs");
        TT_FATAL(
            indices.dtype() == tt::tt_metal::DataType::UINT16, "indices must be UINT16 dtype, got {}", indices.dtype());
        // The in1 reader fetches the whole id list with a single page-0 read, so every id must live in
        // one row. A tensor like [1, 1, 8, 1] has the same volume but puts each id in its own row, of
        // which only the first would be read.
        const auto& indices_shape = indices.logical_shape();
        TT_FATAL(
            indices_shape[-1] == indices.logical_volume(),
            "indices must be a single row (all dimensions except the last must be 1), got shape {}",
            indices_shape);
        TT_FATAL(indices.logical_volume() >= 1, "indices must list at least one group id, got shape {}", indices_shape);
        // A TILE row of ids -- e.g. the indices ttnn.topk returns for one token -- keeps ids 0..k-1 in the
        // first row of tile face 0, at the same offsets as a ROW_MAJOR stick, so page 0 reads the same list as
        // long as the ids fit in one face row.
        const bool tile_indices = indices.layout() == ttnn::Layout::TILE;
        TT_FATAL(
            tile_indices || indices.layout() == ttnn::Layout::ROW_MAJOR,
            "indices must be ROW_MAJOR or TILE layout, got {}",
            indices.layout());
        if (tile_indices) {
            const tt::tt_metal::Tile& tile = indices.tensor_spec().tile();
            // Transposed within its faces, a tile stores face 0's first row down its first column, face height
            // words apart, so the reader would take padding for every id after the first.
            TT_FATAL(
                !tile.get_transpose_within_face(),
                "TILE indices must not transpose within their faces, which spreads the ids a face height apart; "
                "use an untransposed tile or ROW_MAJOR indices");
            const uint32_t face_width = tile.get_face_shape()[1];
            TT_FATAL(
                indices.logical_volume() <= face_width,
                "TILE indices keep their ids in the first row of tile face 0, so they hold at most {} ids, got {}; "
                "pass ROW_MAJOR indices to name more",
                face_width,
                indices.logical_volume());
        }
        // In indexed mode the loop count comes from num_active, so an nnz would be silently ignored.
        TT_FATAL(
            !operation_attributes.nnz.has_value(),
            "nnz ({}) must not be supplied together with indices: the indexed/gather loop count is "
            "num_active (the length of indices), so nnz would be ignored",
            operation_attributes.nnz.value_or(0));
        // The ids address B's sparse-group axis, and the indexed output shape is the expanded shape
        // with that axis shortened to num_active (see compute_sparse_matmul_output_shape). Both only
        // hold when the group axis is B's *only* batch dimension.
        TT_FATAL(
            b_shape_padded.rank() >= 3,
            "Indexed/gather mode requires input B to have a sparse-group axis (rank >= 3), got shape {}",
            b_shape_padded);
        TT_FATAL(
            batch_length_B == b_shape_padded[-3],
            "Indexed/gather mode requires input B's sparse-group axis to be its only batch dimension "
            "(B batch length {} != B.shape[-3] {}), otherwise the indexed ids and the compact output "
            "shape are ambiguous. B shape: {}",
            batch_length_B,
            b_shape_padded[-3],
            b_shape_padded);
        TT_FATAL(
            indices.logical_volume() <= batch_length_B,
            "indices length / num_active ({}) must be <= the number of sparse groups in input B ({})",
            indices.logical_volume(),
            batch_length_B);
        indexed_num_active = static_cast<uint32_t>(indices.logical_volume());
    }
    // Per-group fused bias validation. `bias` (optional_input_tensors[1]) is a TILE tensor whose tile
    // row e is group e's [1, N] bias; the in1 reader fetches tile row indices[bB] for every group and the
    // compute kernel adds it row-broadcast before packing, so it only exists in indexed/gather mode.
    if (operation_attributes.use_bias) {
        TT_FATAL(
            operation_attributes.use_indices,
            "sparse_matmul bias requires indexed/gather mode (pass `indices`): the bias tile row is selected by "
            "the active group id");
        TT_FATAL(
            tensor_args.optional_input_tensors.size() > 1 && tensor_args.optional_input_tensors.at(1).has_value(),
            "use_bias is set but no bias tensor was provided");
        const auto& bias = tensor_args.optional_input_tensors.at(1).value();
        TT_FATAL(bias.storage_type() == ttnn::StorageType::DEVICE, "bias tensor must be on device");
        TT_FATAL(bias.is_allocated(), "bias tensor must be allocated in a buffer");
        TT_FATAL(
            bias.device() == input_tensor_a.device(),
            "bias tensor must be on the same device as the other sparse matmul inputs");
        TT_FATAL(bias.layout() == ttnn::Layout::TILE, "bias must be TILE layout, got {}", bias.layout());
        TT_FATAL(!bias.is_sharded(), "bias must use interleaved memory, got {}", bias.memory_config());
        TT_FATAL(
            bias.dtype() == tt::tt_metal::DataType::BFLOAT16,
            "bias must be BFLOAT16 (it is added at bias precision, not the weight dtype), got {}",
            bias.dtype());
        const auto& bias_shape = bias.padded_shape();
        const auto& bias_tile = bias.tensor_spec().tile();
        TT_FATAL(
            bias_shape.rank() >= 3 && bias_shape[-1] == b_shape_padded[-1] &&
                bias_shape[-2] == bias_tile.get_height() && bias_shape[-3] == batch_length_B &&
                bias.padded_shape().volume() == bias_shape[-1] * bias_shape[-2] * bias_shape[-3],
            "bias must have padded shape [E, tile_height, N] with E the number of sparse groups ({}) and N the "
            "output width ({}), got {}",
            batch_length_B,
            b_shape_padded[-1],
            bias_shape);
        TT_FATAL(
            bias_tile.get_width() == in1_tile.get_width(),
            "bias tile width {} must match the in1 tile width {}",
            bias_tile.get_width(),
            in1_tile.get_width());
    }

    const bool is_output_tensor_given =
        !tensor_args.optional_output_tensors.empty() && tensor_args.optional_output_tensors.at(0).has_value();
    if (is_output_tensor_given) {
        // The program factory derives the writer's page geometry from the input tiles
        // ({in0 tile height, in1 tile width}), not from the output tensor, so an optional
        // output with any other tile would be paged differently than the writer writes it.
        const auto& optional_output_tile = tensor_args.optional_output_tensors.at(0)->tensor_spec().tile();
        TT_FATAL(
            optional_output_tile.get_height() == in0_tile.get_height() &&
                optional_output_tile.get_width() == in1_tile.get_width(),
            "Optional output tensor tile {}x{} must match the output tile {}x{} derived from the input tiles",
            optional_output_tile.get_height(),
            optional_output_tile.get_width(),
            in0_tile.get_height(),
            in1_tile.get_width());

        const auto& optional_output_shape = tensor_args.optional_output_tensors.at(0)->logical_shape();
        const auto expanded_output_shape = compute_sparse_matmul_output_shape(
            input_tensor_a,
            input_tensor_b,
            operation_attributes.is_input_a_sparse,
            operation_attributes.is_input_b_sparse);

        if (indexed_num_active.has_value()) {
            // Indexed/gather mode writes num_active compact slots addressed by the loop counter, so the
            // only valid output is the indexed shape. A full-E output would leave holes (the writer no
            // longer zero-fills skipped slots because it never visits them), and an undersized one
            // would be written out of bounds.
            const auto indexed_output_shape = compute_sparse_matmul_output_shape(
                input_tensor_a,
                input_tensor_b,
                operation_attributes.is_input_a_sparse,
                operation_attributes.is_input_b_sparse,
                indexed_num_active);
            TT_FATAL(
                optional_output_shape == indexed_output_shape,
                "Optional output tensor shape {} must match the indexed output shape {} when indices are "
                "provided (num_active={})",
                optional_output_shape,
                indexed_output_shape,
                indexed_num_active.value());
        } else if (operation_attributes.nnz.has_value()) {
            const auto compact_output_shape = compute_sparse_matmul_compact_output_shape(
                input_tensor_a, input_tensor_b, operation_attributes.nnz.value());
            TT_FATAL(
                optional_output_shape == expanded_output_shape || optional_output_shape == compact_output_shape,
                "Optional output tensor shape {} must match expanded output shape {} or compact output shape {} "
                "when nnz={}",
                optional_output_shape,
                expanded_output_shape,
                compact_output_shape,
                operation_attributes.nnz.value());
        } else {
            TT_FATAL(
                optional_output_shape == expanded_output_shape,
                "Optional output tensor shape {} must match expanded output shape {} when nnz is not provided",
                optional_output_shape,
                expanded_output_shape);
        }
    }

    // The mcast_in0 kernel derives in1_num_subblocks = out_block_w / out_subblock_w and bakes it in
    // as a compute-kernel compile-time arg. When out_subblock_w does not divide out_block_w the
    // integer division yields 0, the compute kernel's in1_subblock loop runs zero times and never
    // pushes cb_out, and the in1 writer parks forever on cb_out.wait_front() -- a silent device hang
    // requiring a board reset. The same expression also underflows uint32 in the last-block padded
    // skip count. Reject on the host instead, matching the dense matmul path's
    // validate_matmul_block_and_subblock_configuration.
    //
    // Check order matters: every value used as a divisor below is rejected as zero first, so a
    // malformed program config fails as a TT_FATAL rather than a host divide-by-zero.
    if (operation_attributes.program_config.has_value()) {
        if (const auto* pc = std::get_if<operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
                &operation_attributes.program_config.value())) {
            TT_FATAL(
                pc->out_subblock_w != 0 && pc->out_subblock_h != 0,
                "sparse_matmul: out_subblock_w and out_subblock_h must be non-zero");
            TT_FATAL(
                pc->out_block_w != 0 && pc->out_block_h != 0,
                "sparse_matmul: out_block_w and out_block_h must be non-zero");
            TT_FATAL(
                pc->in0_block_w != 0 && pc->per_core_M != 0 && pc->per_core_N != 0,
                "sparse_matmul: in0_block_w ({}), per_core_M ({}) and per_core_N ({}) must be non-zero",
                pc->in0_block_w,
                pc->per_core_M,
                pc->per_core_N);
            TT_FATAL(
                pc->out_block_w % pc->out_subblock_w == 0,
                "sparse_matmul: out_block_w ({}) must be divisible by out_subblock_w ({}); otherwise "
                "in1_num_subblocks becomes 0 and the mcast_in0 kernel deadlocks",
                pc->out_block_w,
                pc->out_subblock_w);
            TT_FATAL(
                pc->out_block_h % pc->out_subblock_h == 0,
                "sparse_matmul: out_block_h ({}) must be divisible by out_subblock_h ({})",
                pc->out_block_h,
                pc->out_subblock_h);
            TT_FATAL(
                pc->per_core_M % pc->out_block_h == 0,
                "sparse_matmul: per_core_M ({}) must be divisible by out_block_h ({})",
                pc->per_core_M,
                pc->out_block_h);
            TT_FATAL(
                pc->per_core_N % pc->out_block_w == 0,
                "sparse_matmul: per_core_N ({}) must be divisible by out_block_w ({})",
                pc->per_core_N,
                pc->out_block_w);
        }
    }

    // After the divisor checks above: the pipe checks divide by program-config fields too.
    if (!operation_attributes.prefetcher_pipes.empty()) {
        validate_sparse_matmul_prefetcher_pipes(operation_attributes, tensor_args, batch_length_A);
    }
}

SparseMatmulDeviceOperation::spec_return_value_t SparseMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace operations::matmul::utilities;
    TT_FATAL(
        tensor_args.optional_output_tensors.size() <= 1,
        "None or One Optional output tensor can be passed when accessing it "
        "for computing SparseMatmul's output specs");

    const bool is_output_tensor_given =
        !tensor_args.optional_output_tensors.empty() && tensor_args.optional_output_tensors.at(0).has_value();

    if (is_output_tensor_given) {
        return {tensor_args.optional_output_tensors.at(0)->tensor_spec()};
    }

    const auto& input_tensor_a = tensor_args.input_tensors.at(0);
    const auto& input_tensor_b = tensor_args.input_tensors.at(1);

    // Indexed/gather mode -> compact output: the expert axis shrinks from E to num_active (the
    // length of the indices operand carried in optional_input_tensors[0]).
    std::optional<uint32_t> num_active = std::nullopt;
    if (const Tensor* indices = sparse_matmul_indices(operation_attributes, tensor_args)) {
        num_active = indices->logical_volume();
    }

    const auto output_shape = compute_sparse_matmul_output_shape(
        input_tensor_a,
        input_tensor_b,
        operation_attributes.is_input_a_sparse,
        operation_attributes.is_input_b_sparse,
        num_active);

    const auto output_dtype = operation_attributes.output_dtype.has_value() ? operation_attributes.output_dtype.value()
                                                                            : input_tensor_a.dtype();

    auto in0_tile = get_matmul_tile(input_tensor_a, /*transpose=*/false);
    auto in1_tile = get_matmul_tile(input_tensor_b, /*transpose=*/false);

    tt::tt_metal::Tile output_tile = operations::matmul::utilities::get_output_tile(
        operation_attributes.output_mem_config,
        in0_tile,
        in1_tile,
        operation_attributes.output_tile,
        /*optional_output_tensor_tile=*/std::nullopt);

    return {tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            output_dtype,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, output_tile),
            operation_attributes.output_mem_config))};
}

// Zero-fills `output` in place. The fill must run on the sub-device that holds the matmul's cores: the
// command queue only orders programs against earlier work on their own sub-device, so a fill on the default
// (first) sub-device would race with the matmul writing the same buffer when the matmul is on sub-device >= 1
// (#66852). A program must also sit within a single sub-device, so the fill is restricted to exactly the cores
// the matmul factory uses: the first num_blocks_x cores (row-major) of the configured rectangle anchored at
// (0,0) -- not the whole configured grid, which can be larger and straddle a sub-device boundary.
static Tensor zero_fill_on_matmul_cores(
    const Tensor& output, const Tensor& in1, const SparseMatmulDeviceOperation::operation_attributes_t& attrs) {
    if (attrs.program_config.has_value()) {
        if (const auto* pc = std::get_if<operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
                &attrs.program_config.value())) {
            const bool fill_supported = output.layout() == Layout::TILE &&
                                        output.storage_type() == StorageType::DEVICE &&
                                        (output.dtype() == DataType::BFLOAT8_B ||
                                         output.dtype() == DataType::BFLOAT16 || output.dtype() == DataType::FLOAT32);
            // Same rectangle the factory derives (see sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp).
            const CoreCoord grid = pc->allowed_worker_cores.has_value()
                                       ? pc->allowed_worker_cores->bounding_box().grid_size()
                                       : pc->compute_with_storage_grid_size;
            const uint32_t tile_w = in1.tensor_spec().tile().get_width();
            if (fill_supported && grid.x > 0 && grid.y > 0 && pc->per_core_N > 0 && tile_w > 0) {
                const uint32_t nt = in1.padded_shape()[-1] / tile_w;
                const uint32_t num_blocks = ((nt - 1) / pc->per_core_N) + 1;  // num_blocks_y == 1 for sparse 1D
                const CoreRangeSet rect(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
                if (num_blocks <= rect.num_cores()) {
                    const CoreRangeSet matmul_cores =
                        tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids({0, 0}, num_blocks, rect, true);
                    return ttnn::fill(output, 0.0f, std::nullopt, std::optional<Tensor>(output), matmul_cores);
                }
            }
        }
    }
    return ttnn::zeros_like(
        output, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::optional<Tensor>(output));
}

SparseMatmulDeviceOperation::tensor_return_value_t SparseMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    SparseMatmulDeviceOperation::tensor_return_value_t output_tensors;
    const auto& optional_output_tensors = tensor_args.optional_output_tensors;
    const auto& input_tensors = tensor_args.input_tensors;
    // A compact output is fully written by the in1 writer (one block per non-zero sparsity entry),
    // so it skips the zero-fill below; expanded outputs rely on it to zero the skipped blocks. An indexed
    // output is compact by construction (one slot per listed id, none skipped), so it skips it too.
    const bool compact_output = operation_attributes.use_indices ||
                                (!optional_output_tensors.empty() && optional_output_tensors[0].has_value() &&
                                 operation_attributes.nnz.has_value() &&
                                 optional_output_tensors[0]->logical_shape() ==
                                     compute_sparse_matmul_compact_output_shape(
                                         input_tensors.at(0), input_tensors.at(1), operation_attributes.nnz.value()));

    if (!optional_output_tensors.empty() and optional_output_tensors[0].has_value()) {
        output_tensors.reserve(optional_output_tensors.size());
        for (const auto& optional_output_tensor : optional_output_tensors) {
            TT_FATAL(
                optional_output_tensor.has_value(),
                "If using optional output tensors, all output tensors must have a value");
            output_tensors.emplace_back(optional_output_tensor.value());
        }
        if (!compact_output) {
            for (auto& output_tensor : output_tensors) {
                output_tensor = zero_fill_on_matmul_cores(output_tensor, input_tensors.at(1), operation_attributes);
            }
        }
        return output_tensors;
    }
    const auto& device = input_tensors.at(0).device();
    const auto& output_specs = compute_output_specs(operation_attributes, tensor_args);
    output_tensors.reserve(output_specs.size());
    for (const auto& output_spec : output_specs) {
        output_tensors.emplace_back(create_device_tensor(output_spec, device));
    }
    // Compact output requires a caller-supplied tensor, so only an indexed output is compact here.
    if (compact_output) {
        return output_tensors;
    }
    for (auto& output_tensor : output_tensors) {
        output_tensor = zero_fill_on_matmul_cores(output_tensor, input_tensors.at(1), operation_attributes);
    }
    return output_tensors;
}

// static ttsl::hash::hash_t SparseMatmulDeviceOperation::compute_program_hash(
//     const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

std::tuple<SparseMatmulParams, SparseMatmulInputs> sparse_matmul_build_operation_args(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& sparsity,
    const std::optional<Tensor>& optional_output_tensor,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<const MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    const std::optional<const operations::matmul::MatmulProgramConfig>& program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreCoord>& user_core_coord,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const std::optional<Tensor>& indices,
    const std::optional<Tensor>& bias,
    const ttnn::PrefetcherPipeList& prefetcher_pipes) {
    auto sparse_matmul_attributes = SparseMatmulParams{
        nnz,
        is_input_a_sparse,
        is_input_b_sparse,
        indices.has_value(),  // use_indices
        bias.has_value(),     // use_bias
        program_config,
        memory_config.has_value() ? memory_config.value() : ttnn::DRAM_MEMORY_CONFIG,
        dtype,
        compute_kernel_config,
        user_core_coord,
        output_tile,
        global_cb,
        sub_device_id,
        prefetcher_pipes};

    auto parameters = create_sparse_matmul_attributes(
        input_tensor_a, input_tensor_b, sparsity, sparse_matmul_attributes, {optional_output_tensor});

    // The indices operand (if any) rides in optional_input_tensors[0]; presence there is the sole
    // trigger for indexed/gather mode. When absent, optional_input_tensors stays empty and every
    // downstream path is byte-for-byte identical to the dense sparsity-scan behavior.
    std::vector<std::optional<const Tensor>> optional_inputs;
    if (indices.has_value()) {
        optional_inputs.emplace_back(indices);
    }
    // The per-group bias rides in optional_input_tensors[1] and needs the group ids in slot 0.
    if (bias.has_value()) {
        TT_FATAL(indices.has_value(), "sparse_matmul bias requires indices (indexed/gather mode)");
        optional_inputs.emplace_back(bias);
    }

    return {
        parameters,
        SparseMatmulInputs{{input_tensor_a, input_tensor_b, sparsity}, optional_inputs, {optional_output_tensor}}};
}

SparseMatmulDeviceOperation::tensor_return_value_t sparse_matmul(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& sparsity,
    const std::optional<Tensor>& optional_output_tensor,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<const MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    const std::optional<const operations::matmul::MatmulProgramConfig>& program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreCoord>& user_core_coord,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const std::optional<Tensor>& indices,
    const std::optional<Tensor>& bias,
    const ttnn::PrefetcherPipeList& prefetcher_pipes) {
    auto [params, inputs] = sparse_matmul_build_operation_args(
        input_tensor_a,
        input_tensor_b,
        sparsity,
        optional_output_tensor,
        nnz,
        is_input_a_sparse,
        is_input_b_sparse,
        memory_config,
        std::move(dtype),
        program_config,
        std::move(compute_kernel_config),
        user_core_coord,
        output_tile,
        global_cb,
        sub_device_id,
        indices,
        bias,
        prefetcher_pipes);
    if (!params.prefetcher_pipes.empty()) {
        // The request goes out ahead of the program, so it is validated here as well as in launch: a
        // request whose matmul is then rejected leaves the prefetcher blocked on a pipe ring nothing
        // drains, and stop_tensor_prefetcher hangs behind it.
        SparseMatmulDeviceOperation::validate_on_program_cache_miss(params, inputs);
        std::optional<Tensor>& output = inputs.optional_output_tensors.at(0);
        if (!output.has_value()) {
            // Launch zero-fills a supplied output, so only allocate it here.
            output = create_device_tensor(
                SparseMatmulDeviceOperation::compute_output_specs(params, inputs).at(0), input_tensor_a.device());
        }
        input_tensor_a.mesh_buffer().address();
        (indices.has_value() ? *indices : sparsity).mesh_buffer().address();
        output->mesh_buffer().address();
        queue_in1_tensor_prefetcher_request(params, inputs);
    }
    return ttnn::device_operation::launch<SparseMatmulDeviceOperation>(params, inputs);
}

SparseMatmulParams create_sparse_matmul_attributes(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& /*sparsity*/,
    const SparseMatmulParams& parameters,
    const std::vector<std::optional<Tensor>>& optional_output_tensors) {
    auto matmul_attributes = MatmulParams{
        parameters.program_config,
        /*bcast_batch=*/std::nullopt,
        parameters.output_mem_config,
        parameters.output_dtype,
        parameters.compute_kernel_config,
        /*untilize_out=*/false,
        parameters.user_core_coord,
        /*user_fused_activation=*/std::nullopt,
        /*user_run_batched=*/false,
        /*transpose_a=*/false,
        /*transpose_b=*/false,
        parameters.output_tile,
        parameters.global_cb,
        parameters.sub_device_id};

    auto matmul_struct =
        create_matmul_attributes(input_tensor_a, input_tensor_b, matmul_attributes, {optional_output_tensors.at(0)});
    if (matmul_struct.program_config.has_value()) {
        auto device_grid = input_tensor_a.device()->compute_with_storage_grid_size();
        operations::matmul::normalize_program_config(matmul_struct.program_config.value(), device_grid);
    }
    return SparseMatmulParams{
        parameters.nnz,
        parameters.is_input_a_sparse,
        parameters.is_input_b_sparse,
        parameters.use_indices,
        parameters.use_bias,
        matmul_struct.program_config,
        matmul_struct.output_mem_config,
        matmul_struct.output_dtype,
        matmul_struct.compute_kernel_config,
        matmul_struct.user_core_coord,
        matmul_struct.output_tile,
        matmul_struct.global_cb,
        matmul_struct.sub_device_id,
        // Not routed through MatmulParams above: create_matmul_attributes would validate the pipes
        // against the dense matmul's program config rules, and the sparse op validates its own.
        parameters.prefetcher_pipes};
}
}  // namespace ttnn::prim
