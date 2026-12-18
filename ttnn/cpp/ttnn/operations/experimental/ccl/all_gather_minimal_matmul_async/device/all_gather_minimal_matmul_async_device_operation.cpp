// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_minimal_matmul_async_device_operation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include "all_gather_minimal_matmul_async_program_factory.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/device_operation_detail.hpp"

#include <tt-metalium/discovery/hal.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

using operations::common::folded_rows;

// Every operand the kernels address must be an allocated buffer on the activation's device. Checked on misses and
// again on hits: the row-free hash does not pin where a same-spec tensor lives, and the hit path writes its raw
// address into the program.
void validate_operands_on_device(const AllGatherMinimalMatmulAsyncInputs& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    TT_FATAL(
        act_tensor.storage_type() == StorageType::DEVICE && act_tensor.is_allocated(),
        "all_gather_minimal_matmul_async activation must be allocated in a device buffer");
    const auto check = [&act_tensor](const Tensor& tensor, const char* name) {
        TT_FATAL(
            tensor.storage_type() == StorageType::DEVICE && tensor.is_allocated(),
            "all_gather_minimal_matmul_async {} must be allocated in a device buffer",
            name);
        TT_FATAL(
            tensor.device() == act_tensor.device(),
            "all_gather_minimal_matmul_async {} must be on the same device as the activation",
            name);
    };
    check(tensor_args.weight_tensor, "weight");
    if (tensor_args.bias_tensor.has_value()) {
        check(*tensor_args.bias_tensor, "bias");
    }
    if (tensor_args.persistent_output_buffer.has_value()) {
        check(*tensor_args.persistent_output_buffer, "persistent_output_buffer");
    }
    if (tensor_args.fused_ternary_input_a.has_value()) {
        check(*tensor_args.fused_ternary_input_a, "fused_ternary_input_a");
    }
    if (tensor_args.fused_ternary_input_b.has_value()) {
        check(*tensor_args.fused_ternary_input_b, "fused_ternary_input_b");
    }
    if (tensor_args.persistent_weight_buffer.has_value()) {
        check(*tensor_args.persistent_weight_buffer, "persistent_weight_buffer");
    }
}

// The checks that depend on M: cheap enough to run on every program-cache hit, and (with the device checks
// above) the ones that must, since the hash carries no row count for the input, the gather buffer or the
// ternaries.
void validate_rows(
    const AllGatherMinimalMatmulAsyncParams& attributes, const AllGatherMinimalMatmulAsyncInputs& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    const uint32_t M = agmm_m(attributes, act_tensor);
    const uint32_t K = agmm_k_per_device(attributes, act_tensor) * attributes.ring_size;
    TT_FATAL(
        M > 0 && M % TILE_HEIGHT == 0,
        "all_gather_minimal_matmul_async activation rows ({}) must be a positive multiple of {}",
        M,
        TILE_HEIGHT);
    if (tensor_args.persistent_output_buffer.has_value()) {
        const auto& ag = tensor_args.persistent_output_buffer.value();
        const uint32_t ag_rows = folded_rows(ag);
        TT_FATAL(
            ag.padded_shape()[-1] == K && ag_rows >= M,
            "all_gather_minimal_matmul_async persistent_output_buffer must be [>= M={}, K={}], got [{}, {}]",
            M,
            K,
            ag_rows,
            ag.padded_shape()[-1]);
        TT_FATAL(
            ag.dtype() == act_tensor.dtype(),
            "all_gather_minimal_matmul_async persistent_output_buffer dtype ({}) must match the input's ({})",
            ag.dtype(),
            act_tensor.dtype());
    }
    if (attributes.fused_ternary_scalar.has_value() && tensor_args.fused_ternary_input_a.has_value() &&
        tensor_args.fused_ternary_input_b.has_value()) {
        // Logical rows as on the unfused op; folded rows because the kernels read the flat tile grid.
        const auto& ternary_a = tensor_args.fused_ternary_input_a.value();
        const auto& ternary_b = tensor_args.fused_ternary_input_b.value();
        const uint32_t M_logical = act_tensor.logical_shape()[-2];
        const uint32_t a_rows = folded_rows(ternary_a);
        const uint32_t b_rows = folded_rows(ternary_b);
        TT_FATAL(
            ternary_a.logical_shape()[-2] == M_logical && a_rows == M,
            "fused_ternary_input_a must hold the activation's rows (M={}, {} folded), got shape {} ({} folded)",
            M_logical,
            M,
            ternary_a.logical_shape(),
            a_rows);
        if (ternary_b.logical_shape()[-2] == 1) {
            // A [..., 1, N] gate is broadcast from tile row 0, so it cannot carry one gate per batch.
            TT_FATAL(
                b_rows == TILE_HEIGHT,
                "fused_ternary_input_b broadcasts over the rows only when every upper dim is 1, got shape {}",
                ternary_b.logical_shape());
        } else {
            TT_FATAL(
                ternary_b.logical_shape()[-2] == M_logical && b_rows == M,
                "fused_ternary_input_b must be one row or the activation's rows (M={}, {} folded), got {} ({} folded)",
                M_logical,
                M,
                ternary_b.logical_shape(),
                b_rows);
        }
    }
}

using BlockSizes = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

// The padded shape, orientation, grid and M / N blocks the factory builds the program with, for the program hash and
// validation. Without a config the factory picks the block sizes from the shape (default_blocks).
struct AgmmLayout {
    uint32_t M = 0, K = 0, N = 0;
    bool fabric_2d = false, transposed = false;
    CoreCoord grid;
    std::optional<BlockSizes> default_blocks;
    uint32_t M_block_tiles = 0, N_block_tiles = 0;
};

AgmmLayout agmm_layout(
    const AllGatherMinimalMatmulAsyncParams& attributes, const AllGatherMinimalMatmulAsyncInputs& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    const auto& config = attributes.config;
    AgmmLayout layout;
    layout.M = agmm_m(attributes, act_tensor);
    layout.K = agmm_k_per_device(attributes, act_tensor) * attributes.ring_size;
    layout.N = agmm_n(attributes, tensor_args.weight_tensor);
    layout.fabric_2d = tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*act_tensor.device()));
    layout.transposed = resolve_transpose_core_grid(attributes, layout.M, layout.N, layout.fabric_2d);
    layout.grid = config.has_value() ? config->compute_with_storage_grid_size
                                     : act_tensor.device()->compute_with_storage_grid_size();
    if (config.has_value()) {
        layout.M_block_tiles = config->M_block_size;
        layout.N_block_tiles = config->N_block_size;
    } else {
        const bool fp32_dest_acc_en =
            std::get<2>(get_compute_kernel_config_args(act_tensor.device()->arch(), attributes.compute_kernel_config));
        layout.default_blocks = default_block_sizes(layout.M, layout.K, layout.N, fp32_dest_acc_en);
        layout.M_block_tiles = std::get<0>(*layout.default_blocks);
        layout.N_block_tiles = std::get<2>(*layout.default_blocks);
    }
    return layout;
}

}  // namespace

AllGatherMinimalMatmulAsyncOp::program_factory_t AllGatherMinimalMatmulAsyncOp::select_program_factory(
    const operation_attributes_t& /*args*/, const tensor_args_t& /*tensor_args*/) {
    return AllGatherMinimalMatmulAsyncProgramFactory{};
}

void AllGatherMinimalMatmulAsyncOp::validate_on_program_cache_hit(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    validate_operands_on_device(tensor_args);
    validate_rows(attributes, tensor_args);
}

// Everything that changes the kernels, the CBs or the per-core layout, minus the row count of the
// row-varying tensors. Sharded tensors keep their full spec: their accessor args carry the shape. The same
// holds for the outputs the op creates: in a sharded memory config their accessor args carry the row count,
// so the activation keeps its rows in the key there.
ttsl::hash::hash_t AllGatherMinimalMatmulAsyncOp::compute_program_hash(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    const auto& weight_tensor = tensor_args.weight_tensor;
    const auto rows_free = [](const std::optional<Tensor>& tensor) -> ttsl::hash::hash_t {
        if (tensor.has_value() && tensor->is_sharded()) {
            return ttsl::hash::hash_objects_with_default_seed(true, tensor->tensor_spec());
        }
        return ttnn::operations::common::hash_spec_without_rows(tensor);
    };
    const bool output_sharded = attributes.output_mem_config.value_or(act_tensor.memory_config()).is_sharded();
    // An explicit config is in `attributes`; without one the factory picks the block sizes from the shape, so
    // fold the ones it would pick.
    const AgmmLayout layout = agmm_layout(attributes, tensor_args);
    // The factory sizes the output buffer to one row when each core has a single M block (agmm_single_m_block); the
    // row count is not in the hash. Whether it may: a superset of where it does, which only splits the cache further.
    const bool one_row_output = agmm_single_m_block(
        layout.M / tt::constants::TILE_HEIGHT, layout.M_block_tiles, layout.transposed ? layout.grid.x : layout.grid.y);
    return ttsl::hash::hash_objects_with_default_seed(
        attributes,
        layout.transposed,
        layout.default_blocks,
        // With gather_in1 the gathered operand is in1, not the activation whose rows change per call: all of its spec
        // stays in the key.
        output_sharded || attributes.gather_in1
            ? ttsl::hash::hash_objects_with_default_seed(true, act_tensor.tensor_spec())
            : rows_free(act_tensor),
        weight_tensor.tensor_spec(),
        tensor_args.bias_tensor,
        rows_free(tensor_args.persistent_output_buffer),
        rows_free(tensor_args.fused_ternary_input_a),
        rows_free(tensor_args.fused_ternary_input_b),
        attributes.fused_ternary_scalar.has_value(),
        tensor_args.persistent_weight_buffer,
        one_row_output);
}

void AllGatherMinimalMatmulAsyncOp::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    const auto& weight_tensor = tensor_args.weight_tensor;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool has_addcmul = attributes.fused_ternary_scalar.has_value();
    const Tensor* bias_ptr = has_bias ? &tensor_args.bias_tensor.value() : nullptr;

    // Device/storage checks, repeated on every cache hit.
    validate_operands_on_device(tensor_args);

    TT_FATAL(
        !(attributes.use_mcast && tensor_args.persistent_weight_buffer.has_value()),
        "all_gather_minimal_matmul_async: use_mcast is not ported to FSDP");

    // Layout requirements: all inputs must be TILE layout
    TT_FATAL(
        act_tensor.layout() == Layout::TILE && weight_tensor.layout() == Layout::TILE,
        "all_gather_minimal_matmul_async requires TILE layout for activation and weight");
    if (has_bias) {
        TT_FATAL(bias_ptr->layout() == Layout::TILE, "all_gather_minimal_matmul_async requires TILE layout for bias");
    }

    // DType constraints: support BFLOAT16, BFLOAT8_B, BFLOAT4_B and FLOAT32
    auto dtype_supported = [](tt::tt_metal::DataType dt) {
        return dt == DataType::BFLOAT16 || dt == DataType::BFLOAT8_B || dt == DataType::BFLOAT4_B ||
               dt == DataType::FLOAT32;
    };
    TT_FATAL(
        dtype_supported(act_tensor.dtype()) && dtype_supported(weight_tensor.dtype()),
        "all_gather_minimal_matmul_async supports only BFLOAT16, BFLOAT8_B, BFLOAT4_B, and FLOAT32 for inputs");

    // Bias dtype constraint, if present
    if (has_bias) {
        TT_FATAL(
            dtype_supported(bias_ptr->dtype()),
            "all_gather_minimal_matmul_async supports only BFLOAT16, BFLOAT8_B, and BFLOAT4_B for bias");
    }

    // Shape constraints
    const auto& a_logical = act_tensor.logical_shape();
    const auto& w_logical = weight_tensor.logical_shape();
    TT_FATAL(
        a_logical.rank() >= 2 && w_logical.rank() >= 2, "all_gather_minimal_matmul_async expects rank >= 2 tensors");

    // With gather_in1, act_tensor is the caller's in1 (gathered) and weight_tensor its activation [..., M, K].
    const bool gather_in1 = attributes.gather_in1;
    const bool stripes_are_rows = agmm_stripes_are_rows(attributes);
    TT_FATAL(gather_in1 || !attributes.transpose_b, "all_gather_minimal_matmul_async transpose_b needs gather_in1");

    // Allow upper-dim broadcasting on activation (LHS): activation may have arbitrary upper dims
    const auto& unbatched_logical = gather_in1 ? a_logical : w_logical;
    for (int i = 0; i < static_cast<int>(unbatched_logical.rank()) - 2; ++i) {
        TT_FATAL(unbatched_logical[i] == 1, "all_gather_minimal_matmul_async weight must have 1 in all dims < -2");
    }

    const uint32_t M = stripes_are_rows ? a_logical[-1] : a_logical[-2];
    const uint32_t K_per_device = stripes_are_rows ? a_logical[-2] : a_logical[-1];
    const uint32_t K = K_per_device * attributes.ring_size;
    // The shards are gathered tile by tile, so one that ends inside a tile would leave padding inside K.
    TT_FATAL(
        !gather_in1 || attributes.ring_size == 1 || K_per_device % TILE_WIDTH == 0,
        "all_gather_minimal_matmul_async gather_in1 requires K per device ({}) to be a multiple of {}",
        K_per_device,
        TILE_WIDTH);
    // When FSDP fusion is active, the weight is sharded along K across `fsdp_ring_size`
    // devices, so the per-device weight only holds K/fsdp_ring_size of the K dim.
    const uint32_t K_w = gather_in1 ? w_logical[-1] : w_logical[-2] * attributes.fsdp_ring_size;
    const uint32_t N = gather_in1 ? w_logical[-2] : w_logical[-1];

    TT_FATAL(K == K_w, "all_gather_minimal_matmul_async inner dimensions must match, got K={} and K_w={}", K, K_w);
    TT_FATAL(M > 0 && K > 0 && N > 0, "all_gather_minimal_matmul_async dimensions must be positive");
    validate_rows(attributes, tensor_args);
    // The orientation and grid the program will use (as in compute_program_hash).
    const AgmmLayout layout = agmm_layout(attributes, tensor_args);
    if (gather_in1) {
        TT_FATAL(
            !has_bias && !has_addcmul && !tensor_args.fused_ternary_input_a.has_value() &&
                !tensor_args.fused_ternary_input_b.has_value() && !attributes.fuse_swiglu &&
                !attributes.fused_activation.has_value() && attributes.chunks == 1 && attributes.chunk_sizes.empty() &&
                !attributes.fsdp_cluster_axis.has_value() && !attributes.use_mcast && !layout.transposed,
            "all_gather_minimal_matmul_async gather_in1 does not support a bias, addcmul, SwiGLU, an activation, "
            "chunks, FSDP fusion, use_mcast or the transposed core grid.");
    }

    TT_FATAL(
        !layout.fabric_2d || !tensor_args.persistent_weight_buffer.has_value(),
        "all_gather_minimal_matmul_async: FSDP is not ported to Fabric2D");
    TT_FATAL(
        !attributes.use_mcast || !layout.fabric_2d || !layout.transposed,
        "all_gather_minimal_matmul_async: use_mcast on the transposed grid is not ported to Fabric2D");
    // The transposed grid's in0 muxes take the device's last core row (without a config the grid is the whole device).
    TT_FATAL(
        !layout.fabric_2d || !layout.transposed ||
            layout.grid.y < act_tensor.device()->compute_with_storage_grid_size().y,
        "all_gather_minimal_matmul_async: the transposed grid on Fabric2D must leave the last core row free for the "
        "in0 muxes, got {} rows",
        layout.grid.y);
    TT_FATAL(
        !layout.fabric_2d || !layout.transposed || (!has_bias && !has_addcmul),
        "all_gather_minimal_matmul_async: the transposed grid on Fabric2D does not yet take a bias or addcmul");

    if (attributes.swiglu_last_chunk) {
        TT_FATAL(attributes.chunks >= 2, "swiglu_last_chunk needs at least 2 chunks, got {}", attributes.chunks);
        TT_FATAL(
            !attributes.fuse_swiglu && !attributes.fused_activation.has_value() && !has_addcmul &&
                !tensor_args.bias_tensor.has_value() && !attributes.fsdp_cluster_axis.has_value(),
            "swiglu_last_chunk does not combine with fuse_swiglu / fused_activation / addcmul / bias / FSDP");
        TT_FATAL(
            attributes.chunk_sizes.size() == static_cast<size_t>(attributes.chunks) &&
                attributes.chunk_sizes.back() % (2 * tt::constants::TILE_WIDTH) == 0,
            "swiglu_last_chunk needs explicit chunk_sizes with an even tile count for the SwiGLU chunk");
    }

    if (attributes.fuse_swiglu) {
        TT_FATAL(
            !attributes.fused_activation.has_value() && !has_addcmul,
            "all_gather_minimal_matmul_async fuse_swiglu is mutually exclusive with fused_activation / ternary");
        TT_FATAL(attributes.chunks == 1, "all_gather_minimal_matmul_async fuse_swiglu does not yet support chunks > 1");
        TT_FATAL(
            N % (2 * tt::constants::TILE_WIDTH) == 0,
            "all_gather_minimal_matmul_async fuse_swiglu requires weight width N={} to be a multiple of "
            "2*TILE_WIDTH={}",
            N,
            2 * tt::constants::TILE_WIDTH);
    }

    if (attributes.swiglu_mode == SwigluMode::Oai) {
        TT_FATAL(
            !attributes.situ_beta.has_value() && !attributes.situ_linear_beta.has_value(),
            "all_gather_minimal_matmul_async swiglu_mode Oai does not combine with the SiTU betas");
    }
    if (attributes.situ_beta.has_value() || attributes.situ_linear_beta.has_value()) {
        TT_FATAL(
            attributes.fuse_swiglu,
            "all_gather_minimal_matmul_async situ_beta / situ_linear_beta select the fused GLU and need fuse_swiglu");
        TT_FATAL(
            attributes.situ_beta.has_value() && attributes.situ_linear_beta.has_value(),
            "all_gather_minimal_matmul_async SiTU-GLU needs both situ_beta and situ_linear_beta");
        TT_FATAL(
            std::isfinite(*attributes.situ_beta) && std::isfinite(*attributes.situ_linear_beta) &&
                *attributes.situ_beta > 0.0f && *attributes.situ_linear_beta > 0.0f,
            "all_gather_minimal_matmul_async SiTU-GLU betas must be finite and positive (got {}, {})",
            *attributes.situ_beta,
            *attributes.situ_linear_beta);
        // The SiTU-GLU SFPU function builds on softcap, which exists on Blackhole only (api/compute/situ_glu.h).
        TT_FATAL(
            act_tensor.device()->arch() == tt::ARCH::BLACKHOLE,
            "all_gather_minimal_matmul_async SiTU-GLU is Blackhole only");
    }

    // FSDP fusion validation
    if (attributes.fsdp_cluster_axis.has_value()) {
        TT_FATAL(
            attributes.fsdp_ring_size > 1,
            "fsdp_cluster_axis is set but fsdp_ring_size is {} (expected > 1)",
            attributes.fsdp_ring_size);
        TT_FATAL(
            attributes.topology == ttnn::ccl::Topology::Linear,
            "FSDP-fused all_gather_minimal_matmul_async requires TP topology Linear (got {})",
            static_cast<uint32_t>(attributes.topology));
        TT_FATAL(
            attributes.fsdp_topology == ttnn::ccl::Topology::Linear,
            "FSDP-fused all_gather_minimal_matmul_async requires FSDP topology Linear (got {})",
            static_cast<uint32_t>(attributes.fsdp_topology));
        TT_FATAL(
            attributes.ring_size == attributes.fsdp_ring_size,
            "FSDP-fused all_gather_minimal_matmul_async requires ring_size == fsdp_ring_size (got {} vs {})",
            attributes.ring_size,
            attributes.fsdp_ring_size);
        TT_FATAL(
            !attributes.cluster_axis.has_value() ||
                attributes.cluster_axis.value() != attributes.fsdp_cluster_axis.value(),
            "fsdp_cluster_axis ({}) must not equal cluster_axis ({})",
            attributes.fsdp_cluster_axis.value(),
            attributes.cluster_axis.value_or(0));
        TT_FATAL(
            attributes.fsdp_semaphore.size() >= 2,
            "fsdp_semaphore must have at least 2 entries (ping-pong) when fsdp_cluster_axis is set, got {}",
            attributes.fsdp_semaphore.size());
        // Weight local K must be tile-aligned after FSDP sharding (use logical shape since
        // padded_shape isn't computed until later in this function).
        TT_FATAL(
            w_logical[-2] % TILE_HEIGHT == 0,
            "all_gather_minimal_matmul_async FSDP weight local K must be tile-aligned, got {}",
            w_logical[-2]);
        // persistent_weight_buffer must be provided
        TT_FATAL(
            tensor_args.persistent_weight_buffer.has_value(),
            "persistent_weight_buffer must be provided when fsdp_cluster_axis is set");
        const auto& pwb = tensor_args.persistent_weight_buffer.value();
        TT_FATAL(pwb.layout() == Layout::TILE, "persistent_weight_buffer must be TILE layout");
        const auto& pwb_logical = pwb.logical_shape();
        TT_FATAL(pwb.dtype() == weight_tensor.dtype(), "persistent_weight_buffer dtype must match weight_tensor dtype");
        TT_FATAL(
            pwb_logical[-2] == K && pwb_logical[-1] == N,
            "persistent_weight_buffer shape must be [..., K={}, N={}], got [..., {}, {}]",
            K,
            N,
            pwb_logical[-2],
            pwb_logical[-1]);
    } else {
        TT_FATAL(
            attributes.fsdp_ring_size == 1,
            "fsdp_ring_size must be 1 when fsdp_cluster_axis is not set, got {}",
            attributes.fsdp_ring_size);
    }

    // Validate chunks and dim parameters
    const int32_t chunks = attributes.chunks;
    const int32_t dim = attributes.dim;
    TT_FATAL(chunks >= 1, "minimal_matmul requires chunks >= 1, got chunks={}", chunks);
    TT_FATAL(dim == -1, "minimal_matmul currently only supports dim=-1, got dim={}", dim);

    const auto& explicit_chunk_sizes = attributes.chunk_sizes;
    if (!explicit_chunk_sizes.empty()) {
        // Variable-width chunks: `chunks` widths (elements) that may differ, summing to N.
        TT_FATAL(
            static_cast<int32_t>(explicit_chunk_sizes.size()) == chunks,
            "chunk_sizes must have exactly chunks={} entries, got {}",
            chunks,
            explicit_chunk_sizes.size());
        uint32_t chunk_sizes_sum = 0;
        for (size_t i = 0; i < explicit_chunk_sizes.size(); ++i) {
            const uint32_t width = explicit_chunk_sizes[i];
            TT_FATAL(width > 0, "chunk_sizes[{}] must be > 0", i);
            TT_FATAL(
                width % tt::constants::TILE_WIDTH == 0,
                "chunk_sizes[{}]={} must be a multiple of TILE_WIDTH={}",
                i,
                width,
                tt::constants::TILE_WIDTH);
            chunk_sizes_sum += width;
        }
        TT_FATAL(chunk_sizes_sum == N, "chunk_sizes must sum to the output width N={}, got {}", N, chunk_sizes_sum);
    } else if (chunks > 1) {
        // Uniform split (the default): N must divide evenly and each chunk must be tile-aligned.
        TT_FATAL(N % chunks == 0, "Output width N={} must be divisible by chunks={}", N, chunks);

        const uint32_t N_per_chunk = N / chunks;
        TT_FATAL(
            N_per_chunk % tt::constants::TILE_WIDTH == 0,
            "Each chunk size N/chunks={} must be a multiple of TILE_WIDTH={}",
            N_per_chunk,
            tt::constants::TILE_WIDTH);
    }

    if (has_bias) {
        const auto& b_logical = bias_ptr->logical_shape();
        TT_FATAL(b_logical.rank() >= 1, "all_gather_minimal_matmul_async bias must have rank >= 1");
        // All dims except the last must be 1 (i.e., shape is [..., 1, N])
        for (int i = 0; i < static_cast<int>(b_logical.rank()) - 1; ++i) {
            TT_FATAL(b_logical[i] == 1, "all_gather_minimal_matmul_async bias must be 1 in all dims except the last");
        }
        TT_FATAL(
            b_logical[-1] == N,
            "all_gather_minimal_matmul_async bias last dimension must equal N ({}), got {}",
            N,
            b_logical[-1]);
    }

    // Tile alignment checks (implicitly guaranteed by TILE layout, but assert inner two dims are tile-aligned)
    const auto& a_padded = act_tensor.padded_shape();
    const auto& w_padded = weight_tensor.padded_shape();
    TT_FATAL(
        a_padded[-2] % TILE_HEIGHT == 0 && a_padded[-1] % TILE_WIDTH == 0,
        "all_gather_minimal_matmul_async activation must be tile-aligned");
    TT_FATAL(
        w_padded[-2] % TILE_HEIGHT == 0 && w_padded[-1] % TILE_WIDTH == 0,
        "all_gather_minimal_matmul_async weight must be tile-aligned");
    if (has_bias) {
        const auto& b_padded = bias_ptr->padded_shape();
        TT_FATAL(
            b_padded[-1] % TILE_WIDTH == 0, "all_gather_minimal_matmul_async bias last dimension must be tile-aligned");
    }

    // Validate fused ternary tensors if present
    bool has_ternary_tensors =
        tensor_args.fused_ternary_input_a.has_value() && tensor_args.fused_ternary_input_b.has_value();
    TT_FATAL(
        !(has_ternary_tensors && !has_addcmul),
        "fused_ternary_scalar must be provided when addcmul input tensors are provided");
    if (has_addcmul) {
        TT_FATAL(
            has_ternary_tensors,
            "If fused_ternary_scalar is provided, both fused_ternary_input_a and fused_ternary_input_b must be "
            "provided");

        TT_FATAL(
            !attributes.fused_activation.has_value(),
            "minimal_matmul does not support using fused_activation together with ternary inputs "
            "(dit_minimal_matmul_addcmul_fused). "
            "Please use either fused_activation or ternary inputs, not both.");

        const auto& ternary_a = tensor_args.fused_ternary_input_a.value();
        const auto& ternary_b = tensor_args.fused_ternary_input_b.value();

        TT_FATAL(ternary_a.layout() == Layout::TILE, "fused_ternary_input_a must be TILE layout");
        TT_FATAL(ternary_b.layout() == Layout::TILE, "fused_ternary_input_b must be TILE layout");

        TT_FATAL(
            dtype_supported(ternary_a.dtype()) && dtype_supported(ternary_b.dtype()),
            "fused_ternary tensors must have supported dtypes");

        const auto& ternary_a_logical = ternary_a.logical_shape();
        const auto& ternary_b_logical = ternary_b.logical_shape();

        // Widths only: validate_rows checks the rows here and on every hit.
        TT_FATAL(
            ternary_a_logical[-1] == N,
            "fused_ternary_input_a width ({}) must match the output width N ({})",
            ternary_a_logical[-1],
            N);
        TT_FATAL(
            ternary_b_logical[-1] == N,
            "fused_ternary_input_b width ({}) must match the output width N ({})",
            ternary_b_logical[-1],
            N);
    }

    // Config constraints
    if (attributes.config.has_value()) {
        const auto& cfg = attributes.config.value();
        TT_FATAL(cfg.M_block_size > 0 && cfg.K_block_size > 0 && cfg.N_block_size > 0, "Block sizes must be > 0");

        const uint32_t K_tiles_per_device = agmm_k_per_device(attributes, act_tensor) / TILE_WIDTH;
        // Ring topology uses a bidirectional half-block scheme that requires K_block_size to
        // evenly divide K_tiles_per_device (no tail-block support). Linear topology uses a
        // unidirectional full-block scheme that supports a tail block of K_tiles_per_device %
        // K_block_size tiles (zero-padded in L1 to keep the K_block_size row stride).
        if (attributes.topology != ttnn::ccl::Topology::Linear) {
            TT_FATAL(
                K_tiles_per_device % cfg.K_block_size == 0,
                "K_block_size ({}) must evenly divide the number of K tiles per device ({}) for Ring topology",
                cfg.K_block_size,
                K_tiles_per_device);
        }
        TT_FATAL(
            cfg.K_block_size <= K_tiles_per_device,
            "K_block_size ({}) must be <= K tiles per device ({})",
            cfg.K_block_size,
            K_tiles_per_device);
        TT_FATAL(cfg.subblock_h > 0 && cfg.subblock_w > 0, "Subblock sizes must be > 0");
        TT_FATAL(
            (cfg.M_block_size % cfg.subblock_h) == 0,
            "M_block_size ({}) must be divisible by subblock_h ({})",
            cfg.M_block_size,
            cfg.subblock_h);
        TT_FATAL(
            (cfg.N_block_size % cfg.subblock_w) == 0,
            "N_block_size ({}) must be divisible by subblock_w ({})",
            cfg.N_block_size,
            cfg.subblock_w);

        // Grid must be at least 2x2
        TT_FATAL(
            cfg.compute_with_storage_grid_size.x >= 2 && cfg.compute_with_storage_grid_size.y >= 2,
            "compute_with_storage_grid_size must be >= 2x2");

        // Additional grid checks are performed when creating the program
        auto device_grid = act_tensor.device()->compute_with_storage_grid_size();
        TT_FATAL(
            cfg.compute_with_storage_grid_size.x <= device_grid.x &&
                cfg.compute_with_storage_grid_size.y <= device_grid.y,
            "compute_with_storage_grid_size must be <= device grid size");

        // With gather_in1 the tile multiply needs at least as many columns as rows, or a single column.
        TT_FATAL(
            !gather_in1 || cfg.subblock_h >= cfg.subblock_w || cfg.subblock_h == 1,
            "gather_in1 requires subblock_h ({}) >= subblock_w ({}), or subblock_h == 1",
            cfg.subblock_h,
            cfg.subblock_w);

        const uint32_t max_dest_volume = get_dest_reg_count(attributes.compute_kernel_config);
        TT_FATAL(
            cfg.subblock_h * cfg.subblock_w <= max_dest_volume, "subblock_h * subblock_w must be <= max_dest_volume");
    }

    if (attributes.swiglu_last_chunk) {
        agmm_grouped_n_split(
            attributes.chunk_sizes,
            layout.transposed,
            layout.fabric_2d,
            attributes.use_mcast,
            attributes.topology == ttnn::ccl::Topology::Linear,
            layout.M / TILE_HEIGHT,
            layout.M_block_tiles,
            layout.N_block_tiles,
            layout.transposed ? layout.grid.x : layout.grid.y,
            layout.transposed ? layout.grid.y : layout.grid.x);
    }
}

AllGatherMinimalMatmulAsyncOp::spec_return_value_t AllGatherMinimalMatmulAsyncOp::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& in0_input_tensor = tensor_args.input_tensor;
    const auto& in1_input_tensor = tensor_args.weight_tensor;
    const auto& in0_input_tensor_shape = in0_input_tensor.logical_shape();
    const auto& in1_input_tensor_shape = in1_input_tensor.logical_shape();
    // SwiGLU halves the output along N (weight is the packed [gate|up] of width 2N).
    const uint32_t N = attributes.fuse_swiglu ? (in1_input_tensor_shape[-1] / 2) : in1_input_tensor_shape[-1];
    const int32_t chunks = attributes.chunks;
    const bool fsdp_fused = attributes.fsdp_cluster_axis.has_value();

    ttnn::Shape intermediate_shape(in0_input_tensor_shape);
    // The gather buffer has the layout the program gathers: with in1 held as [K / ring_size, N], its transpose.
    if (agmm_stripes_are_rows(attributes)) {
        std::swap(intermediate_shape[-2], intermediate_shape[-1]);
    }
    intermediate_shape[-1] = intermediate_shape[-1] * attributes.ring_size;

    const auto& memory_config = attributes.output_mem_config.value_or(in0_input_tensor.memory_config());
    auto dtype = attributes.output_dtype.value_or(in0_input_tensor.dtype());

    // Create specs for output tensors
    // Layout: [activation_gather_intermediate, (optional: weight_gather_intermediate), chunks...]
    std::vector<tt::tt_metal::TensorSpec> output_specs;
    output_specs.reserve(chunks + 1 + (fsdp_fused ? 1 : 0));

    output_specs.push_back(tt::tt_metal::TensorSpec(
        intermediate_shape, TensorLayout(in0_input_tensor.dtype(), PageConfig(Layout::TILE), memory_config)));

    if (fsdp_fused) {
        // Gathered weight intermediate: [K_full, N_local] = [K_local * fsdp_ring_size, N_local].
        // Derive from in1_input_tensor_shape so we don't depend on persistent_weight_buffer being provided.
        ttnn::Shape weight_intermediate_shape(in1_input_tensor_shape);
        weight_intermediate_shape[-2] = weight_intermediate_shape[-2] * attributes.fsdp_ring_size;
        output_specs.push_back(tt::tt_metal::TensorSpec(
            weight_intermediate_shape,
            TensorLayout(in1_input_tensor.dtype(), PageConfig(Layout::TILE), in1_input_tensor.memory_config())));
    }

    if (attributes.gather_in1) {
        // in0 @ gathered(in1): the activation's shape (the local operand here) with in1's N, the gather buffer's rows,
        // as its last dim.
        ttnn::Shape output_shape(in1_input_tensor_shape);
        output_shape[-1] = intermediate_shape[-2];
        output_specs.push_back(tt::tt_metal::TensorSpec(
            output_shape,
            TensorLayout(
                attributes.output_dtype.value_or(in1_input_tensor.dtype()),
                PageConfig(Layout::TILE),
                attributes.output_mem_config.value_or(in1_input_tensor.memory_config()))));
        return output_specs;
    }

    // Per-chunk widths: explicit when given, else the uniform N/chunks split.
    const auto chunk_sizes = resolve_chunk_sizes(attributes, N);
    for (uint32_t c = 0; c < chunk_sizes.size(); ++c) {
        const bool swiglu = attributes.swiglu_last_chunk && c + 1 == chunk_sizes.size();
        const uint32_t chunk_width = swiglu ? chunk_sizes[c] / 2 : chunk_sizes[c];
        ttnn::Shape output_shape(in0_input_tensor_shape);
        output_shape[-1] = chunk_width;
        output_specs.push_back(
            tt::tt_metal::TensorSpec(output_shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory_config)));
    }

    return output_specs;
}

AllGatherMinimalMatmulAsyncOp::tensor_return_value_t AllGatherMinimalMatmulAsyncOp::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    std::vector<Tensor> output_tensors;
    auto* device = tensor_args.input_tensor.device();
    const auto output_specs = compute_output_specs(attributes, tensor_args);
    output_tensors.reserve(output_specs.size());
    const bool fsdp_fused = attributes.fsdp_cluster_axis.has_value();

    // Slot 0: activation gather buffer (persistent_output_buffer or new alloc)
    if (tensor_args.persistent_output_buffer.has_value()) {
        output_tensors.emplace_back(tensor_args.persistent_output_buffer.value());
    } else {
        output_tensors.emplace_back(create_device_tensor(output_specs[0], device));
    }

    // Slot 1 (if FSDP fused): gathered weight buffer (persistent_weight_buffer or new alloc)
    size_t next_idx = 1;
    if (fsdp_fused) {
        if (tensor_args.persistent_weight_buffer.has_value()) {
            output_tensors.emplace_back(tensor_args.persistent_weight_buffer.value());
        } else {
            output_tensors.emplace_back(create_device_tensor(output_specs[1], device));
        }
        next_idx = 2;
    }

    // Remaining slots: chunk outputs
    for (size_t i = next_idx; i < output_specs.size(); ++i) {
        output_tensors.emplace_back(create_device_tensor(output_specs[i], device));
    }

    return output_tensors;
}

std::vector<tt::tt_metal::TensorTopology> AllGatherMinimalMatmulAsyncOp::compute_output_topologies(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    using tt::tt_metal::TensorTopology;
    // Slots follow compute_output_specs: [0] the activation gather buffer (the caller's persistent buffer when given),
    // [1] with FSDP the gathered weight buffer, then one matmul chunk per width resolve_chunk_sizes gives (the explicit
    // chunk_sizes when given, else `chunks` of them), so the count follows from the attributes. A gather buffer carries
    // its tensor's label with Replicate on the gather axis (`cluster_axis` for the activation's last dim,
    // `fsdp_cluster_axis` for the weight's K dim). Every chunk is a column slice of the matmul of the gathered
    // activation by the (gathered) weight, so it takes the union label of {gathered activation, (gathered) weight,
    // bias, the fused addcmul's two ternary operands when present}, as launch() would give a plain matmul: the addcmul
    // is elementwise on the result, so a ternary operand sharded on an axis the result replicates makes the chunk
    // Shard there; SwiGLU acts on the result alone and adds nothing. With no honest gather label (nullopt, already
    // reported) a gather slot keeps its tensor's label and the chunks take the union over those.
    const TensorTopology activation_topology =
        ttnn::operations::ccl::common::all_gather_output_topology(
            tensor_args.input_tensor, attributes.cluster_axis, agmm_stripes_are_rows(attributes) ? -2 : -1)
            .value_or(tensor_args.input_tensor.tensor_topology());
    const bool fsdp_fused = attributes.fsdp_cluster_axis.has_value();
    const TensorTopology weight_topology =
        fsdp_fused ? ttnn::operations::ccl::common::all_gather_output_topology(
                         tensor_args.weight_tensor, attributes.fsdp_cluster_axis, /*gathered_dim=*/-2)
                         .value_or(tensor_args.weight_tensor.tensor_topology())
                   : tensor_args.weight_tensor.tensor_topology();

    // With gather_in1 the gathered operand is in1. A Shard of its N (its rows when it is held as its transpose) is a
    // Shard of the result's last dim, numbered in the result's rank, and of the rows of the gather buffer, [N, K].
    std::optional<TensorTopology> in1_in_result;
    std::optional<TensorTopology> in1_in_buffer;
    if (attributes.gather_in1) {
        const auto in1_rank = static_cast<uint32_t>(tensor_args.input_tensor.logical_shape().rank());
        const uint32_t in1_n_dim = in1_rank - (attributes.transpose_b ? 2 : 1);
        const auto with_n_at = [&](int dim) {
            auto placements = activation_topology.placements();
            for (auto& placement : placements) {
                auto* shard = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&placement);
                if (shard != nullptr &&
                    ttnn::operations::ccl::common::normalize_tensor_dim(shard->dim, in1_rank) == in1_n_dim) {
                    shard->dim = dim;
                }
            }
            return TensorTopology(
                activation_topology.distribution_shape(), std::move(placements), activation_topology.mesh_coords());
        };
        in1_in_result = with_n_at(static_cast<int>(tensor_args.weight_tensor.logical_shape().rank()) - 1);
        in1_in_buffer = with_n_at(static_cast<int>(in1_rank) - 2);
    }

    std::vector<std::reference_wrapper<const TensorTopology>> operands{
        std::cref(in1_in_result ? *in1_in_result : activation_topology), std::cref(weight_topology)};
    if (tensor_args.bias_tensor.has_value()) {
        operands.emplace_back(tensor_args.bias_tensor->tensor_topology());
    }
    if (tensor_args.fused_ternary_input_a.has_value() && tensor_args.fused_ternary_input_b.has_value()) {
        operands.emplace_back(tensor_args.fused_ternary_input_a->tensor_topology());
        operands.emplace_back(tensor_args.fused_ternary_input_b->tensor_topology());
    }
    const TensorTopology matmul_topology = ttnn::operations::ccl::common::union_topology(
        operands, tensor_args.input_tensor.tensor_topology().mesh_coords());

    const size_t num_chunks = attributes.chunk_sizes.empty() ? static_cast<size_t>(std::max(attributes.chunks, 0))
                                                             : attributes.chunk_sizes.size();
    std::vector<TensorTopology> topologies;
    topologies.reserve(1 + (fsdp_fused ? 1 : 0) + num_chunks);
    topologies.push_back(in1_in_buffer ? *in1_in_buffer : activation_topology);
    if (fsdp_fused) {
        topologies.push_back(weight_topology);
    }
    // gather_in1 has one output (compute_output_specs), validation then rejects chunks with its own message.
    topologies.insert(topologies.end(), attributes.gather_in1 ? 1 : num_chunks, matmul_topology);
    return topologies;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<ttnn::Tensor> all_gather_minimal_matmul_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& bias_tensor,
    const std::optional<float> scalar,
    const std::optional<ttnn::Tensor>& addcmul_input_tensor1,
    const std::optional<ttnn::Tensor>& addcmul_input_tensor2,
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation,
    const std::optional<const experimental::prim::MinimalMatmulConfig>& config,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const ttnn::ccl::Topology topology,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    uint32_t num_links,
    std::optional<uint32_t> cluster_axis,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const bool force_transpose,
    uint32_t num_workers_per_link,
    uint32_t num_buffers_per_channel,
    int32_t chunks,
    int32_t dim,
    std::optional<uint32_t> fsdp_cluster_axis,
    const std::vector<GlobalSemaphore>& fsdp_multi_device_global_semaphore,
    const std::optional<ttnn::Tensor>& persistent_weight_buffer,
    std::optional<ttnn::ccl::Topology> fsdp_topology,
    bool fuse_swiglu,
    const std::vector<uint32_t>& chunk_sizes,
    std::optional<bool> transpose_core_grid,
    bool use_mcast,
    bool gather_in1,
    bool transpose_b,
    bool swiglu_last_chunk,
    std::optional<float> situ_beta,
    std::optional<float> situ_linear_beta,
    ttnn::experimental::prim::SwigluMode swiglu_mode) {
    using OperationType = ttnn::experimental::prim::AllGatherMinimalMatmulAsyncOp;
    // fuse_swiglu is SwigluMode::Silu; swiglu_mode selects the fused GLU on its own
    TT_FATAL(
        !fuse_swiglu || swiglu_mode != ttnn::experimental::prim::SwigluMode::Oai,
        "all_gather_minimal_matmul_async: fuse_swiglu (SiLU) and swiglu_mode Oai are exclusive");
    if (fuse_swiglu) {
        swiglu_mode = ttnn::experimental::prim::SwigluMode::Silu;
    }
    fuse_swiglu = swiglu_mode != ttnn::experimental::prim::SwigluMode::Off;

    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi2,
        false /*approx_mode*/,
        true /*fp32_acc*/,
        true /*packer_acc*/);

    uint32_t num_devices = ttnn::ccl::get_topological_dimension(input_tensor, cluster_axis);
    uint32_t fsdp_num_devices =
        fsdp_cluster_axis.has_value() ? ttnn::ccl::get_topological_dimension(input_tensor, fsdp_cluster_axis) : 1;

    bool using_persistent_buffers = persistent_output_buffer.has_value();
    bool using_persistent_weight_buffer = persistent_weight_buffer.has_value();

    tt::tt_fabric::Topology topology_ = ::ttnn::ccl::get_usable_topology(input_tensor, topology, cluster_axis);
    tt::tt_fabric::Topology fsdp_topology_ =
        fsdp_cluster_axis.has_value() ? ::ttnn::ccl::get_usable_topology(input_tensor, fsdp_topology, fsdp_cluster_axis)
                                      : fsdp_topology.value_or(ttnn::ccl::Topology::Ring);

    auto operation_attributes = OperationType::operation_attributes_t{
        config,
        std::move(fused_activation),
        memory_config,
        dtype,
        kernel_config_val,
        num_links,
        num_devices,
        topology_,
        multi_device_global_semaphore,
        cluster_axis,
        barrier_semaphore,
        using_persistent_buffers,
        force_transpose,
        num_workers_per_link,
        num_buffers_per_channel,
        scalar,
        chunks,
        dim,
        fsdp_cluster_axis,
        fsdp_num_devices,
        fsdp_multi_device_global_semaphore,
        using_persistent_weight_buffer,
        fsdp_topology_,
        fuse_swiglu,
        chunk_sizes,
        transpose_core_grid,
        use_mcast,
        gather_in1,
        transpose_b,
        swiglu_last_chunk,
        situ_beta,
        situ_linear_beta,
        swiglu_mode};
    // With gather_in1 the weight is the gathered operand and the activation the local one.
    auto tensor_args = OperationType::tensor_args_t{
        gather_in1 ? weight_tensor : input_tensor,
        gather_in1 ? input_tensor : weight_tensor,
        bias_tensor,
        persistent_output_buffer,
        addcmul_input_tensor1,
        addcmul_input_tensor2,
        persistent_weight_buffer};

    std::vector<Tensor> returned_tensors =
        ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
    // Strip the activation-gather intermediate (slot 0) and, if present, the weight-gather
    // intermediate (slot 1). What's returned are just the chunked matmul outputs.
    size_t strip_count = 1 + (fsdp_cluster_axis.has_value() ? 1 : 0);
    return std::vector<Tensor>(returned_tensors.begin() + strip_count, returned_tensors.end());
}

}  // namespace ttnn::prim
