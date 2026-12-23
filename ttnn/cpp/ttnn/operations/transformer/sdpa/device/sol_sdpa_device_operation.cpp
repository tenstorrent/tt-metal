// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_device_operation.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/device.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_perf_model.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/types.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace sol_sdpa_detail {

namespace ag_dyn = ttnn::experimental::prim::ring_attention_all_gather_async_dynamic;

constexpr uint32_t kSolSupportedBlockSize = 64;
constexpr size_t kSolMaxSinkRanges = 16;

void validate_sol_all_gather_on_miss(
    const ttnn::experimental::prim::RingAttentionAllGatherAsyncParams& ag_attrs,
    const ttnn::experimental::prim::RingAttentionAllGatherAsyncInputs& ag_inputs) {
    const auto& input_tensors = ag_inputs.input_tensor;
    TT_FATAL(
        input_tensors.size() == 2,
        "SolSDPA all-gather expects 2 input tensors (K and V), got {}",
        input_tensors.size());
    TT_FATAL(input_tensors[0].buffer() != nullptr, "SolSDPA all-gather input K must be allocated on device");

    const auto dtype = input_tensors[0].dtype();
    const auto page_size = input_tensors[0].buffer()->page_size();
    for (size_t i = 0; i < input_tensors.size(); ++i) {
        const auto& t = input_tensors[i];
        TT_FATAL(t.layout() == Layout::TILE, "SolSDPA all-gather input {} must be tiled", i);
        TT_FATAL(t.storage_type() == StorageType::DEVICE, "SolSDPA all-gather input {} must be on device", i);
        TT_FATAL(t.buffer() != nullptr, "SolSDPA all-gather input {} must be allocated on device", i);
        TT_FATAL(t.dtype() == dtype, "SolSDPA all-gather input {} dtype mismatch: got {}, expected {}", i, t.dtype(), dtype);
        TT_FATAL(
            t.buffer()->page_size() == page_size,
            "SolSDPA all-gather input {} page size mismatch: got {}, expected {}",
            i,
            t.buffer()->page_size(),
            page_size);
    }

    TT_FATAL(ag_attrs.num_links > 0, "SolSDPA num_links must be > 0, got {}", ag_attrs.num_links);
    TT_FATAL(!ag_attrs.full_mesh, "SolSDPA ring gather operates along one cluster_axis");

    const size_t num_ag_semaphores = ag_attrs.semaphore.size();
    TT_FATAL(
        num_ag_semaphores > std::max(ag_dyn::kForwardSemaphoreIdx, ag_dyn::kBackwardSemaphoreIdx),
        "SolSDPA ring mode needs {} all-gather semaphores, got {}",
        std::max(ag_dyn::kForwardSemaphoreIdx, ag_dyn::kBackwardSemaphoreIdx) + 1,
        num_ag_semaphores);

    const auto& output_tensors = ag_inputs.persistent_output_buffer;
    TT_FATAL(
        output_tensors.size() == input_tensors.size(),
        "SolSDPA all-gather output count ({}) must match input count ({})",
        output_tensors.size(),
        input_tensors.size());
    for (size_t i = 0; i < output_tensors.size(); ++i) {
        TT_FATAL(output_tensors[i].has_value(), "SolSDPA ring mode requires persistent all-gather buffer {}", i);
        const auto& out_t = output_tensors[i].value();
        TT_FATAL(out_t.layout() == Layout::TILE, "SolSDPA gathered tensor {} must be tiled", i);
        TT_FATAL(out_t.storage_type() == StorageType::DEVICE, "SolSDPA gathered tensor {} must be on device", i);
        TT_FATAL(out_t.buffer() != nullptr, "SolSDPA gathered tensor {} must be allocated on device", i);
        TT_FATAL(out_t.dtype() == dtype, "SolSDPA gathered tensor {} dtype must match K/V ({})", i, dtype);
        TT_FATAL(
            out_t.buffer()->page_size() == page_size,
            "SolSDPA gathered tensor {} page size mismatch",
            i);
        TT_FATAL(
            out_t.memory_config() == ag_attrs.output_mem_config,
            "SolSDPA gathered tensor {} memory config mismatch",
            i);

        const auto out_shape = out_t.logical_shape();
        auto expected = input_tensors[i].logical_shape();
        expected[ag_attrs.dim] *= ag_attrs.ring_size;
        for (int d = 0; d < static_cast<int>(out_shape.rank()); ++d) {
            if (d == ag_attrs.dim) {
                TT_FATAL(
                    out_shape[d] >= expected[d],
                    "SolSDPA gathered tensor {} dim {} too small: got {}, expected >= {}",
                    i,
                    d,
                    out_shape[d],
                    expected[d]);
            } else {
                TT_FATAL(
                    out_shape[d] == expected[d],
                    "SolSDPA gathered tensor {} dim {} mismatch: got {}, expected {}",
                    i,
                    d,
                    out_shape[d],
                    expected[d]);
            }
        }
    }
}

}  // namespace sol_sdpa_detail

void SolSDPADeviceOperation::validate_on_program_cache_miss(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args) {
    const auto& q = tensor_args.input_q;
    const auto& k = tensor_args.input_k;
    const auto& v = tensor_args.input_v;
    const auto& pk = tensor_args.pooled_k;
    const bool packed_kvc = !tensor_args.pooled_v.has_value();
    const auto& thresh = tensor_args.thresholds;

    TT_FATAL(
        args.block_size == sol_sdpa_detail::kSolSupportedBlockSize,
        "SolSDPA supports block_size == {} only, got {}",
        sol_sdpa_detail::kSolSupportedBlockSize,
        args.block_size);
    TT_FATAL(
        args.program_config.q_chunk_size == 0 || args.program_config.q_chunk_size == args.block_size,
        "SolSDPA requires q_chunk_size == {} (or 0), got {}",
        args.block_size,
        args.program_config.q_chunk_size);
    TT_FATAL(
        !args.scale.has_value() || (std::isfinite(*args.scale) && *args.scale > 0.0f),
        "SolSDPA scale must be finite and positive, got {}",
        args.scale.value_or(0.0f));
    TT_FATAL(
        args.sink_ranges_flat.size() % 2 == 0 && args.num_sinks() <= sol_sdpa_detail::kSolMaxSinkRanges,
        "SolSDPA supports at most {} sink_ranges, got {}",
        sol_sdpa_detail::kSolMaxSinkRanges,
        args.num_sinks());
    TT_FATAL(args.ring_size >= 1 && args.ring_size <= 32, "SolSDPA ring_size must be in [1, 32], got {}", args.ring_size);

    const auto kv_dtype = k.dtype();
    TT_FATAL(
        q.dtype() == DataType::BFLOAT16,
        "SolSDPA requires Q in BFLOAT16, got {}",
        q.dtype());
    TT_FATAL(
        kv_dtype == DataType::BFLOAT16 || kv_dtype == DataType::BFLOAT8_B,
        "SolSDPA requires K/V in BFLOAT16 or BFLOAT8_B, got {}",
        kv_dtype);
    TT_FATAL(v.dtype() == kv_dtype, "SolSDPA K and V dtypes must match: K={}, V={}", kv_dtype, v.dtype());

    std::vector<const Tensor*> tiled_inputs = {&q, &k, &v, &pk};
    if (!packed_kvc) {
        tiled_inputs.push_back(&(*tensor_args.pooled_v));
    }
    for (const auto* t : tiled_inputs) {
        TT_FATAL(t->storage_type() == StorageType::DEVICE, "SolSDPA tiled inputs must be on device");
        TT_FATAL(t->buffer() != nullptr, "SolSDPA tiled inputs must be allocated");
        TT_FATAL(t->layout() == Layout::TILE, "SolSDPA Q/K/V/pooled_k/pooled_v must be TILE layout");
        TT_FATAL(
            t->buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "SolSDPA Q/K/V/pooled_k/pooled_v must be in DRAM");
        const auto& ls = t->logical_shape();
        const auto& ps = t->padded_shape();
        TT_FATAL(ls[0] == ps[0] && ls[1] == ps[1] && ls[3] == ps[3], "SolSDPA allows padding only on sequence dim");
    }
    TT_FATAL(
        pk.dtype() == kv_dtype && (packed_kvc || tensor_args.pooled_v->dtype() == kv_dtype),
        "SolSDPA pooled_k ({}) and pooled_v must match K/V dtype ({})",
        pk.dtype(),
        kv_dtype);

    const auto& q_shape = q.logical_shape();
    const auto& k_shape = k.logical_shape();
    const auto& v_shape = v.logical_shape();
    const uint32_t B = q_shape[0];
    const uint32_t H = q_shape[1];
    const uint32_t R = q_shape[2];
    const uint32_t D = q_shape[3];

    TT_FATAL(B == 1, "SolSDPA supports batch size 1 only, got {}", B);
    TT_FATAL(H > 0, "SolSDPA num_heads must be > 0");
    TT_FATAL(R > 0 && R % tt::constants::TILE_HEIGHT == 0, "SolSDPA R ({}) must be a positive multiple of 32", R);
    TT_FATAL(D > 0 && D % tt::constants::TILE_WIDTH == 0, "SolSDPA D ({}) must be a positive multiple of 32", D);
    TT_FATAL(
        k_shape == q_shape && v_shape == q_shape,
        "SolSDPA requires MHA with matching Q/K/V shapes: Q={}, K={}, V={}",
        q_shape,
        k_shape,
        v_shape);
    TT_FATAL(
        q.padded_shape()[2] == R && k.padded_shape()[2] == R && v.padded_shape()[2] == R,
        "SolSDPA requires Q/K/V logical and padded sequence lengths to match");

    const uint32_t nb = tt::div_up(R, args.block_size);

    // thresholds: [1, H, 1, nb_pad] ROW_MAJOR float32 in DRAM
    TT_FATAL(
        thresh.storage_type() == StorageType::DEVICE && thresh.buffer() != nullptr &&
            thresh.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
        "SolSDPA thresholds must be allocated in DRAM");
    TT_FATAL(
        thresh.layout() == Layout::ROW_MAJOR && thresh.dtype() == DataType::FLOAT32,
        "SolSDPA thresholds must be ROW_MAJOR FLOAT32, got {} {}",
        thresh.layout(),
        thresh.dtype());
    const auto& th_shape = thresh.logical_shape();
    TT_FATAL(
        th_shape.rank() == 4 && th_shape[0] == 1 && th_shape[1] == H && th_shape[2] == 1,
        "SolSDPA thresholds must have shape [1, H={}, 1, nb_pad], got {}",
        H,
        th_shape);
    const uint32_t nb_pad = th_shape[3];
    TT_FATAL(nb_pad >= nb, "SolSDPA thresholds nb_pad ({}) must be >= nb ({})", nb_pad, nb);
    TT_FATAL(
        args.ring_size == 1 || nb_pad % tt::constants::TILE_HEIGHT == 0,
        "SolSDPA ring mode requires nb_pad ({}) to be a multiple of 32",
        nb_pad);

    // pooled_k / pooled_v: either separate [1, H, ring_size * nb_pad, D] tensors, or a single packed
    // kvc tensor [1, 2*H, ring_size * nb_pad, D] (heads 0..H-1 = KC, H..2H-1 = VC) with pooled_v omitted.
    const uint32_t total_pooled_rows = args.ring_size * nb_pad;
    const uint32_t expected_pooled_h = packed_kvc ? (2 * H) : H;
    TT_FATAL(
        pk.logical_shape()[0] == 1 && pk.logical_shape()[1] == expected_pooled_h &&
            pk.logical_shape()[2] == total_pooled_rows && pk.logical_shape()[3] == D &&
            (packed_kvc || tensor_args.pooled_v->logical_shape() == pk.logical_shape()),
        "SolSDPA pooled_k / pooled_v must have shape [1, H={} (or packed 2*H={}), ring_size*nb_pad={}, D={}], "
        "got pk={} (packed_kvc={})",
        H,
        2 * H,
        total_pooled_rows,
        D,
        pk.logical_shape(),
        packed_kvc);

    if (args.ring_size > 1) {
        TT_FATAL(
            args.all_gather_operation_attributes.has_value() && args.all_gather_tensor_args.has_value(),
            "SolSDPA ring_size > 1 requires all-gather attributes and tensor args");
        TT_FATAL(
            tensor_args.gathered_k.has_value() && tensor_args.gathered_v.has_value(),
            "SolSDPA ring_size > 1 requires persistent_output_buffer_k and persistent_output_buffer_v");
        sol_sdpa_detail::validate_sol_all_gather_on_miss(
            *args.all_gather_operation_attributes, *args.all_gather_tensor_args);

        const auto strategy = args.all_gather_operation_attributes->core_allocation_strategy;
        if (strategy == ttnn::ccl::CoreAllocationStrategy::COL_MAJOR) {
            TT_FATAL(
                args.ccl_core_grid_offset.x >= args.program_config.compute_with_storage_grid_size.x,
                "SolSDPA core grid overlaps with AllGather core grid (column-major)");
        } else {
            TT_FATAL(
                args.ccl_core_grid_offset.y >= args.program_config.compute_with_storage_grid_size.y,
                "SolSDPA core grid overlaps with AllGather core grid (row-major)");
        }
    }

    const uint64_t global_padded_n = static_cast<uint64_t>(R) * args.ring_size;
    if (!tensor_args.logical_n_tensor.has_value()) {
        TT_FATAL(
            args.logical_n <= global_padded_n,
            "SolSDPA logical_n ({}) exceeds ring_size * R ({})",
            args.logical_n,
            global_padded_n);
    }

    if (tensor_args.exact_block_mask.has_value()) {
        const auto& em = *tensor_args.exact_block_mask;
        TT_FATAL(
            em.storage_type() == StorageType::DEVICE && em.buffer() != nullptr &&
                em.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "SolSDPA exact_block_mask must be allocated in DRAM");
        TT_FATAL(
            em.layout() == Layout::ROW_MAJOR && em.dtype() == DataType::UINT32,
            "SolSDPA exact_block_mask must be ROW_MAJOR UINT32, got {} {}",
            em.layout(),
            em.dtype());
        TT_FATAL(
            em.logical_volume() == total_pooled_rows && em.logical_shape()[-1] == total_pooled_rows,
            "SolSDPA exact_block_mask must have shape [1, 1, 1, {}], got {}",
            total_pooled_rows,
            em.logical_shape());
    }

    if (tensor_args.logical_n_tensor.has_value()) {
        const auto& ln = *tensor_args.logical_n_tensor;
        TT_FATAL(
            ln.storage_type() == StorageType::DEVICE && ln.buffer() != nullptr &&
                ln.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "SolSDPA logical_n_tensor must be allocated in DRAM");
        TT_FATAL(
            ln.dtype() == DataType::UINT32 || ln.dtype() == DataType::INT32,
            "SolSDPA logical_n_tensor must be UINT32 or INT32, got {}",
            ln.dtype());
        TT_FATAL(ln.logical_volume() == 1, "SolSDPA logical_n_tensor must have volume 1, got {}", ln.logical_volume());
    }

    if (tensor_args.density_stats.has_value()) {
        const auto& ds = *tensor_args.density_stats;
        const uint32_t num_cores =
            args.program_config.compute_with_storage_grid_size.x * args.program_config.compute_with_storage_grid_size.y;
        TT_FATAL(
            ds.storage_type() == StorageType::DEVICE && ds.buffer() != nullptr &&
                ds.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "SolSDPA density_stats must be allocated in DRAM");
        TT_FATAL(
            ds.layout() == Layout::ROW_MAJOR && ds.dtype() == DataType::UINT32,
            "SolSDPA density_stats must be ROW_MAJOR UINT32, got {} {}",
            ds.layout(),
            ds.dtype());
        const auto& ds_shape = ds.logical_shape();
        TT_FATAL(
            ds_shape.rank() == 4 && ds_shape[0] == 1 && ds_shape[1] == 1 && ds_shape[2] == num_cores && ds_shape[3] == 2,
            "SolSDPA density_stats must have shape [1, 1, num_cores={}, 2], got {}",
            num_cores,
            ds_shape);
    }
}

void SolSDPADeviceOperation::validate_on_program_cache_hit(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args) {
    const auto check_allocated = [](const Tensor& t, const char* name) {
        TT_FATAL(
            t.storage_type() == StorageType::DEVICE && t.is_allocated(),
            "SolSDPA: {} must be allocated on device",
            name);
    };
    check_allocated(tensor_args.input_q, "input_q");
    check_allocated(tensor_args.input_k, "input_k");
    check_allocated(tensor_args.input_v, "input_v");
    check_allocated(tensor_args.pooled_k, "pooled_k");
    if (tensor_args.pooled_v.has_value()) {
        check_allocated(*tensor_args.pooled_v, "pooled_v");
    }
    check_allocated(tensor_args.thresholds, "thresholds");
    for (const auto& [t, name] :
         {std::pair{&tensor_args.gathered_k, "gathered_k"},
          std::pair{&tensor_args.gathered_v, "gathered_v"},
          std::pair{&tensor_args.exact_block_mask, "exact_block_mask"},
          std::pair{&tensor_args.logical_n_tensor, "logical_n_tensor"},
          std::pair{&tensor_args.density_stats, "density_stats"}}) {
        if (t->has_value()) {
            check_allocated(**t, name);
        }
    }
    if (args.ring_size > 1) {
        TT_FATAL(
            args.all_gather_operation_attributes.has_value() && args.all_gather_tensor_args.has_value(),
            "SolSDPA ring mode cache hit missing all-gather attributes");
        const auto& ag_sems = args.all_gather_operation_attributes->semaphore;
        TT_FATAL(
            ag_sems.size() > std::max(
                                 sol_sdpa_detail::ag_dyn::kForwardSemaphoreIdx,
                                 sol_sdpa_detail::ag_dyn::kBackwardSemaphoreIdx),
            "SolSDPA ring mode cache hit missing all-gather semaphores");
    }
}

SolSDPAResultSpec SolSDPADeviceOperation::compute_output_specs(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args) {
    const auto& q = tensor_args.input_q;
    auto out_shape = q.logical_shape();
    out_shape[3] = tensor_args.input_v.logical_shape()[3];
    return {tt::tt_metal::TensorSpec(
        out_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_memory_config))};
}

SolSDPAResult SolSDPADeviceOperation::create_output_tensors(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args) {
    auto output_specs = compute_output_specs(args, tensor_args);
    return {create_device_tensor(output_specs[SOL_SDPA_OUTPUT_IDX], tensor_args.input_q.device())};
}

ttsl::hash::hash_t SolSDPADeviceOperation::compute_program_hash(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args) {
    std::vector<Tensor> input_tensors = {
        tensor_args.input_q,
        tensor_args.input_k,
        tensor_args.input_v,
        tensor_args.pooled_k,
        tensor_args.thresholds};
    if (tensor_args.pooled_v.has_value()) {
        input_tensors.push_back(*tensor_args.pooled_v);
    }
    if (tensor_args.gathered_k.has_value()) {
        input_tensors.push_back(*tensor_args.gathered_k);
    }
    if (tensor_args.gathered_v.has_value()) {
        input_tensors.push_back(*tensor_args.gathered_v);
    }
    if (tensor_args.exact_block_mask.has_value()) {
        input_tensors.push_back(*tensor_args.exact_block_mask);
    }
    if (tensor_args.logical_n_tensor.has_value()) {
        input_tensors.push_back(*tensor_args.logical_n_tensor);
    }
    if (tensor_args.density_stats.has_value()) {
        input_tensors.push_back(*tensor_args.density_stats);
    }
    const std::size_t keyed_logical_n = tensor_args.logical_n_tensor.has_value() ? 0 : args.logical_n;
    return tt::tt_metal::operation::hash_operation<SolSDPADeviceOperation>(
        input_tensors,
        args.scale,
        keyed_logical_n,
        args.ring_size,
        args.output_memory_config,
        args.program_config,
        args.compute_kernel_config,
        args.band,
        args.sink_ranges_flat,
        args.dense_prefix_queries,
        args.block_size,
        args.ccl_core_grid_offset,
        args.all_gather_operation_attributes,
        tensor_args.pooled_v.has_value(),
        tensor_args.gathered_k.has_value(),
        tensor_args.gathered_v.has_value(),
        tensor_args.exact_block_mask.has_value(),
        tensor_args.logical_n_tensor.has_value(),
        tensor_args.density_stats.has_value());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensors> SolSDPADeviceOperation::create_op_performance_model(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args, SolSDPAResult& output_tensors) {
    Tensors input_tensors = {
        tensor_args.input_q,
        tensor_args.input_k,
        tensor_args.input_v,
        tensor_args.pooled_k,
        tensor_args.thresholds};
    if (tensor_args.pooled_v.has_value()) {
        input_tensors.push_back(*tensor_args.pooled_v);
    }

    auto& output_tensor = output_tensors[SOL_SDPA_OUTPUT_IDX];
    auto arch = output_tensor.storage_type() == StorageType::DEVICE ? output_tensor.device()->arch()
                                                                    : ttnn::GetDefaultDevice()->arch();
    if (arch != tt::ARCH::WORMHOLE_B0 && arch != tt::ARCH::BLACKHOLE) {
        return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, 0);
    }

    const auto& q_shape = tensor_args.input_q.logical_shape();
    const uint32_t global_n = q_shape[2] * args.ring_size;
    const CoreCoord grid = args.program_config.compute_with_storage_grid_size;
    const tt::tt_metal::MathFidelity fidelity =
        args.program_config.matmul_math_fidelity.value_or(ttnn::get_math_fidelity(args.compute_kernel_config));

    int ideal_cycles = operations::transformer::sdpa::compute_sdpa_ideal_cycles(
        q_shape[0],
        q_shape[1],
        q_shape[2],
        global_n,
        q_shape[3],
        tensor_args.input_v.logical_shape()[3],
        /*is_causal=*/false,
        fidelity,
        grid.x * grid.y);

    return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, ideal_cycles);
}

SolSDPAResult sol_sdpa_prim(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& pooled_k,
    std::optional<ttnn::Tensor> pooled_v,
    const ttnn::Tensor& thresholds,
    std::optional<ttnn::Tensor> persistent_output_buffer_k,
    std::optional<ttnn::Tensor> persistent_output_buffer_v,
    std::size_t logical_n,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t band,
    const std::vector<std::pair<uint32_t, uint32_t>>& sink_ranges,
    bool dense_prefix_queries,
    uint32_t block_size,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    const std::optional<ttnn::Tensor>& density_stats,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    uint32_t ring_size,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    std::optional<uint32_t> cluster_axis,
    const MeshDevice* mesh_device,
    ttnn::ccl::Topology topology,
    CoreCoord ccl_core_grid_offset,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy) {
    using OperationType = ttnn::prim::SolSDPADeviceOperation;

    TT_FATAL(ring_size >= 1, "SolSDPA ring_size must be >= 1, got {}", ring_size);

    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor_q.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);

    // Filter out empty sink ranges ([start, stop) with start >= stop) and flatten for hashing/reflection.
    std::vector<uint32_t> normalized_sinks_flat;
    normalized_sinks_flat.reserve(sink_ranges.size() * 2);
    for (const auto& [start, stop] : sink_ranges) {
        if (start < stop) {
            normalized_sinks_flat.push_back(start);
            normalized_sinks_flat.push_back(stop);
        }
    }

    std::optional<experimental::prim::RingAttentionAllGatherAsyncParams> ag_attrs = std::nullopt;
    std::optional<experimental::prim::RingAttentionAllGatherAsyncInputs> ag_inputs = std::nullopt;
    std::optional<Tensor> gathered_k = std::nullopt;
    std::optional<Tensor> gathered_v = std::nullopt;

    if (ring_size > 1) {
        TT_FATAL(
            persistent_output_buffer_k.has_value() && persistent_output_buffer_v.has_value(),
            "SolSDPA with ring_size={} requires persistent_output_buffer_k and persistent_output_buffer_v",
            ring_size);
        TT_FATAL(cluster_axis.has_value(), "SolSDPA with ring_size={} requires cluster_axis", ring_size);

        const MeshDevice* mesh = mesh_device != nullptr ? mesh_device : input_tensor_q.device();
        TT_FATAL(mesh != nullptr, "SolSDPA ring mode requires a valid MeshDevice");
        const auto& mesh_view = mesh->get_view();
        TT_FATAL(mesh_view.is_mesh_2d(), "SolSDPA ring mode requires a 2D mesh");

        const int32_t rank = static_cast<int32_t>(input_tensor_k.logical_shape().rank());
        TT_FATAL(dim >= -rank && dim <= rank - 1, "SolSDPA dim {} out of range for rank {}", dim, rank);
        const int32_t gather_dim = (dim < 0) ? rank + dim : dim;
        TT_FATAL(gather_dim == 2, "SolSDPA gathers K/V along sequence dim 2 (or -2), got {}", dim);

        const auto& mesh_shape = mesh->shape();
        TT_FATAL(
            *cluster_axis < mesh_shape.dims(),
            "SolSDPA cluster_axis {} out of range for mesh {}",
            *cluster_axis,
            mesh_shape);
        const uint32_t num_devices =
            static_cast<uint32_t>(*cluster_axis == 0 ? mesh_view.num_rows() : mesh_view.num_cols());
        TT_FATAL(
            num_devices == ring_size,
            "SolSDPA ring_size ({}) does not match mesh dimension ({}) along cluster_axis {}",
            ring_size,
            num_devices,
            *cluster_axis);

        gathered_k = std::move(persistent_output_buffer_k);
        gathered_v = std::move(persistent_output_buffer_v);

        ag_attrs = experimental::prim::RingAttentionAllGatherAsyncParams(
            gather_dim,
            num_links,
            ring_size,
            gathered_k->memory_config(),
            topology,
            multi_device_global_semaphore,
            subdevice_id,
            *cluster_axis,
            core_allocation_strategy);
        std::vector<Tensor> all_gather_in = {input_tensor_k, input_tensor_v};
        std::vector<std::optional<Tensor>> all_gather_out = {gathered_k, gathered_v};
        ag_inputs = experimental::prim::RingAttentionAllGatherAsyncInputs{
            std::move(all_gather_in), std::move(all_gather_out)};
    }

    auto operation_attributes = OperationType::operation_attributes_t(
        scale,
        logical_n,
        ring_size,
        output_memory_config,
        std::move(program_config),
        kernel_config_val,
        band,
        std::move(normalized_sinks_flat),
        dense_prefix_queries,
        block_size,
        ccl_core_grid_offset,
        std::move(ag_attrs),
        std::move(ag_inputs));

    auto tensor_args = OperationType::tensor_args_t{
        .input_q = input_tensor_q,
        .input_k = input_tensor_k,
        .input_v = input_tensor_v,
        .pooled_k = pooled_k,
        .pooled_v = std::move(pooled_v),
        .thresholds = thresholds,
        .gathered_k = std::move(gathered_k),
        .gathered_v = std::move(gathered_v),
        .exact_block_mask = exact_block_mask,
        .logical_n_tensor = logical_n_tensor,
        .density_stats = density_stats};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
