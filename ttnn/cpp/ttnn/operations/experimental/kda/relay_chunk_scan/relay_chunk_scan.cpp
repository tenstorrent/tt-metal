// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "relay_chunk_scan.hpp"

#include <algorithm>

#include "device/relay_chunk_scan_device_operation.hpp"

namespace ttnn::experimental::kda {

namespace {

std::tuple<Tensor, Tensor> launch(
    const prim::RelayChunkScanInputs& inputs,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores,
    uint32_t local_rows,
    uint32_t num_links,
    const std::vector<tt::tt_metal::CoreCoord>& cores,
    uint32_t sequence_parallel_axis,
    uint32_t slab_index_scale,
    uint32_t slab_index_offset,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    prim::RelayOutput output,
    tt::tt_metal::DataType output_dtype) {
    const auto& packed = inputs.packed;
    TT_FATAL(
        packed.storage_type() == StorageType::DEVICE && packed.is_allocated(),
        "relay_chunk_scan: packed must be an allocated device tensor");
    TT_FATAL(
        semaphores.size() == prim::relay_semaphores,
        "relay_chunk_scan: needs {} global semaphores, got {}",
        prim::relay_semaphores,
        semaphores.size());
    std::array<uint32_t, prim::relay_semaphores> semaphore_addresses{};
    for (uint32_t i = 0; i < prim::relay_semaphores; ++i) {
        // The kernels count into each on every core the op runs on.
        const auto [semaphore_cores, buffer_type] = semaphores[i].attribute_values();
        TT_FATAL(
            semaphores[i].device() == packed.device() &&
                (buffer_type == tt::tt_metal::BufferType::L1 || buffer_type == tt::tt_metal::BufferType::L1_SMALL) &&
                std::ranges::all_of(cores, [&](const auto& core) { return semaphore_cores.contains(core); }),
            "relay_chunk_scan: semaphore {} must be in L1 on packed's device, on every core in cores",
            i);
        semaphore_addresses[i] = static_cast<uint32_t>(semaphores[i].address());
    }
    // The hop's, the correction's and the norm's products accumulate in an FP32 DST.
    const auto kernel_config = ttnn::init_device_compute_kernel_config(
        packed.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi3,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);
    return prim::relay_chunk_scan(
        {.sequence_parallel_axis = sequence_parallel_axis,
         .local_rows = local_rows,
         .num_links = num_links,
         .cores = cores,
         .output = output,
         .output_dtype = output_dtype,
         .output_mem_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG),
         .compute_kernel_config = kernel_config,
         .semaphore_addresses = semaphore_addresses,
         .slab_index_scale = slab_index_scale,
         .slab_index_offset = slab_index_offset},
        inputs);
}

}  // namespace

std::tuple<ttnn::Tensor, ttnn::Tensor> relay_chunk_scan(
    const ttnn::Tensor& packed,
    const ttnn::Tensor& terms,
    const ttnn::Tensor& initial_state,
    const ttnn::Tensor& final_e,
    const ttnn::Tensor& final_b,
    const ttnn::Tensor& gate_input,
    const ttnn::Tensor& gate_weight,
    const ttnn::Tensor& norm_weight,
    const ttnn::Tensor& actual_start,
    const ttnn::Tensor& landing,
    const ttnn::Tensor& gate_workspace,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores,
    uint32_t local_rows,
    uint32_t num_links,
    const std::vector<tt::tt_metal::CoreCoord>& cores,
    uint32_t num_heads,
    const std::optional<ttnn::Tensor>& actual_end,
    uint32_t sequence_parallel_axis,
    const std::optional<ttnn::Tensor>& gate_local,
    tt::tt_metal::MathFidelity gate_math_fidelity,
    float norm_epsilon,
    tt::tt_metal::DataType output_dtype,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& slab_index,
    uint32_t slab_index_scale,
    uint32_t slab_index_offset) {
    return launch(
        {.packed = packed,
         .terms = terms,
         .initial_state = initial_state,
         .actual_start = actual_start,
         .landing = landing,
         .gate_workspace = gate_workspace,
         .final_e = final_e,
         .final_b = final_b,
         .actual_end = actual_end,
         .gate_input = gate_input,
         .gate_local = gate_local,
         .gate_weight = gate_weight,
         .norm_weight = norm_weight,
         .slab_index = slab_index},
        semaphores,
        local_rows,
        num_links,
        cores,
        sequence_parallel_axis,
        slab_index_scale,
        slab_index_offset,
        memory_config,
        compute_kernel_config,
        prim::RelayGate{num_heads, gate_math_fidelity, norm_epsilon},
        output_dtype);
}

std::tuple<ttnn::Tensor, ttnn::Tensor> relay_chunk_scan_raw(
    const ttnn::Tensor& packed,
    const ttnn::Tensor& terms,
    const ttnn::Tensor& initial_state,
    const ttnn::Tensor& final_e,
    const ttnn::Tensor& final_b,
    const ttnn::Tensor& actual_start,
    const ttnn::Tensor& landing,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores,
    uint32_t local_rows,
    uint32_t num_links,
    const std::vector<tt::tt_metal::CoreCoord>& cores,
    uint32_t value_dim,
    uint32_t updates_per_token,
    const std::optional<ttnn::Tensor>& actual_end,
    uint32_t sequence_parallel_axis,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& slab_index,
    uint32_t slab_index_scale,
    uint32_t slab_index_offset) {
    return launch(
        {.packed = packed,
         .terms = terms,
         .initial_state = initial_state,
         .actual_start = actual_start,
         .landing = landing,
         .final_e = final_e,
         .final_b = final_b,
         .actual_end = actual_end,
         .slab_index = slab_index},
        semaphores,
        local_rows,
        num_links,
        cores,
        sequence_parallel_axis,
        slab_index_scale,
        slab_index_offset,
        memory_config,
        compute_kernel_config,
        prim::RelayRawOutput{value_dim, updates_per_token},
        tt::tt_metal::DataType::FLOAT32);
}

}  // namespace ttnn::experimental::kda
