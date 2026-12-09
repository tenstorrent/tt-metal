// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_hf.hpp"

#include "device/rotary_embedding_hf_device_operation.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"

namespace ttnn::prim {

ttnn::Tensor rotary_embedding_hf(
    const ttnn::Tensor& input,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    bool is_decode_mode,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    ttnn::DeviceComputeKernelConfig compute_kernel_config);

}  // namespace ttnn::prim

namespace ttnn::experimental {

Tensor rotary_embedding_hf(
    const Tensor& input_tensor,
    const Tensor& cos_cache,
    const Tensor& sin_cache,
    const bool is_decode_mode,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config) {
    // Device-only op: kernel config needs arch() and the primitive enqueues on device.
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "rotary_embedding_hf requires input_tensor on device; host tensors are not supported.");
    TT_FATAL(
        cos_cache.storage_type() == StorageType::DEVICE,
        "rotary_embedding_hf requires cos_cache on device; host tensors are not supported.");
    TT_FATAL(
        sin_cache.storage_type() == StorageType::DEVICE,
        "rotary_embedding_hf requires sin_cache on device; host tensors are not supported.");

    // MX (Quasar) tiles are not run through the rotary kernels: their hand-rolled unpacker / packer reconfiguration
    // assumes the intermediates share the input's format (which would repack every stage to MX), and the single-tile
    // path fuses a matmul with eltwise ops, which is not MXFP4-safe. An MX operand is rotated in bfloat16 instead and
    // the result is packed back to the input's MX dtype. The detour is interleaved, so a sharded MX operand or a
    // sharded output would silently change placement: reject it.
    if (tt::tt_metal::is_mx(input_tensor.dtype()) || tt::tt_metal::is_mx(cos_cache.dtype()) ||
        tt::tt_metal::is_mx(sin_cache.dtype())) {
        TT_FATAL(
            !input_tensor.is_sharded() && !cos_cache.is_sharded() && !sin_cache.is_sharded() &&
                !(memory_config.has_value() && memory_config->is_sharded()),
            "rotary_embedding_hf with an MX operand (input {}, cos {}, sin {}) supports interleaved inputs and "
            "output only; convert with ttnn.to_memory_config first.",
            input_tensor.dtype(),
            cos_cache.dtype(),
            sin_cache.dtype());
        const auto as_bf16 = [](const Tensor& tensor) {
            return tt::tt_metal::is_mx(tensor.dtype()) ? ttnn::typecast(tensor, DataType::BFLOAT16) : tensor;
        };
        Tensor rotated = rotary_embedding_hf(
            as_bf16(input_tensor),
            as_bf16(cos_cache),
            as_bf16(sin_cache),
            is_decode_mode,
            memory_config,
            compute_kernel_config);
        return tt::tt_metal::is_mx(input_tensor.dtype()) ? ttnn::typecast(rotated, input_tensor.dtype()) : rotated;
    }

    auto output_mem_config = memory_config.value_or(input_tensor.memory_config());

    auto* mesh_device = input_tensor.device();
    TT_FATAL(mesh_device != nullptr, "rotary_embedding_hf requires a non-null device on input_tensor.");
    auto arch = mesh_device->arch();
    auto kernel_config = init_device_compute_kernel_config(
        arch, compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4, true, false, false);

    return ttnn::prim::rotary_embedding_hf(
        input_tensor, cos_cache, sin_cache, is_decode_mode, output_mem_config, kernel_config);
}

}  // namespace ttnn::experimental
