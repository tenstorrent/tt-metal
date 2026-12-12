// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"
#include "tt-metalium/experimental/prefetcher_pipe.hpp"
#include "ttnn/prefetcher_pipe.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "tt-metalium/memory/cross_program/global_circular_buffer.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operation.hpp"  // for DEFAULT_OUTPUT_MEMORY_CONFIG
#include <tt-metalium/experimental/llk2_switch.hpp>

namespace ttnn::operations::matmul {
// Matmul writes DEST (float) via the packer; an integer output_dtype reinterprets the float bits as
// the integer value. Each matmul-style device op that accepts output_dtype must call this from its
// validate: MatmulDeviceOperation, MinimalMatmulDeviceOperation, SparseMatmulDeviceOperation,
// MatmulDecodeDeviceOperation, AttnMatmulDeviceOperation, GroupAttnMatmulDeviceOperation, and the
// Quasar matmul twins. Fused CCL ops delegate to one of these.
inline void validate_matmul_output_dtype(tt::tt_metal::DataType output_dtype) {
    TT_FATAL(
        tt::tt_metal::is_floating_point(output_dtype),
        "Matmul: integer output dtype {} would reinterpret float result bits; run matmul with a float dtype and "
        "cast with ttnn.typecast.",
        output_dtype);
}
}  // namespace ttnn::operations::matmul

namespace ttnn::prim {

struct MatmulParams {
    std::optional<operations::matmul::MatmulProgramConfig> program_config = std::nullopt;
    std::optional<bool> bcast_batch = std::nullopt;
    tt::tt_metal::MemoryConfig output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG;
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt;
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt;
    bool untilize_out = false;
    std::optional<tt::tt_metal::CoreCoord> user_core_coord = std::nullopt;
    std::optional<ttnn::operations::unary::UnaryWithParam> user_fused_activation = std::nullopt;
    bool user_run_batched = false;
    bool transpose_a = false;
    bool transpose_b = false;
    std::optional<tt::tt_metal::Tile> output_tile = std::nullopt;
    std::optional<tt::tt_metal::experimental::GlobalCircularBuffer> global_cb = std::nullopt;
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt;
    // Alternative in1 transport to `global_cb`: PrefetcherPipes whose receivers are this matmul's workers
    // and that deliver receiver i the in1 K-blocks of output column block i, in K order. Either every
    // pipe of one create_prefetcher_pipes_for_tensor_prefetcher call (DRAM senders), or worker-sender
    // pipes fed by the caller's own producer. Empty means none; at most one of the two transports may
    // be set. The Program binds each pipe and lays cb_in1 over its ring; pipes re-carved in place of these,
    // at the same addresses with the same geometry, reuse it, and the cache hit rebinds it to them.
    ttnn::PrefetcherPipeList prefetcher_pipes;
    // Read A's K columns from this tile-aligned column of a wider interleaved A, instead of all of A's columns.
    // Set through ttnn::linear; only the 2D multicast program config (its Metal 2.0 spec factory) supports it.
    std::optional<uint32_t> in0_column_offset = std::nullopt;
    // Set by ttnn::prim::matmul for a gather_in0 matmul over prefetcher_pipes: the device's active
    // sub-device manager. The ring's kernels run on boxes around it within its sub-device's cores, so the
    // manager that lays those out is part of the program-cache key, and a program built under one manager
    // is not reused under another that may split its boxes. Manager ids are never reused.
    std::optional<tt::tt_metal::SubDeviceManagerId> gather_in0_sub_device_manager_id = std::nullopt;
    // LLK 2.0 switch, read at launch (Switch::at_launch in ttnn::prim::matmul), so it is in the program-cache key
    // (the default hash covers every attribute). With it on, the factories select the 2.0 compute kernels for the
    // traced variants they support.
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct MatmulInputs {
    std::vector<Tensor> input_tensors;                                // a,b, weights
    std::vector<std::optional<const Tensor>> optional_input_tensors;  // bias
    std::vector<std::optional<Tensor>> optional_output_tensors;       // output
};

}  // namespace ttnn::prim
