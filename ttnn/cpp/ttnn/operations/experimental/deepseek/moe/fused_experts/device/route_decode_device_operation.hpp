// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

// The persistent MoE's router for one decode row, run on the requester (route_decode.hpp): its routing, as
// persistent_moe_request carries it.
struct RouteDecodeParams {
    uint32_t top_k;
};

struct RouteDecodeInputs {
    Tensor input;                  // the [1, 1, 1, D] bf16 ROW_MAJOR row, one interleaved page
    Tensor gate;                   // [D, E] TILE (any memory layout; read by tile)
    Tensor bias;                   // [1, 1, 1, E] bf16 ROW_MAJOR, one interleaved page: the ranking bias
    std::optional<Tensor> output;  // [1, 1, 1, 16] uint16 ROW_MAJOR, one interleaved page
};

// The cores holding an L1 gate's shards (and running the K-parts): [D / 8, 32] ND shards, ROW_MAJOR, column c's
// K-part p on the shard grid's (c, p).
tt::tt_metal::CoreRangeSet route_decode_gate_cores(uint32_t num_cols);

struct RouteDecodeDeviceOperation {
    using operation_attributes_t = RouteDecodeParams;
    using tensor_args_t = RouteDecodeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };
    using program_factory_t = std::variant<MultiCore>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts

namespace ttnn::prim {

Tensor route_decode(
    const Tensor& input,
    const Tensor& gate,
    const Tensor& bias,
    uint32_t top_k,
    const std::optional<Tensor>& output = std::nullopt);

}  // namespace ttnn::prim
