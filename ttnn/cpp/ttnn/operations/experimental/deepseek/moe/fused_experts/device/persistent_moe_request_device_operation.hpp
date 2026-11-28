// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt_stl/reflection.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

// DEEPSEEK_V41_MOE_NATIVE_ONE_ROW (default 1): a persistent op built for several-row blocks runs a one-row request in
// one-row form (the plain row in the page, 1x32 tiles in every kernel: persistent.h kFeOneRowCbOffset); 0 keeps the
// padded form (the row in row 0 of a block). The op and its requests must agree, so both read it, once per process:
// it is not part of either program's hash -- set it before the first op of the process.
inline bool persistent_moe_native_one_row() {
    static const bool native = [] {
        const char* v = std::getenv("DEEPSEEK_V41_MOE_NATIVE_ONE_ROW");
        return v == nullptr || std::string(v) != "0";
    }();
    return native;
}

// One request to the persistent fused_experts op (see FusedPersistentParams), from every chip that
// holds a sender core of `request_socket`: the [64-byte header with `layer` in word 0 | input row]
// page, multicast to that chip's receivers, then -- unless `layer` is the stop id 0xFFFFFFFF -- the sum
// of the op's chips' partial rows, which they send into `partials` on every chip of this mesh: one L1
// shard per part of the row, each on its own sum core, num_chips slots of that part then a flag word per
// chip. The sum, in chip order, is the output.
//
// With `streams`, `post` and `comb` (PersistentMoeRequestInputs) the request also runs the hyper-connection
// post step on the sum x: the output is the new streams post[h] * x + sum_g comb[g, h] * streams[g], in the
// streams' spec. The partials shards then sit on the streams' cores, in shard order, each holding that core's
// columns, so every core mixes its own shard.
//
// The persistent op does not ack the request page; it takes a requester's next page only after this
// one's partials, so this op credits the request socket itself.
struct PersistentMoeRequestParams {
    uint32_t layer;
    tt::tt_metal::distributed::MeshSocket request_socket;
    Tensor partials;
    // With route_gate and route_bias: the experts the request routes its row to (route_decode's top_k).
    uint32_t route_top_k = 0;

    // Not an aggregate: reflection would try to default-construct the socket.
    PersistentMoeRequestParams(
        uint32_t layer,
        const tt::tt_metal::distributed::MeshSocket& request_socket,
        const Tensor& partials,
        uint32_t route_top_k = 0) :
        layer(layer), request_socket(request_socket), partials(partials), route_top_k(route_top_k) {}

    auto attributes() const {
        using ttsl::reflection::Attribute;
        std::vector<std::tuple<std::string, Attribute>> attrs;
        attrs.emplace_back("layer", layer);
        attrs.emplace_back("request_socket", request_socket);
        attrs.emplace_back("partials", partials);
        attrs.emplace_back("route_top_k", route_top_k);
        return attrs;
    }
};

struct PersistentMoeRequestInputs {
    Tensor input;                   // the [1, D] bf16 ROW_MAJOR row, interleaved
    std::optional<Tensor> streams;  // [1, 1, hc, D] bf16 ROW_MAJOR, L1 WIDTH_SHARDED over the partials' cores
    std::optional<Tensor> post;     // [1, 1, hc, 1] bf16 TILE
    std::optional<Tensor> comb;     // [1, 1, hc, hc] bf16 TILE
    // The request's routing, computed by its requester (persistent.h kFeHdrRouting): one interleaved ROW_MAJOR page
    // whose first 24 bytes are header words 10-15 -- the top-k expert ids as u16 (bit 15 set on each), then their bf16
    // scores. Without it the persistent op's own router routes the row.
    std::optional<Tensor> routing;
    // While the request waits, copy the next layer's router gate (`route_gate_next`, [D, E] TILE, DRAM) into the L1
    // gate cache route_decode multiplies in place (`route_gate_cache`, route_decode's L1 gate layout), on the cache's
    // cores. Both or neither.
    std::optional<Tensor> route_gate_next;
    std::optional<Tensor> route_gate_cache;
    // The router fused into the request: with `route_gate` (route_decode's L1 gate, the cache) and `route_bias` (the
    // ranking bias page), the sending chip routes the row itself -- route_decode's kernels on its spare cores, the
    // merge on the sender core, straight into the page header -- while it reads the row. Exclusive with `routing`.
    std::optional<Tensor> route_gate;
    std::optional<Tensor> route_bias;
};

struct PersistentMoeRequestDeviceOperation {
    using operation_attributes_t = PersistentMoeRequestParams;
    using tensor_args_t = PersistentMoeRequestInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        // Per chip: every chip sums the partials it receives; a chip with a sender core of the request socket
        // also sends the page, its receivers fixing the fabric routes. One chip may send for the whole mesh.
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

        // The layer and the input and output addresses change per request; the socket config and partials
        // addresses are compile-time args, in the program hash.
        static void override_runtime_arguments(
            tt::tt_metal::Program& program,
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };
    using program_factory_t = std::variant<MultiCore>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts

namespace ttnn::prim {

Tensor persistent_moe_request(
    const Tensor& input_tensor,
    uint32_t layer,
    const tt::tt_metal::distributed::MeshSocket& request_socket,
    const Tensor& partials,
    const std::optional<Tensor>& streams = std::nullopt,
    const std::optional<Tensor>& post = std::nullopt,
    const std::optional<Tensor>& comb = std::nullopt,
    const std::optional<Tensor>& routing = std::nullopt,
    const std::optional<Tensor>& route_gate_next = std::nullopt,
    const std::optional<Tensor>& route_gate_cache = std::nullopt,
    const std::optional<Tensor>& route_gate = std::nullopt,
    const std::optional<Tensor>& route_bias = std::nullopt,
    uint32_t route_top_k = 0);

}  // namespace ttnn::prim
