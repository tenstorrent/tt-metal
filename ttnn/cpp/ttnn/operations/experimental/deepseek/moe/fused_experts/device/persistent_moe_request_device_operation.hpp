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
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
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
    // Per prefetch pair: the source shard each destination core (in shard order) reads; empty: its own index.
    std::vector<std::vector<uint32_t>> prefetch_order;

    // Not an aggregate: reflection would try to default-construct the socket.
    PersistentMoeRequestParams(
        uint32_t layer,
        const tt::tt_metal::distributed::MeshSocket& request_socket,
        const Tensor& partials,
        std::vector<std::vector<uint32_t>> prefetch_order = {}) :
        layer(layer), request_socket(request_socket), partials(partials), prefetch_order(std::move(prefetch_order)) {}

    auto attributes() const {
        using ttsl::reflection::Attribute;
        std::vector<std::tuple<std::string, Attribute>> attrs;
        attrs.emplace_back("layer", layer);
        attrs.emplace_back("request_socket", request_socket);
        attrs.emplace_back("partials", partials);
        attrs.emplace_back("prefetch_order", prefetch_order);
        return attrs;
    }
};

struct PersistentMoeRequestInputs {
    // The bf16 row: [1, rows * D] ROW_MAJOR, interleaved (several rows: their (rows x 32) tiles' elements in order), or
    // [1, 1, rows, D] in (rows x 32) tiles, any memory. The output is in its spec.
    Tensor input;
    std::optional<Tensor> streams;  // [1, 1, hc, D] bf16 ROW_MAJOR, L1 WIDTH_SHARDED over the partials' cores
    std::optional<Tensor> post;     // [1, 1, hc, 1] bf16 TILE
    std::optional<Tensor> comb;     // [1, 1, hc, hc] bf16 TILE
    // The prefetch: while the MoE runs, this mesh's idle cores copy each prefetch_src (DRAM, ND-sharded) into the
    // paired prefetch_dst (L1, sharded, the same shard size), one source shard a destination core. A source may have
    // fewer shards than its destination has cores: the last cores' shards are left as they are. The op ends when both
    // the sum and the copies are done; the destinations are overwritten in place.
    std::vector<Tensor> prefetch_src;
    std::vector<Tensor> prefetch_dst;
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
    const std::vector<Tensor>& prefetch_src = {},
    const std::vector<Tensor>& prefetch_dst = {},
    const std::vector<std::vector<uint32_t>>& prefetch_order = {});

}  // namespace ttnn::prim
