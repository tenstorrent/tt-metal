// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_matmul_device_operation.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "converse_planner.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kForwardRingSize = 4;

void refuse_unless(bool supported, std::string_view axis, const auto& value, std::string_view allowed) {
    if (!supported) {
        throw UnsupportedConfiguration(
            fmt::format("all_to_all_matmul: {}={} not supported; supported: [{}]", axis, value, allowed));
    }
}

// A scratch tensor sharing memory with another tensor of the call: same buffer type, overlapping per-bank ranges.
bool shares_memory(const Tensor& scratch, const Tensor& other) {
    const Buffer* a = scratch.buffer();
    const Buffer* b = other.buffer();
    if (a->buffer_type() != b->buffer_type()) {
        return false;
    }
    const uint64_t a0 = a->address();  // smuggled-rta-ok: aliasing check, not a runtime arg
    const uint64_t b0 = b->address();  // smuggled-rta-ok: aliasing check, not a runtime arg
    return a0 < b0 + b->aligned_size_per_bank() && b0 < a0 + a->aligned_size_per_bank();
}

// The planners and kernels count 32 x 32 tiles of four 16 x 16 faces in the default order.
void refuse_unless_default_tile(const Tensor& t, std::string_view what) {
    const Tile& tile = t.tensor_spec().tile();
    if (tile != Tile() || tile.get_transpose_within_face() || tile.get_transpose_of_faces()) {
        throw UnsupportedConfiguration(fmt::format(
            "all_to_all_matmul: {} tile={} not supported; supported: [default 32x32, no transpose]", what, tile));
    }
}

// On the input's mesh and stored on every device of it: the programs launch on the coordinates the tensors occupy,
// and every ring group waits on all of its peers. Placement is not in the program key, so every call checks it.
void check_on_full_mesh(const Tensor& t, const distributed::MeshDevice* mesh, std::string_view what) {
    TT_FATAL(t.device() == mesh, "all_to_all_matmul: {} must be on the input_tensor's mesh", what);
    TT_FATAL(
        t.device_storage().get_coords().size() == mesh->num_devices(),
        "all_to_all_matmul: {} must be stored on every device of the mesh ({} of {})",
        what,
        t.device_storage().get_coords().size(),
        mesh->num_devices());
}

void validate_placement(const AllToAllMatmulInputs& t) {
    const auto* mesh = t.input.device();
    check_on_full_mesh(t.input, mesh, "input_tensor");
    check_on_full_mesh(t.weight, mesh, "weight");
    if (t.scratch.has_value()) {
        check_on_full_mesh(*t.scratch, mesh, "the resources' scratch");
    }
}

void validate_scratch_placement(const AllToAllMatmulInputs& t) {
    TT_FATAL(
        t.scratch.has_value(),
        "all_to_all_matmul: the landing scratch is required (resources from all_to_all_matmul_resources)");
    const Tensor& scratch = *t.scratch;
    TT_FATAL(
        scratch.device() == t.input.device(),
        "all_to_all_matmul: the resources' scratch must be on the input's mesh device");
    TT_FATAL(
        !shares_memory(scratch, t.input) && !shares_memory(scratch, t.weight),
        "all_to_all_matmul: the resources' scratch shares memory with an input");
}

// Interleaved in DRAM or L1: the reader fetches the attn rows through a TensorAccessor, which addresses either.
bool is_interleaved_dram_or_l1(const Tensor& t) {
    const MemoryConfig& mc = t.memory_config();
    return (mc.buffer_type() == BufferType::DRAM || mc.buffer_type() == BufferType::L1) &&
           mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

void check_converse_shape_contract(const Tensor& input, const Tensor& weight, int64_t cluster_axis) {
    const auto& attn_shape = input.logical_shape();
    const auto& w_shape = weight.logical_shape();
    // Generic contract: what the planner and kernels need, not one model's shape. Per chip: attn [1, H, T, L] (all
    // heads, this chip's tokens), W [1, H, L, V] (all heads). T, L, V tile-aligned; V fits DEST as one output subblock.
    if (attn_shape.rank() != 4 || attn_shape[0] != 1) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): input (attn) must be [1, H, T, L] per chip, got {}", attn_shape));
    }
    if (w_shape.rank() != 4 || w_shape[0] != 1) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): weight (W) must be [1, H, L, V] per chip (all heads), got {}",
            w_shape));
    }
    if (attn_shape[3] % tt::constants::TILE_WIDTH != 0) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): input (attn) latent width L={} must be a multiple of {}",
            attn_shape[3],
            tt::constants::TILE_WIDTH));
    }
    if (w_shape[3] % tt::constants::TILE_WIDTH != 0 ||
        w_shape[3] / tt::constants::TILE_WIDTH > converse::kDestTilesHalfSync16b) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): weight (W) output width V={} must be a multiple of {} and at "
            "most {}",
            w_shape[3],
            tt::constants::TILE_WIDTH,
            converse::kDestTilesHalfSync16b * tt::constants::TILE_WIDTH));
    }
    const uint32_t H = attn_shape[1];
    const uint32_t T = attn_shape[2];
    if (w_shape[1] != H || w_shape[2] != attn_shape[3]) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): weight (W) {} does not match input (attn) {}",
            w_shape,
            attn_shape));
    }
    if (T % tt::constants::TILE_HEIGHT != 0) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): tokens per chip ({}) must be a multiple of {}",
            T,
            tt::constants::TILE_HEIGHT));
    }
    const auto& mesh_shape = input.device()->shape();
    if (cluster_axis < 0 || static_cast<size_t>(cluster_axis) >= mesh_shape.dims()) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): cluster_axis={} out of range for mesh {}",
            cluster_axis,
            mesh_shape));
    }
    const uint32_t n = mesh_shape[static_cast<int32_t>(cluster_axis)];
    if (n != converse::kRingSize) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): mesh axis {} must be {} chips long (ring), got {}",
            cluster_axis,
            converse::kRingSize,
            n));
    }
    if (H % n != 0) {
        throw std::invalid_argument(
            fmt::format("all_to_all_matmul (in_dim=2, out_dim=1): heads ({}) must divide by the ring size ({})", H, n));
    }
    if (!is_interleaved_dram_or_l1(input)) {
        throw std::invalid_argument(
            "all_to_all_matmul (in_dim=2, out_dim=1): input (attn) must be DRAM or L1 interleaved");
    }
    if (!is_dram_interleaved(weight)) {
        throw std::invalid_argument("all_to_all_matmul (in_dim=2, out_dim=1): weight (W) must be DRAM interleaved");
    }
    if (weight.layout() != Layout::TILE) {
        throw std::invalid_argument("all_to_all_matmul (in_dim=2, out_dim=1): weight (W) must be TILE_LAYOUT");
    }
}

}  // namespace

std::string_view topology_name(tt::tt_fabric::Topology topology) {
    switch (topology) {
        case tt::tt_fabric::Topology::NeighborExchange: return "NeighborExchange";
        case tt::tt_fabric::Topology::Linear: return "Linear";
        case tt::tt_fabric::Topology::Ring: return "Ring";
        case tt::tt_fabric::Topology::Mesh: return "Mesh";
        case tt::tt_fabric::Topology::Torus: return "Torus";
    }
    return "Unknown";
}

void check_converse_support(
    const Tensor& input, const Tensor& weight, int64_t cluster_axis, int64_t num_links, bool fp32_dest_acc_en) {
    refuse_unless(input.dtype() == DataType::BFLOAT16, "dtype", input.dtype(), "BFLOAT16 (in_dim=2, out_dim=1)");
    refuse_unless(input.layout() == Layout::ROW_MAJOR, "layout", input.layout(), "ROW_MAJOR (in_dim=2, out_dim=1)");
    refuse_unless(
        weight.dtype() == DataType::BFLOAT8_B, "weight_dtype", weight.dtype(), "BFLOAT8_B (in_dim=2, out_dim=1)");
    refuse_unless(
        !fp32_dest_acc_en, "fp32_dest_acc_en", fp32_dest_acc_en ? "True" : "False", "False (in_dim=2, out_dim=1)");

    check_converse_shape_contract(input, weight, cluster_axis);
    refuse_unless_default_tile(weight, "weight (in_dim=2, out_dim=1)");

    const uint32_t n = input.device()->shape()[static_cast<int32_t>(cluster_axis)];
    // Streams per direction = distinct hop counts in one direction (the antipode split adds one per side).
    const int64_t streams_per_direction = ((n - 1) / 2) + (n % 2 == 0 ? 1 : 0);
    if (num_links != streams_per_direction) {
        throw UnsupportedConfiguration(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): num_links={} unsupported; a {}-chip ring needs num_links == {}",
            num_links,
            n,
            streams_per_direction));
    }
}

void check_support(const AllToAllMatmulParams& attrs, const Tensor& input, const Tensor& weight) {
    refuse_unless(input.dtype() == DataType::BFLOAT16, "dtype", input.dtype(), "BFLOAT16");
    refuse_unless(
        weight.dtype() == DataType::BFLOAT16 || weight.dtype() == DataType::BFLOAT8_B,
        "weight_dtype",
        weight.dtype(),
        "BFLOAT16, BFLOAT8_B");
    refuse_unless(input.layout() == Layout::TILE, "layout", input.layout(), "TILE");
    refuse_unless_default_tile(input, "input_tensor");
    refuse_unless_default_tile(weight, "weight");
    // fp32_dest_acc_en: both values supported; alignment: both tags supported.
    const BufferType out_buffer = attrs.output_memory_config.buffer_type();
    refuse_unless(
        out_buffer == BufferType::DRAM || out_buffer == BufferType::L1, "output_buffer", out_buffer, "DRAM, L1");
    refuse_unless(
        input.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "memory_layout",
        input.memory_config().memory_layout(),
        "INTERLEAVED");
    refuse_unless(attrs.cluster_axis <= 1, "cluster_axis", attrs.cluster_axis, "0, 1");
    // The planner and kernels are built for 4 chips along cluster_axis: a ring (one 1-hop neighbour each way, one
    // 2-hop antipode) or a line (routes of 1 to 3 hops through position neighbours).
    const uint32_t ring_size = input.device()->shape()[attrs.cluster_axis];
    refuse_unless(ring_size == kForwardRingSize, "ring size along cluster_axis", ring_size, "4");
    refuse_unless(
        attrs.topology == tt::tt_fabric::Topology::Ring || attrs.topology == tt::tt_fabric::Topology::Linear,
        "topology",
        topology_name(attrs.topology),
        "Ring, Linear");
    refuse_unless(attrs.num_links == 2, "num_links", attrs.num_links, "2");
    if (attrs.qk_rope_head_dim > 0) {
        refuse_unless(
            attrs.rope_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "rope_memory_layout",
            attrs.rope_memory_config.memory_layout(),
            "INTERLEAVED");
    }
}

PlanInputs plan_inputs_of(
    const AllToAllMatmulParams& attrs, const MeshTopology& topology, const Tensor& input, const Tensor& weight) {
    const auto& x = input.logical_shape();
    const auto& w = weight.logical_shape();
    // q-stem mode: the input is (1, 1, S, Hl * (K + R)); its nope part is the (1, Hl, S, K) the matmul sees.
    const bool qstem = attrs.qk_rope_head_dim > 0;
    return PlanInputs{
        .B = x[0],
        .Hl = qstem ? w[1] / topology.G : x[1],
        .S = x[2],
        .K = qstem ? w[2] : x[3],
        .H = w[1],
        .N = w[3],
        .in_tile_bytes = static_cast<uint32_t>(input.buffer()->page_size()),
        .w_tile_bytes = static_cast<uint32_t>(weight.buffer()->page_size()),
        .payload_bytes = topology.payload_bytes,
        .output_in_l1 = attrs.output_memory_config.buffer_type() == BufferType::L1,
        .fp32_dest_acc_en = attrs.fp32_dest_acc_en,
        .Rt = attrs.qk_rope_head_dim / tt::constants::TILE_WIDTH,
        .row_blocks = attrs.row_blocks,
    };
}

AllToAllMatmulDeviceOperation::program_factory_t AllToAllMatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t& /*tensor_args*/) {
    if (attrs.is_converse()) {
        return AllToAllMatmulConverseProgramFactory{};
    }
    return AllToAllMatmulProgramFactory{};
}

void AllToAllMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_placement(t);
    if (attrs.is_converse()) {
        TT_FATAL(!t.scratch.has_value(), "all_to_all_matmul (in_dim=2, out_dim=1): takes no scratch");
        check_converse_support(t.input, t.weight, attrs.cluster_axis, attrs.num_links, attrs.fp32_dest_acc_en);
        return;
    }
    TT_FATAL(
        attrs.in_dim == 1 && attrs.out_dim == 2,
        "all_to_all_matmul: (in_dim, out_dim) = ({}, {}) is neither (1, 2) nor (2, 1)",
        attrs.in_dim,
        attrs.out_dim);
    // The public entry checked the caller errors and the contract before launching; a direct prim caller has not.
    check_support(attrs, t.input, t.weight);
    validate_scratch_placement(t);
    auto* mesh_device = t.input.device();
    const MeshTopology& topology = mesh_topology(
        mesh_device, attrs.cluster_axis, attrs.num_links, attrs.topology == tt::tt_fabric::Topology::Ring);
    const Plan& plan = solve_plan(topology, plan_inputs_of(attrs, topology, t.input, t.weight));
    // The scratch of resources made for this call or a larger one: the same layout as the plan's (L1 height-sharded
    // over the compute cores, the input's dtype, tiles one wide) with at least the plan's cap_tiles per core. The
    // ports write slot s at base + s * slot_bytes, so a larger shard only leaves its tail unused.
    const TensorSpec expected = scratch_spec(topology, plan, t.input.dtype());
    const TensorSpec& have = t.scratch->tensor_spec();
    const auto& have_shard = have.memory_config().shard_spec();
    const auto& want_shard = expected.memory_config().shard_spec();
    const bool fits = have.data_type() == expected.data_type() && have.layout() == expected.layout() &&
                      have.memory_config().buffer_type() == expected.memory_config().buffer_type() &&
                      have.memory_config().memory_layout() == expected.memory_config().memory_layout() &&
                      have_shard.has_value() && want_shard.has_value() && have_shard->grid == want_shard->grid &&
                      have_shard->orientation == want_shard->orientation &&
                      have_shard->shape[1] == want_shard->shape[1] && have_shard->shape[0] >= want_shard->shape[0];
    TT_FATAL(
        fits,
        "all_to_all_matmul: the resources' scratch spec {} does not hold the plan's {}; make the resources with this "
        "call's arguments (or a larger call's)",
        have,
        expected);
}

void AllToAllMatmulDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_placement(t);  // not in the key
    if (attrs.is_converse()) {
        return;  // an equal key already passed the miss check: every spec and attribute is in it
    }
    validate_scratch_placement(t);
}

AllToAllMatmulDeviceOperation::spec_return_value_t AllToAllMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& x = t.input.logical_shape();
    const auto& w = t.weight.logical_shape();
    const uint32_t G = t.input.device()->shape()[attrs.cluster_axis];
    if (attrs.is_converse()) {
        // (1, H, T, L) of every chip of the ring -> (1, H/G, T*G, V) on each: this chip's heads, all tokens
        return {TensorSpec(
            ttnn::Shape({1, x[1] / G, x[2] * G, w[3]}),
            TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), attrs.output_memory_config))};
    }
    std::vector<TensorSpec> specs{TensorSpec(
        ttnn::Shape({x[0], w[1], x[2] / G, w[3]}),
        TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config))};
    if (attrs.qk_rope_head_dim > 0) {
        specs.emplace_back(
            ttnn::Shape({x[0], w[1], x[2] / G, attrs.qk_rope_head_dim}),
            TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.rope_memory_config));
    }
    return specs;
}

std::vector<tt::tt_metal::TensorTopology> AllToAllMatmulDeviceOperation::compute_output_topologies(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The exchange along cluster_axis moves the input's in_dim sharding to out_dim, as all_to_all_async_generic does
    // (forward: heads -> sequence; converse: sequence -> heads), so the label is composed the same way: the all_gather
    // label for in_dim, then Shard{out_dim} on the cluster axis. q-stem's rope_seq is moved by the same exchange. With
    // no honest label (nullopt, already reported) the outputs keep the input's label.
    namespace ccl_common = ttnn::operations::ccl::common;
    const auto& input_topology = t.input.tensor_topology();
    const size_t num_outputs = attrs.qk_rope_head_dim > 0 ? 2 : 1;
    const auto gathered =
        ccl_common::all_gather_output_topology(t.input, attrs.cluster_axis, static_cast<int32_t>(attrs.in_dim));
    if (!gathered.has_value()) {
        return std::vector<tt::tt_metal::TensorTopology>(num_outputs, input_topology);
    }
    const auto exchanged = ccl_common::over_storage_ring_order(
        ccl_common::all_to_all_output_topology(
            *gathered,
            attrs.cluster_axis,
            t.input.device()->shape(),
            static_cast<uint32_t>(t.input.logical_shape().rank()),
            static_cast<int32_t>(attrs.out_dim)),
        t.input,
        attrs.cluster_axis,
        "all_to_all_matmul");
    return std::vector<tt::tt_metal::TensorTopology>(num_outputs, exchanged.value_or(input_topology));
}

AllToAllMatmulDeviceOperation::tensor_return_value_t AllToAllMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    std::vector<Tensor> outputs;
    for (const TensorSpec& spec : compute_output_specs(attrs, t)) {
        outputs.push_back(create_device_tensor(spec, t.input.device()));
    }
    return outputs;
}

}  // namespace ttnn::operations::experimental::all_to_all_matmul

namespace ttnn::prim {

std::vector<Tensor> all_to_all_matmul(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& scratch,
    const ttnn::operations::experimental::all_to_all_matmul::AllToAllMatmulParams& params) {
    using OperationType = ttnn::operations::experimental::all_to_all_matmul::AllToAllMatmulDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = input, .weight = weight, .scratch = scratch});
}

}  // namespace ttnn::prim
