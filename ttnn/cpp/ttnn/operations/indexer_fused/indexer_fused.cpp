// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused.hpp"

#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/indestructible.hpp>

#include "device/indexer_fused_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn {

namespace {

using namespace operations::indexer_fused;
using tt::tt_fabric::Topology;
using tt::tt_metal::BufferType;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::TensorMemoryLayout;

constexpr const char* kRopeKeys[] = {"cos_matrix", "sin_matrix", "trans_matrix"};

struct Resolved {
    IndexerFusedParams params;
    const planner::Plan* plan = nullptr;
    tt::tt_metal::distributed::MeshDevice* mesh = nullptr;
    std::optional<Tensor> cos, sin, trans;
};

[[noreturn]] void value_error(const std::string& message) { throw std::invalid_argument(message); }

void refuse_unless(bool supported, std::string_view axis, const std::string& value, std::string_view allowed) {
    if (!supported) {
        throw UnsupportedAxisValue(fmt::format("indexer_fused: {}={} not in SUPPORTED {}", axis, value, allowed));
    }
}

// list(t.shape)[-len(expected):] == expected
bool tail_equals(const ttnn::Shape& shape, const std::vector<uint32_t>& expected) {
    if (shape.rank() < expected.size()) {
        return false;
    }
    const size_t off = shape.rank() - expected.size();
    for (size_t i = 0; i < expected.size(); ++i) {
        if (shape[off + i] != expected[i]) {
            return false;
        }
    }
    return true;
}

// A shape as the Python's list(t.shape): "[1, 2, 128, 1792]".
std::string shape_list(const ttnn::Shape& shape) {
    return fmt::format("[{}]", fmt::join(shape.cbegin(), shape.cend(), ", "));
}

bool dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// Blocking solved against free L1 once per (mesh, call shape), as the Python _PLAN_CACHE does: the key holds the
// solved plan, never the device state.
planner::Blocking blocking_for(
    tt::tt_metal::distributed::MeshDevice& mesh, const planner::PlanInputs& in, uint32_t mesh_id) {
    static ttsl::Indestructible<std::map<std::vector<uint32_t>, planner::Blocking>> cache;
    static std::mutex lock;
    const std::vector<uint32_t> key{
        mesh_id,
        in.mesh_rows,
        in.mesh_cols,
        in.S,
        in.Hs,
        in.Q,
        in.H,
        in.sp_axis,
        static_cast<uint32_t>(in.ring),
        in.num_links,
        static_cast<uint32_t>(in.dtypes.act),
        static_cast<uint32_t>(in.dtypes.qr),
        static_cast<uint32_t>(in.dtypes.weight),
        static_cast<uint32_t>(in.dtypes.wp),
        static_cast<uint32_t>(in.dtypes.affine),
        static_cast<uint32_t>(in.rope)};
    const std::lock_guard guard(lock);
    auto& map = cache.get();
    if (const auto it = map.find(key); it != map.end()) {
        return it->second;
    }
    const uint64_t free_l1 = mesh.allocator()->get_statistics(BufferType::L1).largest_free_block_bytes;
    const planner::Blocking b = planner::solve_blocking(in, free_l1);
    map.emplace(key, b);
    return b;
}

Resolved resolve(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<ComputeConfigDescriptor>& compute_kernel_config,
    bool with_plan) {
    if ((sp_axis != 0 && sp_axis != 1) || tp_axis != 1 - sp_axis) {
        value_error(
            fmt::format("indexer_fused: tp_axis must be 1 - sp_axis, got sp_axis={}, tp_axis={}", sp_axis, tp_axis));
    }
    if (rope_tensors.has_value() != rotation.has_value()) {
        value_error("indexer_fused: rope_tensors and rotation must be given together");
    }
    const bool rope = rope_tensors.has_value();
    const ComputeConfigDescriptor cfg = compute_kernel_config.has_value()
                                            ? *compute_kernel_config
                                            : ComputeConfigDescriptor{
                                                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
                                                  .fp32_dest_acc_en = true,
                                                  .math_approx_mode = false};

    auto* mesh = hidden_states.device();
    const auto& mesh_shape = mesh->shape();
    TT_FATAL(mesh_shape.dims() == 2, "indexer_fused: the mesh must be 2D, got {}", mesh_shape);
    const uint32_t G = mesh_shape[tp_axis];
    const bool ring = topology == Topology::Ring && G >= 3;
    const uint32_t l_disc = planner::discover_links(*mesh, static_cast<uint32_t>(sp_axis), ring);
    const int64_t links = num_links.has_value() ? *num_links : static_cast<int64_t>(l_disc);

    // SUPPORTED, in the Python's axis order.
    refuse_unless(
        hidden_states.dtype() == DataType::BFLOAT16, "dtype", fmt::format("{}", hidden_states.dtype()), "[BFLOAT16]");
    refuse_unless(
        wq_b.dtype() == DataType::BFLOAT8_B || wq_b.dtype() == DataType::BFLOAT16,
        "weight_dtype",
        fmt::format("{}", wq_b.dtype()),
        "[BFLOAT8_B, BFLOAT16]");
    refuse_unless(
        hidden_states.layout() == Layout::TILE, "layout", fmt::format("{}", hidden_states.layout()), "[TILE]");
    refuse_unless(
        topology == Topology::Linear || topology == Topology::Ring,
        "topology",
        fmt::format("{}", static_cast<int>(topology)),
        "[Linear, Ring]");
    refuse_unless(links == 1 || links == 2, "num_links", fmt::format("{}", links), "[1, 2]");

    if (links > l_disc) {
        value_error(fmt::format("indexer_fused: num_links={} but only {} usable link(s) per hop", links, l_disc));
    }
    const auto& hs = hidden_states.logical_shape();
    if (hs.rank() != 4 || hs[0] != 1 || hs[1] != 1) {
        value_error(fmt::format("indexer_fused: hidden_states must be (1, 1, S, Hs), got {}", shape_list(hs)));
    }
    const uint32_t S = hs[2];
    const uint32_t Hs = hs[3];
    if (S % (32 * G) != 0 || Hs % 32 != 0) {
        value_error(fmt::format(
            "indexer_fused: S={} must split into whole tiles over G={}, Hs={} must be tile-aligned", S, G, Hs));
    }
    const auto& wqb_shape = wq_b.logical_shape();
    TT_FATAL(wqb_shape.rank() >= 2, "indexer_fused: wq_b must have rank >= 2, got {}", wqb_shape);
    const uint32_t Q = wqb_shape[-2];
    const uint32_t HD = wqb_shape[-1];
    if (Q % 32 != 0 || HD % (32 * planner::kHeadDim) != 0) {
        value_error(
            fmt::format("indexer_fused: wq_b must be (Q, H*128) with H % 32 == 0, got {}", shape_list(wqb_shape)));
    }
    const uint32_t H = HD / planner::kHeadDim;
    constexpr uint32_t D = planner::kHeadDim;

    struct Expect {
        const char* name;
        const Tensor* tensor;
        std::vector<uint32_t> shape;
    };
    std::vector<Expect> expect{
        {"qr", &qr, {1, 1, S / G, Q}},
        {"wk", &wk, {Hs, D}},
        {"weights_proj", &weights_proj, {Hs, H}},
    };
    Resolved r;
    if (rope) {
        for (const char* key : kRopeKeys) {
            if (!rope_tensors->contains(key)) {
                value_error("indexer_fused: rope_tensors needs cos_matrix, sin_matrix and trans_matrix");
            }
        }
        r.cos = rope_tensors->at("cos_matrix");
        r.sin = rope_tensors->at("sin_matrix");
        r.trans = rope_tensors->at("trans_matrix");
        expect.push_back({"cos_matrix", &*r.cos, {64}});
        expect.push_back({"sin_matrix", &*r.sin, {64}});
        expect.push_back({"trans_matrix", &*r.trans, {32, 32}});
        expect.push_back({"rotation", &*rotation, {D, D}});
        for (size_t i = 3; i < expect.size(); ++i) {
            const Tensor& t = *expect[i].tensor;
            if (t.dtype() != DataType::BFLOAT16 || t.layout() != Layout::TILE || !dram_interleaved(t)) {
                value_error(fmt::format("indexer_fused: {} must be bfloat16 TILE DRAM interleaved", expect[i].name));
            }
        }
    }
    for (const auto& e : expect) {
        if (!tail_equals(e.tensor->logical_shape(), e.shape)) {
            value_error(fmt::format(
                "indexer_fused: {} must be [{}], got {}",
                e.name,
                fmt::join(e.shape, ", "),
                shape_list(e.tensor->logical_shape())));
        }
    }
    if (wk.dtype() != wq_b.dtype()) {
        value_error("indexer_fused: wk and wq_b must share weight_dtype");
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"k_norm_weight", &k_norm_weight},
          std::pair<const char*, const Tensor*>{"k_norm_bias", &k_norm_bias}}) {
        if (t->layout() != Layout::TILE || t->logical_shape()[-1] != D) {
            value_error(fmt::format("indexer_fused: {} must be ({},) TILE", name, D));
        }
    }
    const auto& cs = index_kv_cache.logical_shape();
    const bool cache_bad_before_div = index_kv_cache.dtype() != DataType::BFLOAT8_B ||
                                      index_kv_cache.layout() != Layout::TILE || cs.rank() != 4 || cs[3] != D ||
                                      cs[2] % 32 != 0;
    // The Python divides by num_layers here (ZeroDivisionError).
    TT_FATAL(cache_bad_before_div || num_layers != 0, "indexer_fused: num_layers must not be 0");
    if (cache_bad_before_div || static_cast<int64_t>(cs[0]) % num_layers != 0 || layer_idx < 0 ||
        layer_idx >= num_layers || index_kv_cache.memory_config().buffer_type() != BufferType::DRAM) {
        value_error(fmt::format(
            "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128) bfloat8_b TILE in DRAM, got {}",
            shape_list(cs)));
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"hidden_states", &hidden_states},
          std::pair<const char*, const Tensor*>{"qr", &qr},
          std::pair<const char*, const Tensor*>{"wk", &wk},
          std::pair<const char*, const Tensor*>{"wq_b", &wq_b},
          std::pair<const char*, const Tensor*>{"weights_proj", &weights_proj}}) {
        if (!dram_interleaved(*t)) {
            value_error(fmt::format("indexer_fused: {} must be DRAM interleaved", name));
        }
    }
    if (!with_plan) {
        return r;  // the Python validate() stops here: nothing allocated, nothing planned
    }

    // Per-mesh persistent L1 state before any L1 tensor of this call (scratch) is allocated.
    mesh_resources(*mesh);

    r.mesh = mesh;
    r.params = IndexerFusedParams{
        .layer_idx = static_cast<uint32_t>(layer_idx),
        .num_layers = static_cast<uint32_t>(num_layers),
        .sp_axis = static_cast<uint32_t>(sp_axis),
        .tp_axis = static_cast<uint32_t>(tp_axis),
        .epsilon = epsilon,
        .rope = rope,
        .ring = ring,
        .num_links = static_cast<uint32_t>(links),
        .math_fidelity = cfg.math_fidelity,
        .fp32_dest_acc_en = cfg.fp32_dest_acc_en,
        .mesh_rows = mesh_shape[0],
        .mesh_cols = mesh_shape[1],
    };
    const planner::PlanInputs inputs =
        plan_inputs_of(r.params, hidden_states, qr, wk, wq_b, weights_proj, k_norm_weight);
    const planner::Blocking blocking = blocking_for(*mesh, inputs, static_cast<uint32_t>(mesh->id()));
    r.params.kb_q = blocking.kb_q;
    r.params.rope_rows = blocking.rope_rows;
    r.params.depth_wp = blocking.depth_wp;
    r.plan = &planner::plan_for(inputs, blocking);
    return r;
}

}  // namespace

std::tuple<Tensor, Tensor> indexer_fused(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const Tensor& slot_idx,
    const Tensor& kv_actual_global,
    const Tensor& valid_global,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors,
    const std::optional<Tensor>& scratch_tensor) {
    const Resolved r = resolve(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope_tensors,
        rotation,
        topology,
        num_links,
        compute_kernel_config,
        /*with_plan=*/true);
    std::optional<Tensor> q_output;
    std::optional<Tensor> weights_output;
    if (output_tensors.has_value()) {
        TT_FATAL(
            output_tensors->size() == 2,
            "indexer_fused: output_tensors must hold 2 entries (q, weights), got {}",
            output_tensors->size());
        q_output = (*output_tensors)[0];
        weights_output = (*output_tensors)[1];
    }
    const Tensor scratch = scratch_tensor.has_value()
                               ? *scratch_tensor
                               : create_device_tensor(planner::exchange_scratch_spec(*r.plan), r.mesh);
    const IndexerFusedInputs inputs{
        .hidden_states = hidden_states,
        .qr = qr,
        .wk = wk,
        .k_norm_weight = k_norm_weight,
        .k_norm_bias = k_norm_bias,
        .wq_b = wq_b,
        .weights_proj = weights_proj,
        .index_kv_cache = index_kv_cache,
        .slot_idx = slot_idx,
        .kv_actual_global = kv_actual_global,
        .valid_global = valid_global,
        .cos_matrix = r.cos,
        .sin_matrix = r.sin,
        .trans_matrix = r.trans,
        .rotation = rotation,
        .scratch = scratch,
        .q_output = q_output,
        .weights_output = weights_output,
    };
    auto outputs = ttnn::prim::indexer_fused(r.params, inputs);
    return {outputs[0], outputs[1]};
}

Tensor indexer_fused_scratch_tensor(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const Tensor& /*slot_idx*/,
    const Tensor& /*kv_actual_global*/,
    const Tensor& /*valid_global*/,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config) {
    const Resolved r = resolve(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope_tensors,
        rotation,
        topology,
        num_links,
        compute_kernel_config,
        /*with_plan=*/true);
    return create_device_tensor(planner::exchange_scratch_spec(*r.plan), r.mesh);
}

void indexer_fused_check_call(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const Tensor& /*slot_idx*/,
    const Tensor& /*kv_actual_global*/,
    const Tensor& /*valid_global*/,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config) {
    resolve(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope_tensors,
        rotation,
        topology,
        num_links,
        compute_kernel_config,
        /*with_plan=*/false);
}

}  // namespace ttnn
