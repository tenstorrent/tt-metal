// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "device/indexer_fused_device_operation_types.hpp"
#include "indexer_fused.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::indexer_fused {

namespace {

// A support refusal reaches Python as NotImplementedError. Any other exception falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

// rope_tensors[k] for each key. A key that cannot be read is left out of the map, so the C++ checks refuse the call
// with a ValueError. GIL held.
std::optional<std::map<std::string, Tensor>> rope_map_of(const nb::object& rope_tensors) {
    std::optional<std::map<std::string, Tensor>> rope;
    if (!rope_tensors.is_none()) {
        rope.emplace();
        for (const char* key : {"cos_matrix", "sin_matrix", "trans_matrix"}) {
            std::optional<Tensor> value;
            try {
                const nb::object item = rope_tensors[key];
                value = nb::cast<Tensor>(item);
            } catch (const nb::python_error&) {
                continue;  // KeyError / TypeError: the C++ entry refuses the missing key
            }
            rope->emplace(key, *value);
        }
    }
    return rope;
}

// The indexer_fused overload for a rope_tensors the dict overload cannot convert (a list, a non-dict mapping):
// nanobind reaches it only then, every other parameter typed as in the first overload.
std::tuple<Tensor, Tensor> indexer_fused_any_rope(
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
    const ttnn::experimental::IndexerFusedResources& resources,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const nb::object& rope_tensors,
    const std::optional<Tensor>& rotation,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors,
    const std::optional<Tensor>& scratch_tensor) {
    const auto rope = rope_map_of(rope_tensors);
    const nb::gil_scoped_release release;
    return ttnn::experimental::indexer_fused(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        slot_idx,
        kv_actual_global,
        valid_global,
        resources,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope,
        rotation,
        topology,
        num_links,
        compute_kernel_config,
        output_tensors,
        scratch_tensor);
}

}  // namespace

void bind_indexer_fused_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    nb::class_<ttnn::experimental::IndexerFusedResources>(
        mod,
        "IndexerFusedResources",
        R"doc(
        The state ttnn.experimental.indexer_fused keeps on one mesh between calls: four arrival counters on the A region,
        the port ready counter and the port mailboxes (L1). Every call returns the counters to zero, so one object serves
        any number of calls on its mesh, one at a time. Created by ttnn.experimental.indexer_fused_resources; freed when
        the last reference goes, which must be after the last call that uses it has finished.
        )doc");

    ttnn::bind_function<"indexer_fused_resources", "ttnn.experimental.">(
        mod,
        R"doc(
        Creates the zeroed IndexerFusedResources of mesh_device and waits until they are on device. It writes the
        device, so call it outside trace capture, once per mesh.
        )doc",
        &ttnn::experimental::indexer_fused_resources,
        nb::arg("mesh_device"));

    ttnn::bind_function<"indexer_fused", "ttnn.experimental.">(
        mod,
        R"doc(
        The fused DSA indexer stem on a mesh, one program per mesh. Per device (s, t), D = 128, r = S / G:

            k       = layer_norm(sum_t' hidden[s,t'] @ wk[s,t'], eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8)
            weights = (sum_t' hidden[s,t'] @ weights_proj[s,t'])[t*r : (t+1)*r]                     (1, 1, r, H) bf16
            q       = heads(qr[s,t] @ wq_b)                                                           (1, H, r, 128) bf8

        Variant rope_hadamard (rope_tensors + rotation): interleaved RoPE on channels 0..63 of every key row and
        query head at their positions, then @ rotation, before the bf8 cast.

        Args:
            hidden_states (ttnn.Tensor): (1, 1, S, Hs) bfloat16 TILE, DRAM interleaved.
            qr (ttnn.Tensor): (1, 1, S / G, Q) bfloat16, DRAM interleaved.
            wk (ttnn.Tensor): (Hs, 128), same dtype as wq_b.
            k_norm_weight (ttnn.Tensor): (128,) bfloat16 TILE, DRAM interleaved.
            k_norm_bias (ttnn.Tensor): (128,) bfloat16 TILE, DRAM interleaved.
            wq_b (ttnn.Tensor): (Q, H * 128), bfloat8_b or bfloat16.
            weights_proj (ttnn.Tensor): (Hs, H) bfloat16.
            index_kv_cache (ttnn.Tensor): (U * L, 1, T_local, 128) bfloat8_b TILE in DRAM, written in place.
            slot_idx (ttnn.Tensor): cache slot of the user, element 0 of a uint32 ROW_MAJOR DRAM interleaved tensor
                (read on device).
            kv_actual_global (ttnn.Tensor): global position of the chunk's first token, a multiple of 32 (read on
                device, same format).
            valid_global (ttnn.Tensor): global end of the chunk's valid tokens (read on device, same format).

        Keyword Args:
            resources (ttnn.experimental.IndexerFusedResources): the mesh's counters and mailboxes, from
                ttnn.experimental.indexer_fused_resources. Kept by the caller for every call on the mesh.
            layer_idx (int): layer written in the cache, 0 <= layer_idx < num_layers.
            num_layers (int): layers interleaved in the cache.
            sp_axis (int): mesh axis of sequence parallelism (0 or 1).
            tp_axis (int): 1 - sp_axis.
            epsilon (float): LayerNorm epsilon. Defaults to 1e-6.
            rope_tensors (dict, optional): cos_matrix, sin_matrix, trans_matrix (bfloat16 TILE DRAM interleaved).
            rotation (ttnn.Tensor, optional): (128, 128) rotation, given together with rope_tensors.
            topology (ttnn.Topology): Linear or Ring. Defaults to Linear. Ring on a TP group of 3 or more needs the
                open fabric to wrap tp_axis with its closing link wired (FABRIC_2D_TORUS_X for axis 1,
                FABRIC_2D_TORUS_Y for axis 0, FABRIC_2D_TORUS_XY for both); otherwise it is refused (ValueError).
            num_links (int, optional): fabric links per hop, 1 or 2; the usable links up to 2 when None.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): defaults to HiFi2, fp32 DEST. HiFi2 or
                higher and fp32_dest_acc_en=True are required.
            output_tensors (list of ttnn.Tensor or None, optional): preallocated [q, weights].
            scratch_tensor (ttnn.Tensor, optional): exchange scratch of the call
                (ttnn.experimental.indexer_fused_scratch_tensor); allocated in L1 per call when None. Like any op's
                intermediate buffers, a per-call scratch captured in a trace is reused by its replays, so nothing may
                be allocated between capture and replay; a scratch that outlives the trace lifts that, at the cost of
                L1 held between calls.

        Returns:
            tuple[ttnn.Tensor, ttnn.Tensor]: q (1, H, S / G, 128) bfloat8_b and weights (1, 1, S / G, H) bfloat16.

        Raises:
            NotImplementedError: an input outside the support contract, or a device other than Blackhole.
            ValueError: inputs that do not fit together or that the cluster cannot satisfy.
        )doc",
        ttnn::overload_t(
            &ttnn::experimental::indexer_fused,
            nb::arg("hidden_states"),
            nb::arg("qr"),
            nb::arg("wk"),
            nb::arg("k_norm_weight"),
            nb::arg("k_norm_bias"),
            nb::arg("wq_b"),
            nb::arg("weights_proj"),
            nb::arg("index_kv_cache"),
            nb::arg("slot_idx"),
            nb::arg("kv_actual_global"),
            nb::arg("valid_global"),
            nb::kw_only(),
            nb::arg("resources"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("sp_axis"),
            nb::arg("tp_axis"),
            nb::arg("epsilon") = 1e-6,
            nb::arg("rope_tensors") = nb::none(),
            nb::arg("rotation") = nb::none(),
            nb::arg("topology") = tt::tt_fabric::Topology::Linear,
            nb::arg("num_links") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("output_tensors") = nb::none(),
            nb::arg("scratch_tensor") = nb::none()),
        ttnn::gil_held_overload_t(
            &indexer_fused_any_rope,
            nb::arg("hidden_states"),
            nb::arg("qr"),
            nb::arg("wk"),
            nb::arg("k_norm_weight"),
            nb::arg("k_norm_bias"),
            nb::arg("wq_b"),
            nb::arg("weights_proj"),
            nb::arg("index_kv_cache"),
            nb::arg("slot_idx"),
            nb::arg("kv_actual_global"),
            nb::arg("valid_global"),
            nb::kw_only(),
            nb::arg("resources"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("sp_axis"),
            nb::arg("tp_axis"),
            nb::arg("epsilon") = 1e-6,
            nb::arg("rope_tensors") = nb::none(),
            nb::arg("rotation") = nb::none(),
            nb::arg("topology") = tt::tt_fabric::Topology::Linear,
            nb::arg("num_links") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("output_tensors") = nb::none(),
            nb::arg("scratch_tensor") = nb::none()));

    ttnn::bind_function<"indexer_fused_scratch_tensor", "ttnn.experimental.">(
        mod,
        R"doc(
        The exchange scratch tensor a call of ttnn.experimental.indexer_fused with these arguments uses (L1,
        height-sharded on the call's A cells). Pass it as scratch_tensor to calls with the same arguments to skip the
        per-call allocation or to keep a traced call's scratch alive. Takes
        ttnn.experimental.indexer_fused's arguments without the three position tensors and refuses what it refuses.
        )doc",
        &ttnn::experimental::indexer_fused_scratch_tensor,
        nb::arg("hidden_states"),
        nb::arg("qr"),
        nb::arg("wk"),
        nb::arg("k_norm_weight"),
        nb::arg("k_norm_bias"),
        nb::arg("wq_b"),
        nb::arg("weights_proj"),
        nb::arg("index_kv_cache"),
        nb::kw_only(),
        nb::arg("layer_idx"),
        nb::arg("num_layers"),
        nb::arg("sp_axis"),
        nb::arg("tp_axis"),
        nb::arg("epsilon") = 1e-6,
        nb::arg("rope_tensors") = nb::none(),
        nb::arg("rotation") = nb::none(),
        nb::arg("topology") = tt::tt_fabric::Topology::Linear,
        nb::arg("num_links") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::indexer_fused
