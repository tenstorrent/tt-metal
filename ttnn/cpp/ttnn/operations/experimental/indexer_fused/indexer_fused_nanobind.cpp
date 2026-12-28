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
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>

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
    const ttnn::experimental::IndexerFusedPosition& slot_idx,
    const ttnn::experimental::IndexerFusedPosition& kv_actual_global,
    const ttnn::experimental::IndexerFusedPosition& valid_global,
    const tt::tt_metal::GlobalSemaphore& ready_semaphore,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const nb::object& rope_tensors,
    const std::optional<Tensor>& rotation,
    std::optional<int32_t> num_links,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors,
    std::optional<int32_t> row_blocks,
    const std::optional<Tensor>& projected_q,
    const std::optional<Tensor>& query_rotation,
    std::optional<float> key_limit) {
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
        ready_semaphore,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope,
        rotation,
        num_links,
        compute_kernel_config,
        output_tensors,
        row_blocks,
        projected_q,
        query_rotation,
        key_limit);
}

}  // namespace

void bind_indexer_fused_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"indexer_fused", "ttnn.experimental.">(
        mod,
        R"doc(
        The fused DSA indexer stem on a mesh, one program per mesh. Per device (s, t), D = 128, r = S / G:

            k       = layer_norm(sum_t' hidden[s,t'] @ wk[s,t'], eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8 or bf4)
            weights = (sum_t' hidden[s,t'] @ weights_proj[s,t'])[t*r : (t+1)*r]                     (1, 1, r, H) bf16
            q       = heads(qr[s,t] @ wq_b)                                                           (1, H, r, 128) bf8

        Variant rope_hadamard (rope_tensors + rotation): interleaved RoPE on channels 0..63 of every key row and
        query head at their positions, then @ rotation, before packing to the output format.

        Args:
            hidden_states (ttnn.Tensor): (1, 1, S, Hs) bfloat16 TILE, interleaved in DRAM or L1.
            qr (ttnn.Tensor): (1, 1, S / G, Q) bfloat16 TILE, DRAM interleaved.
            wk (ttnn.Tensor): (Hs, 128) TILE, DRAM interleaved, same dtype as wq_b unless projected_q is given.
            k_norm_weight (ttnn.Tensor): (128,) bfloat16 TILE, DRAM interleaved.
            k_norm_bias (ttnn.Tensor): (128,) bfloat16 TILE, DRAM interleaved.
            wq_b (ttnn.Tensor): (Q, H * 128) TILE, DRAM interleaved, bfloat8_b or bfloat16.
            weights_proj (ttnn.Tensor): (Hs, H) bfloat16 TILE, DRAM interleaved.
            index_kv_cache (ttnn.Tensor): (U * L, 1, T_local, 128) bfloat8_b or bfloat4_b TILE in DRAM, written in place.
            slot_idx (ttnn.Tensor or int): cache slot of the user.
            kv_actual_global (ttnn.Tensor or int): global position of the chunk's first token, a multiple of 32.
            valid_global (ttnn.Tensor or int): global end of the chunk's valid tokens.

            The three positions are all tensors or all ints; a mix raises ValueError. A tensor is uint32 ROW_MAJOR,
            DRAM interleaved, and its element 0 is read on device every call, so a trace replay uses what the caller
            wrote into it since the capture. An int is written into the program on every call and allocates nothing;
            under trace capture its value is baked into the trace, like any other host argument.
            Ints are checked against the cache and the RoPE tables (ValueError). Tensors are not read on the host:
            they must hold the same values on every device of a TP group (each device counts its neighbours'
            arrivals from them, so differing values hang the mesh), and a slot or row past the cache skips its write.

        Keyword Args:
            ready_semaphore (ttnn.GlobalSemaphore): the one counter the op keeps across calls, its TP neighbours'
                ready handshake: a neighbour's ready can land before this chip's program starts, so its L1 word must
                stay reserved between calls. Create it once per mesh with
                ttnn.create_global_semaphore(mesh_device, cores, 0, buffer_type), on cores covering the worker grid's
                row 0 (the full worker grid will do) in L1_SMALL or L1, call ttnn.synchronize_device(mesh_device)
                before the first call (every chip must have zeroed it before a neighbour increments it), and pass it
                to every call on that mesh. Each call returns it to zero. Dedicated to indexer_fused: no other op may
                use it. One semaphore serves one (sp_axis, num_links) setting: the ports it pairs depend on both, so
                calls that change either need their own semaphore (or ttnn.synchronize_device between them). Anything
                else (another mesh's, DRAM, cores missing row 0) raises ValueError. Everything else the op
                synchronizes on is its own program's, set up at the start of every call.
            layer_idx (int): layer written in the cache, 0 <= layer_idx < num_layers.
            num_layers (int): layers interleaved in the cache.
            sp_axis (int): mesh axis of sequence parallelism (0 or 1).
            tp_axis (int): 1 - sp_axis. The TP collectives follow the open fabric along it: a ring where the fabric
                wraps tp_axis with its closing link wired (FABRIC_2D_TORUS_X for axis 1, FABRIC_2D_TORUS_Y for axis
                0, FABRIC_2D_TORUS_XY for both) and the group has 3 or more devices, a line otherwise.
            epsilon (float): LayerNorm epsilon. Defaults to 1e-6.
            rope_tensors (dict, optional): cos_matrix, sin_matrix, trans_matrix (bfloat16 TILE DRAM interleaved).
            rotation (ttnn.Tensor, optional): (128, 128) rotation, required with rope_tensors or projected_q.
            num_links (int, optional): fabric links per hop, 1 or 2; the usable links up to 2 when None.
            compute_kernel_config (ttnn.WormholeComputeKernelConfig, optional): defaults to HiFi2, fp32 DEST. HiFi2 or
                higher and fp32_dest_acc_en=True are required.
            output_tensors (list of ttnn.Tensor or None, optional): preallocated [q, weights].
            projected_q (ttnn.Tensor, optional): direct queries after TP reduction, (1, 1, S/G, H*128)
                bfloat16 TILE in interleaved DRAM. In this mode qr supplies [log(position+1), 1] per local
                row and wq_b supplies [scale, bias] per column (Q=2, both bfloat16, zero-padded to a tile).
                Computes heads(projected_q * (qr @ wq_b)). Requires rotation for the keys. With rope_tensors
                the same rotation follows RoPE on both Q and K. Without RoPE, projected_q already includes
                the rotation folded into the projection weights. wk may still be bfloat8_b.
            query_rotation (ttnn.Tensor, optional): (128, 128) rotation of the queries, given with rope_tensors when
                it differs from the keys' rotation.
            key_limit (float, optional): clamp the rotated keys to +-key_limit and round them to the nearest bfloat4_b
                value (ties to even) before the cache write, which otherwise truncates. Requires rope_tensors and a
                bfloat4_b index_kv_cache.
            row_blocks (int, optional): run the rows in this many passes, each holding a 1 / row_blocks share of the
                rows in L1 (the weights are multicast once per pass). It must divide S / (32 * G). When None, the
                fewest passes whose buffers fit the free L1: one up to about 5,120 rows per device (Kimi-K3.1) /
                4,224 (GLM-5.3) on a TP group of 4 at an empty L1, more above. A given value that does not fit is
                refused (ValueError).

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
            nb::arg("ready_semaphore"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("sp_axis"),
            nb::arg("tp_axis"),
            nb::arg("epsilon") = 1e-6,
            nb::arg("rope_tensors") = nb::none(),
            nb::arg("rotation") = nb::none(),
            nb::arg("num_links") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("output_tensors") = nb::none(),
            nb::arg("row_blocks") = nb::none(),
            nb::arg("projected_q") = nb::none(),
            nb::arg("query_rotation") = nb::none(),
            nb::arg("key_limit") = nb::none()),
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
            nb::arg("ready_semaphore"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("sp_axis"),
            nb::arg("tp_axis"),
            nb::arg("epsilon") = 1e-6,
            nb::arg("rope_tensors") = nb::none(),
            nb::arg("rotation") = nb::none(),
            nb::arg("num_links") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("output_tensors") = nb::none(),
            nb::arg("row_blocks") = nb::none(),
            nb::arg("projected_q") = nb::none(),
            nb::arg("query_rotation") = nb::none(),
            nb::arg("key_limit") = nb::none()));
}

}  // namespace ttnn::operations::experimental::indexer_fused
