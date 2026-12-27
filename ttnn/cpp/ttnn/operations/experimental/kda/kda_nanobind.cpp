// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "kda_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "state_transfer.hpp"
#include "ttnn-nanobind/bind_function.hpp"

#include "ttnn/operations/experimental/kda/affine_exclusive_scan/affine_exclusive_scan_nanobind.hpp"
#include "ttnn/operations/experimental/kda/chain_affine_transforms/chain_affine_transforms_nanobind.hpp"
#include "ttnn/operations/experimental/kda/qkv_causal_conv1d_silu/qkv_causal_conv1d_silu_nanobind.hpp"
#include "ttnn/operations/experimental/kda/recurrent_chunk_scan/recurrent_chunk_scan_nanobind.hpp"
#include "ttnn/operations/experimental/kda/relay_chunk_scan/relay_chunk_scan_nanobind.hpp"
#include "ttnn/operations/experimental/kda/prepare_chunk_recurrence/prepare_chunk_recurrence_nanobind.hpp"
#include "ttnn/operations/experimental/kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm_nanobind.hpp"

namespace ttnn::operations::experimental::kda::detail {

void bind_kda(nb::module_& mod) {
    auto kda_module = mod.def_submodule("kda", "Experimental KDA operations");
    ttnn::bind_function<"load_state", "ttnn.experimental.kda.">(
        kda_module,
        R"doc(
            Gather one local KDA entry from slot-major recurrent [N,H,K,V] and convolution [N,P,C] slabs.
            N = slots * num_layers. The tiled carry is FP32 and the row-major history is BF16.
            Returns taps, carry, convolution start/end and recurrence start/end. Recurrence bounds count
            updates. A zero start returns cleared tensors without reading previous state.

            An optional row-major uint32 device record [slot, start, end] overrides the scalar arguments.
            Out-of-range device slots use cleared state with bounds [0, chunk_size]. The optional
            history_page_order maps each working history row to its stored row. Defaults to identity.
        )doc",
        &ttnn::experimental::kda::load_state,
        nb::arg("recurrent"),
        nb::arg("convolution"),
        nb::kw_only(),
        nb::arg("layer"),
        nb::arg("num_layers"),
        nb::arg("chunk_size"),
        nb::arg("slot") = 0,
        nb::arg("start") = 0,
        nb::arg("end") = 0,
        nb::arg("metadata") = nb::none(),
        nb::arg("updates_per_token") = 1,
        nb::arg("history_page_order") = std::vector<uint32_t>{});
    ttnn::bind_function<"store_state", "ttnn.experimental.kda.">(
        kda_module,
        R"doc(
            Publish a local FP32 carry and BF16 taps to one slot and layer. Return the two updated slabs.
            Uses the same slot-major layout and history_page_order as load_state. An optional device record
            overrides the scalar slot. Out-of-range device slots leave both slabs untouched.
        )doc",
        &ttnn::experimental::kda::store_state,
        nb::arg("recurrent"),
        nb::arg("convolution"),
        nb::arg("carry"),
        nb::arg("taps"),
        nb::kw_only(),
        nb::arg("layer"),
        nb::arg("num_layers"),
        nb::arg("slot") = 0,
        nb::arg("metadata") = nb::none(),
        nb::arg("history_page_order") = std::vector<uint32_t>{});
    affine_exclusive_scan::detail::bind_affine_exclusive_scan(kda_module);
    chain_affine_transforms::detail::bind_chain_affine_transforms(kda_module);
    qkv_causal_conv1d_silu::detail::bind_qkv_causal_conv1d_silu(kda_module);
    recurrent_chunk_scan::detail::bind_recurrent_chunk_scan(kda_module);
    relay_chunk_scan::detail::bind_relay_chunk_scan(kda_module);
    prepare_chunk_recurrence::detail::bind_prepare_chunk_recurrence(kda_module);
    sigmoid_gated_rms_norm::detail::bind_sigmoid_gated_rms_norm(kda_module);
}

}  // namespace ttnn::operations::experimental::kda::detail
