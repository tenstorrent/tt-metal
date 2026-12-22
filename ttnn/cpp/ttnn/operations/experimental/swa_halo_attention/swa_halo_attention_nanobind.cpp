// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "device/swa_halo_attention_device_operation_types.hpp"
#include "swa_halo_attention.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::swa_halo_attention::detail {

namespace {

void translate_swa_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const ttnn::experimental::prim::UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (const ttnn::experimental::prim::ExcludedCell& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("ExcludedCell");
        PyErr_SetString(type.ptr(), refusal.what());
    }
}

}  // namespace

void bind_swa_halo_attention(nb::module_& mod) {
    nb::register_exception_translator(&translate_swa_refusal);

    ttnn::bind_function<"swa_halo_attention", "ttnn.experimental.">(
        mod,
        R"doc(
        MiMo-V2-Flash sliding-window attention (window 128) fused with the SP halo exchange and the update of the
        slot's 128-row KV ring, implemented as a native C++ WorkloadDescriptor device operation.
        )doc",
        &ttnn::experimental::swa_halo_attention,
        nb::arg("q"),
        nb::arg("kv"),
        nb::arg("key_ring"),
        nb::arg("value_ring"),
        nb::arg("sink"),
        nb::arg("slot"),
        nb::arg("start"),
        nb::arg("end"),
        nb::kw_only(),
        nb::arg("num_q_heads") = 16,
        nb::arg("num_kv_heads") = 2,
        nb::arg("head_dim") = 192,
        nb::arg("v_head_dim") = 128,
        nb::arg("scale") = 0.07216878364870322f,
        nb::arg("window") = 128,
        nb::arg("chunk") = 5120,
        nb::arg("cluster_axis") = 0,
        nb::arg("num_links") = 2,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::experimental::swa_halo_attention::detail
