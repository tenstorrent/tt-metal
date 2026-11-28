// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "a2a_wkv_b2_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "device/a2a_wkv_b2_device_operation_types.hpp"
#include "a2a_wkv_b2.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

namespace {

// A support refusal reaches Python as the ttnn.operations._op_contract exception of the same name, the
// NotImplementedError subclasses the eval harness recognizes as a deliberate refusal. Any other exception
// falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (const NumLinksNotImplemented& refusal) {
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

}  // namespace

void bind_a2a_wkv_b2_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"a2a_wkv_b2">(
        mod,
        R"doc(
        Fused all-to-all (sequence-sharded -> head-sharded) and per-head wkv_b2 projection.

        For the chip at position r of its ring along ``cluster_axis`` (n chips), with attn_j the input of
        the chip at position j of the same ring:

            out_r[0, h, T*j + t, :] = attn_j[0, H/n*r + h, t, :] @ W[0, H/n*r + h, :, :]

        Every chip applies W to its own tokens of all H heads, then sends each destination chip its H/n
        heads' bfloat8_b result over the fabric, straight into the destination's L1 output tiles.

        Args:
            input_tensor (ttnn.Tensor): attn [1, H, T, L] per chip, bfloat16, ROW_MAJOR, DRAM interleaved.
            weight (ttnn.Tensor): W [1, H, L, V] per chip (all heads), bfloat8_b, TILE, DRAM interleaved.

        Keyword Args:
            cluster_axis (int): mesh axis of the ring. Defaults to 1.
            num_links (int): fabric links per ring direction. Defaults to 2.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): defaults to HiFi2, no fp32 DEST
                accumulation, exact math.

        Returns:
            ttnn.Tensor: [1, H/n, T*n, V] per chip, bfloat8_b, TILE, L1 interleaved.

        Raises:
            UnsupportedAxisValue: an input outside SUPPORTED.
            ValueError: shapes, cluster axis or memory placement outside the op's shape contract.
            NotImplementedError: num_links differs from the ring's streams per direction.
        )doc",
        &ttnn::a2a_wkv_b2,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("cluster_axis") = 1,
        nb::arg("num_links") = 2,
        nb::arg("compute_kernel_config") = nb::none());
}

}  // namespace ttnn::operations::a2a_wkv_b2
