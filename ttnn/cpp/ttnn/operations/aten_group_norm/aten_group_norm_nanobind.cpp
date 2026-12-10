// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_group_norm_device_operation_types.hpp"
#include "aten_group_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_group_norm {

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
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

}  // namespace

void bind_aten_group_norm_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_group_norm">(
        mod,
        R"doc(
        torch's native_group_norm(x, weight, bias, N, C, HxW, group, eps) on device. For each sample n and group g of
        C / group consecutive channels: mean = E[x], rstd = 1 / sqrt(Var[x] + eps) (biased variance),
        out = (x - mean) * rstd * weight[c] + bias[c], computed in float32 and rounded once. One program per call.

        Args:
            x (ttnn.Tensor): bfloat16 or float32, TILE, interleaved DRAM or L1. memory_format="contiguous": the
                logical torch shape (N, C, *) of rank >= 2 with prod(*) = HxW; "channels_last": (N, 1, HxW, C).
            weight (ttnn.Tensor or None): a (C,) TILE tensor of x's dtype.
            bias (ttnn.Tensor or None): a (C,) TILE tensor of x's dtype.
            N (int): samples. C (int): channels. HxW (int): spatial elements per channel.
            group (int): number of groups, dividing C.
            eps (float): added to the variance.

        Keyword Args:
            return_stats (bool): True (default): native_group_norm, mean and rstd written; False: group_norm.
            memory_format (str): "contiguous" (default) or "channels_last".
            memory_config (ttnn.MemoryConfig, optional): where the outputs go (DRAM interleaved by default).
            output_tensors (list of ttnn.Tensor or None, optional): preallocated (out, mean, rstd), each matching
                the spec the op would allocate.

        Returns:
            (out, mean, rstd): out of x's shape and dtype; mean, rstd (N, group) TILE of x's dtype, or None when
            return_stats is False.

        Raises:
            ValueError: a malformed call (shapes, types, sharded tensors, devices).
            ttnn.operations._op_contract.UnsupportedAxisValue: a cell outside SUPPORTED (mixed weight / bias dtype).
        )doc",
        &ttnn::aten_group_norm,
        nb::arg("x"),
        nb::arg("weight").none(),
        nb::arg("bias").none(),
        nb::arg("N"),
        nb::arg("C"),
        nb::arg("HxW"),
        nb::arg("group"),
        nb::arg("eps"),
        nb::kw_only(),
        nb::arg("return_stats") = true,
        nb::arg("memory_format") = "contiguous",
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_group_norm
