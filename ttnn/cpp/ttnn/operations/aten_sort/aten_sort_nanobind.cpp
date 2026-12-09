// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_sort_device_operation_types.hpp"
#include "aten_sort.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_sort {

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

void bind_aten_sort_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_sort">(
        mod,
        R"doc(
        (values, indices) = torch.sort(x, dim, descending, stable=True) for mode "sort",
        torch.topk(x, k, dim, largest, sorted) for mode "topk". One device program per call.

        Args:
            x (ttnn.Tensor): bfloat16, float32 or int32, TILE layout, interleaved, rank 1..8.

        Keyword Args:
            mode (str): "sort" or "topk".
            dim (int): the dimension to sort along. Defaults to -1.
            k (int, optional): topk's k, 1 <= k <= x.shape[dim]; None for "sort".
            descending (bool): sort order ("sort" only). Defaults to False.
            largest (bool): the k largest (True) or smallest ("topk" only). Defaults to True.
            sorted (bool): "topk" only; the result is always sorted. Defaults to True.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM.
            output_tensors (list of optional ttnn.Tensor, optional): preallocated (values, indices), each
                matching the spec the op would allocate.

        Returns:
            (ttnn.Tensor, ttnn.Tensor): values (x's dtype, bit-exact copies of x's elements) and indices
            (int32), TILE, with zeros in their tile padding.

        Raises:
            ValueError: invalid arguments (mode, dtype, rank, dim, k, the other mode's arguments, sharding).
            UnsupportedAxisValue: x not in TILE layout.
        )doc",
        &ttnn::aten_sort,
        nb::arg("x"),
        nb::kw_only(),
        nb::arg("mode"),
        nb::arg("dim") = -1,
        nb::arg("k") = nb::none(),
        nb::arg("descending") = false,
        nb::arg("largest") = true,
        nb::arg("sorted") = true,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_sort
