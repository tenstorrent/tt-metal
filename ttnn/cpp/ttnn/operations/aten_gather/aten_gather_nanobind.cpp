// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_gather_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/aten_gather_device_operation_types.hpp"
#include "aten_gather.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_gather {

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
    } catch (const SupportRefusal& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("SupportRefusal");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

// The fallback overload: reached only when x or index is not a ttnn.Tensor (every other parameter is typed as in
// the tensor overload). The contract makes that a ValueError naming the argument, as the Python op raised it.
Tensor refuse_non_tensor(
    nb::handle x,
    int32_t /*dim*/,
    nb::handle index,
    const std::string& /*mode*/,
    const std::optional<MemoryConfig>& /*memory_config*/,
    const std::optional<Tensor>& /*output_tensor*/) {
    const nb::gil_scoped_acquire acquire;  // bind_function releases the GIL; inspecting Python objects needs it
    const bool x_is_tensor = nb::isinstance<Tensor>(x);
    const nb::handle offender = x_is_tensor ? index : x;
    throw std::invalid_argument(
        std::string("aten_gather: ") + (x_is_tensor ? "index" : "x") + " must be a ttnn.Tensor, got " +
        nb::cast<std::string>(offender.type().attr("__name__")));
}

}  // namespace

void bind_aten_gather_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_gather">(
        mod,
        R"doc(
        torch.gather / torch.index_select / F.embedding (chosen by `mode`) on device tensors, bit for bit, as one
        program. Every index entry is clamped to [0, x.size(dim) - 1].

        Args:
            x (ttnn.Tensor): the source, TILE layout, interleaved, bfloat16 / float32 / int32, rank 1..8.
            dim (int): the indexed dim of x (negative counts from the end; embedding: 0 or -2).
            index (ttnn.Tensor): int32, interleaved, TILE layout. gather: rank of x, no larger than x off `dim`;
                index_select: 1-D; embedding: ids of any shape.

        Keyword Args:
            mode (str): "gather", "index_select" or "embedding".
            memory_config (ttnn.MemoryConfig, optional): the output's interleaved placement (default DRAM).
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: TILE layout, x's dtype; gather: the index's shape; index_select: x's shape with
            len(index) at `dim`; embedding: index.shape + (x.shape[-1],).

        Raises:
            ValueError: the call breaks the contract (mode, dtypes, ranks, shapes, dim, sharding).
            UnsupportedAxisValue: an axis outside SUPPORTED (e.g. a ROW_MAJOR layout).
            SupportRefusal: a gather stage over the resident L1 budget.
        )doc",
        ttnn::overload_t(
            &ttnn::aten_gather,
            nb::arg("x"),
            nb::arg("dim").noconvert(),
            nb::arg("index"),
            nb::kw_only(),
            nb::arg("mode"),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()),
        ttnn::overload_t(
            &refuse_non_tensor,
            nb::arg("x"),
            nb::arg("dim").noconvert(),
            nb::arg("index"),
            nb::kw_only(),
            nb::arg("mode"),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()));
}

}  // namespace ttnn::operations::aten_gather
