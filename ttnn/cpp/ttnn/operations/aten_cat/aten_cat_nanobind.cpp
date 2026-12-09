// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "device/aten_cat_device_operation_types.hpp"
#include "aten_cat.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_cat {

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

void bind_aten_cat_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_cat">(
        mod,
        R"doc(
        ``torch.cat(tensors, dim)`` on device: one program, a new output buffer, zeros in its tile padding.

        Inputs with no elements are dropped (as torch does); the rest are TILE, interleaved device tensors of one
        dtype (bfloat16, float32 or int32) and one buffer type, equal in size outside ``dim``.

        Args:
            tensors (List[ttnn.Tensor]): the tensors to concatenate, in order (at most 64 with elements).
            dim (int): the dimension to concatenate along, in [-rank, rank).

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output; must match the spec the op would allocate.

        Returns:
            ttnn.Tensor: the concatenation.

        Raises:
            ValueError: the inputs do not fit together (dtype, rank, sizes outside dim, dim range, sharding).
            UnsupportedAxisValue: an input outside the support contract (dtype, layout, more than 64 inputs,
                different buffer types).
        )doc",
        &ttnn::aten_cat,
        nb::arg("tensors"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_cat
