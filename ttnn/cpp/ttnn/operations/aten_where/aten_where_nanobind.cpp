// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "device/aten_where_device_operation_types.hpp"
#include "aten_where.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_where {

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

void bind_aten_where_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_where">(
        mod,
        R"doc(
        torch.where(cond != 0, a, b) over the torch broadcast shape, bit-exact, as one device program.

        Args:
            cond (ttnn.Tensor): the condition; bfloat16, float32 or int32, TILE layout, interleaved.
            a (ttnn.Tensor or bool/int/float): the value where cond is nonzero.
            b (ttnn.Tensor or bool/int/float): the value where cond is zero.

        Keyword Args:
            dtype (str, optional): result dtype, one of "float32", "bfloat16", "int32", "bool" (bool is held in
                bfloat16 as 1.0 / 0.0). Required when a and b are both numbers; default: the tensor operand's.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Default DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: the result, TILE layout, of the broadcast shape.

        Raises:
            ValueError: inputs that do not fit the contract (dtypes, devices, shapes, numbers, sharding).
            UnsupportedAxisValue: inputs outside SUPPORTED (a non-TILE layout, an output larger than every operand).
        )doc",
        &ttnn::aten_where,
        nb::arg("cond"),
        nb::arg("a"),
        nb::arg("b"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_where
