// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_strided_copy_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "device/aten_strided_copy_device_operation_types.hpp"
#include "aten_strided_copy.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_strided_copy {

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

void bind_aten_strided_copy_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_strided_copy">(
        mod,
        R"doc(
        Materializes a strided view of a TILE storage as a new contiguous TILE tensor:
        torch.as_strided(flat(src), size, stride, storage_offset).contiguous(), on device, bit for bit,
        with zeros in the output's tile padding.

            out[i_0, ..., i_{n-1}] = flat(src)[storage_offset + sum_k i_k * stride[k]]

        Args:
            src (ttnn.Tensor): interleaved TILE tensor (32x32 tiles), bfloat16, float32 or int32.
            size (List[int]): output shape, rank 1..8, every entry >= 1.
            stride (List[int]): element strides into flat(src), >= 0, one per size entry.
            storage_offset (int): element offset into flat(src), >= 0. Defaults to 0.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: the contiguous TILE tensor of shape `size` and src's dtype.

        Raises:
            ValueError: a malformed view (length mismatch, rank, sizes, negative strides or offset, out of storage)
                or a sharded src / memory_config.
            UnsupportedAxisValue: a dtype, layout or tile shape outside the support contract.
        )doc",
        &ttnn::aten_strided_copy,
        nb::arg("src"),
        nb::arg("size"),
        nb::arg("stride"),
        nb::arg("storage_offset") = 0,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_strided_copy
