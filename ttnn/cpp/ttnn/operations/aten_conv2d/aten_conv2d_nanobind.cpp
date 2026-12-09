// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d_nanobind.hpp"

#include <exception>
#include <string>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "device/aten_conv2d_device_operation_types.hpp"
#include "aten_conv2d.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_conv2d {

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

nb::tuple weight_shape(const Conv2dWeight& w) {
    return nb::make_tuple(w.out_channels, w.in_channels_per_group, w.kernel_size[0], w.kernel_size[1]);
}

void bind_conv2d_weight(nb::module_& mod) {
    nb::class_<Conv2dWeight>(
        mod,
        "Conv2dWeight",
        R"doc(
        A weight prepared by aten_conv2d_prepare_weight for aten_conv2d. Opaque to callers: torch-tt caches it per
        weight and passes it back unchanged. `shape` is torch's logical weight shape (O, I/G, kh, kw); `tensor` is the
        op-owned device tensor in the core's prepared layout [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32]
        (None once deallocated). It depends only on the weight, its dtype and groups.
        )doc")
        .def_rw("tensor", &Conv2dWeight::tensor)
        .def_ro("out_channels", &Conv2dWeight::out_channels)
        .def_ro("in_channels_per_group", &Conv2dWeight::in_channels_per_group)
        .def_prop_ro(
            "kernel_size", [](const Conv2dWeight& w) { return nb::make_tuple(w.kernel_size[0], w.kernel_size[1]); })
        .def_ro("groups", &Conv2dWeight::groups)
        .def_ro("dtype", &Conv2dWeight::dtype)
        .def_prop_ro("shape", &weight_shape)
        .def(
            "deallocate",
            [](Conv2dWeight& w) {
                if (w.tensor.has_value()) {
                    w.tensor->deallocate(/*force=*/true);
                    w.tensor.reset();
                }
            },
            "Free the op-owned device tensor (the caller's source weight is never touched).")
        .def("__repr__", [](const Conv2dWeight& w) {
            const std::string shape = nb::cast<std::string>(nb::repr(weight_shape(w)));
            const std::string dtype = nb::cast<std::string>(nb::str(nb::cast(w.dtype)));
            return fmt::format(
                "Conv2dWeight(shape={}, groups={}, dtype={}, prepared={})",
                shape,
                w.groups,
                dtype,
                w.tensor.has_value() ? "True" : "False");
        });
}

}  // namespace

void bind_aten_conv2d_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    bind_conv2d_weight(mod);

    ttnn::bind_function<"aten_conv2d_prepare_weight">(
        mod,
        R"doc(
        torch's weight [O, I/G, kh, kw] (4-D) or its row-major storage [O, I/G*kh*kw] (2-D, with kernel_size=(kh, kw))
        -> a Conv2dWeight for aten_conv2d. One device program writes the core's banded, tap-strided weight layout; the
        result is valid for every aten_conv2d call with this weight and groups.

        Args:
            weight (ttnn.Tensor): TILE, DRAM interleaved, bfloat16 or float32 (the activations' dtype).

        Keyword Args:
            groups (int): convolution groups. Defaults to 1.
            kernel_size (int or (int, int), optional): required for a 2-D weight; checked against a 4-D one.

        Returns:
            Conv2dWeight

        Raises:
            ValueError: a malformed weight / groups / kernel_size.
            UnsupportedAxisValue: a dtype or placement outside the support contract, or staging that cannot fit L1.
        )doc",
        &ttnn::aten_conv2d_prepare_weight,
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("groups") = 1,
        nb::arg("kernel_size") = nb::none());

    ttnn::bind_function<"aten_conv2d">(
        mod,
        R"doc(
        torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups) on the device, NCHW in and out:

            out[n, o, y, x] = bias[o] + sum_{c, i, j} w[o, c, i, j] * xp[n, g*(I/G) + c, y*s_h + i*d_h, x*s_w + j*d_w]

        with xp = x zero-padded symmetrically. bfloat16: float32 sums (HiFi2); float32: float32 accumulation.
        One device program per call.

        Args:
            x (ttnn.Tensor): (N, C, H, W), TILE, DRAM interleaved, bfloat16 or float32.
            weight (Conv2dWeight): from aten_conv2d_prepare_weight.
            bias (ttnn.Tensor, optional): [O], TILE, DRAM interleaved, x's dtype.

        Keyword Args:
            stride (int or (int, int)): Defaults to 1.
            padding (int or (int, int)): symmetric per spatial dim. Defaults to 0.
            dilation (int or (int, int)): Defaults to 1.
            groups (int): Defaults to 1.
            memory_config (ttnn.MemoryConfig, optional): output placement, DRAM interleaved (the default).
            output_tensor (ttnn.Tensor, optional): preallocated output; must match the spec the op would allocate.

        Returns:
            ttnn.Tensor: (N, O, H_out, W_out), TILE, x's dtype, zeros in its tile padding.

        Raises:
            ValueError: a malformed call (what torch rejects).
            UnsupportedAxisValue: a well-formed call outside the support contract.
            SupportRefusal: no window fits L1.
        )doc",
        &ttnn::aten_conv2d,
        nb::arg("x"),
        nb::arg("weight"),
        nb::arg("bias") = nb::none(),
        nb::kw_only(),
        nb::arg("stride") = 1,
        nb::arg("padding") = 0,
        nb::arg("dilation") = 1,
        nb::arg("groups") = 1,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_conv2d
