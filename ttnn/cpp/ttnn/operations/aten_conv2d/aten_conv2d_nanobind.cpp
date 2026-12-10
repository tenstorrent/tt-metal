// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d_nanobind.hpp"

#include <exception>
#include <string>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "device/aten_conv2d_device_operation_types.hpp"
#include "aten_conv2d.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_conv2d {

namespace {

void raise_contract(const char* name, const char* what) {
    const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr(name);
    PyErr_SetString(type.ptr(), what);
}

// A support refusal reaches Python as the ttnn.operations._op_contract exception of the same name, the
// NotImplementedError subclasses the eval harness recognizes as a deliberate refusal. Any other exception
// falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        raise_contract("UnsupportedAxisValue", refusal.what());
    } catch (const SupportRefusal& refusal) {
        raise_contract("SupportRefusal", refusal.what());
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
        A weight prepared by aten_conv2d_prepare_weight for aten_conv2d. Opaque to callers: cache it per weight and
        pass it back unchanged. `shape` is torch's logical weight shape (O, I/G, kh, kw); `tensor` is the op-owned
        device tensor in the core's prepared layout [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32] (None
        once deallocated). It depends only on the weight, its dtype and groups.
        )doc")
        .def_prop_ro("tensor", [](const Conv2dWeight& w) { return w.tensor; })
        .def_prop_ro("out_channels", [](const Conv2dWeight& w) { return w.out_channels; })
        .def_prop_ro("in_channels_per_group", [](const Conv2dWeight& w) { return w.in_channels_per_group; })
        .def_prop_ro(
            "kernel_size", [](const Conv2dWeight& w) { return nb::make_tuple(w.kernel_size[0], w.kernel_size[1]); })
        .def_prop_ro("groups", [](const Conv2dWeight& w) { return w.groups; })
        .def_prop_ro("dtype", [](const Conv2dWeight& w) { return w.dtype; })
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
        -> a Conv2dWeight for aten_conv2d. One device program writes the core's weight layout; valid for every
        aten_conv2d call with this weight and groups.

        Args:
            weight (ttnn.Tensor): TILE, DRAM interleaved, bfloat16 | float32 (the activations' dtype).

        Keyword Args:
            groups (int): convolution groups. Defaults to 1.
            kernel_size (int or (int, int), optional): (kh, kw); required for a 2-D weight.

        Returns:
            Conv2dWeight

        Raises:
            ValueError: a malformed weight / groups / kernel_size.
            UnsupportedAxisValue: a dtype, layout or placement outside the contract, or a kernel too large to stage.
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
        out[n, o, y, x] = bias[o] + sum w[o, c, i, j] * xp[n, g*(I/G) + c, y*s_h + i*d_h, x*s_w + j*d_w].
        One device program per call.

        Args:
            x (ttnn.Tensor): (N, C, H, W), TILE, DRAM interleaved, bfloat16 | float32.
            weight (Conv2dWeight): from aten_conv2d_prepare_weight.
            bias (ttnn.Tensor, optional): [O], TILE, DRAM interleaved, x's dtype.

        Keyword Args:
            stride, padding, dilation (int or (int, int)): padding symmetric per spatial dim. Defaults 1, 0, 1.
            groups (int): must match the prepared weight's. Defaults to 1.
            memory_config (ttnn.MemoryConfig, optional): output placement, DRAM interleaved (the default).
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.
            scratch_tensor (ttnn.Tensor, optional): the caller-held scratch from aten_conv2d_scratch_tensor.
            math_fidelity (ttnn.MathFidelity, optional): the matmul's fidelity. Defaults to HiFi2 for bfloat16,
                HiFi4 for float32. The plan (and the scratch) does not depend on it.

        Returns:
            ttnn.Tensor: (N, O, H_out, W_out), TILE, x's dtype, zeros in its tile padding.

        Raises:
            ValueError: a malformed call (what torch rejects).
            UnsupportedAxisValue: a well-formed call outside SUPPORTED or the DRAM-interleaved placement.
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
        nb::arg("output_tensor") = nb::none(),
        nb::arg("scratch_tensor") = nb::none(),
        nb::arg("math_fidelity") = nb::none());

    ttnn::bind_function<"aten_conv2d_scratch_tensor">(
        mod,
        R"doc(
        The scratch tensor an aten_conv2d call with these arguments uses (DRAM interleaved, TILE, x's dtype). Keep it
        and pass it as scratch_tensor to skip the per-call allocation.
        )doc",
        &ttnn::aten_conv2d_scratch_tensor,
        nb::arg("x"),
        nb::arg("weight"),
        nb::arg("bias") = nb::none(),
        nb::kw_only(),
        nb::arg("stride") = 1,
        nb::arg("padding") = 0,
        nb::arg("dilation") = 1,
        nb::arg("groups") = 1,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"aten_conv2d_nhwc">(
        mod,
        R"doc(
        aten_conv2d's NHWC core on NHWC tensors (ttnn.operations.aten_conv2d.conv2d_nhwc.conv2d_nhwc as a native
        operation): out[n, y, x, o] = bias[o] + sum w[o, c, i, j] * xp[n, y*s_h + i*d_h, x*s_w + j*d_w, g*(C/G) + c],
        one device program per call; a repeated call patches only the buffer addresses of its cached program.

        Args:
            input_tensor (ttnn.Tensor): (N, H, W, C_in), TILE, DRAM interleaved, bfloat16 | float32.
            weight_tensor (ttnn.Tensor): the prepared weight (Conv2dWeight.tensor of aten_conv2d_prepare_weight), the
                input's dtype.
            kernel_size (int or (int, int)): (kh, kw).

        Keyword Args:
            out_channels (int): C_out.
            bias (ttnn.Tensor, optional): the prepared bias (conv2d_nhwc.prepare_conv2d_bias), the weight's dtype.
            stride, dilation (int or (int, int)): Defaults 1.
            padding (int, (int, int) or (top, bottom, left, right)): zero padding. Defaults to 0.
            groups (int): Defaults to 1.
            padding_mode (str): "zeros" only (the Python op has reflect, replicate and circular).
            activation (str, optional): None or "relu" (fused).
            output_dtype (ttnn.DataType, optional), output_layout (ttnn.Layout, optional): the input's.
            memory_config (ttnn.MemoryConfig, optional): output placement, DRAM interleaved (the default).
            math_fidelity (ttnn.MathFidelity, optional): the matmul's fidelity. Defaults to HiFi2 for bfloat16,
                HiFi4 for float32 (aten_conv2d's). The plan does not depend on it.

        Returns:
            ttnn.Tensor: (N, H_out, W_out, C_out), TILE, the input's dtype, DRAM interleaved.

        Raises:
            ValueError: a malformed call (geometry, or a weight / bias prepared for another call site).
            UnsupportedAxisValue: a call outside the native contract (row-major or sharded tensors, block-float or
                mixed dtypes, the other padding modes: the Python op's paths).
            SupportRefusal: no window fits L1.
        )doc",
        &ttnn::aten_conv2d_nhwc,
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("kernel_size"),
        nb::kw_only(),
        nb::arg("out_channels"),
        nb::arg("bias") = nb::none(),
        nb::arg("stride") = 1,
        nb::arg("padding") = 0,
        nb::arg("dilation") = 1,
        nb::arg("groups") = 1,
        nb::arg("padding_mode") = "zeros",
        nb::arg("activation") = nb::none(),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("output_layout") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("math_fidelity") = nb::none());
}

}  // namespace ttnn::operations::aten_conv2d
