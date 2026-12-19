// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "activation.hpp"

#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <fmt/ranges.h>

#include "export_enum.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

// NOLINTBEGIN(bugprone-unused-raii)

namespace ttnn::activation {

void py_module_types(nb::module_& mod) {
    using namespace ttnn::operations::unary;
    export_enum<UnaryOpType>(mod, "UnaryOpType");

    // Python's UnaryWithParam is the int-capable EltwiseUnaryWithParam; float-only ops (matmul, conv) take the float
    // class, which it converts to. The tracer and sweeps match on the type name "UnaryWithParam".
    nb::class_<UnaryWithParam>(
        mod,
        "FloatUnaryWithParam",
        "An activation with float parameters, taken by float-only ops such as matmul and conv2d. Build it as "
        "ttnn.UnaryWithParam; integer parameters are converted to float.");
    nb::class_<EltwiseUnaryWithParam>(
        mod,
        "UnaryWithParam",
        "A unary op type with its parameters. A Python int in int32 range is stored as int32, one in "
        "[2^31, 2^32 - 1] as uint32, and any other value as float, so integer parameters reach INT32 and UINT32 "
        "kernels exactly.");
    mod.attr("EltwiseUnaryWithParam") = mod.attr("UnaryWithParam");
}

void py_module(nb::module_& mod) {
    using namespace ttnn::operations::unary;

    auto unary_with_param = static_cast<nb::class_<UnaryWithParam>>(mod.attr("FloatUnaryWithParam"));
    unary_with_param.def(nb::init<UnaryOpType>())
        .def(nb::init<UnaryOpType, float>())
        .def(nb::init<UnaryOpType, float, float>())
        .def(
            "__init__",
            [](UnaryWithParam* t, std::pair<UnaryOpType, float> arg) { new (t) UnaryWithParam{arg.first, arg.second}; })
        .def(
            "__init__",
            [](UnaryWithParam* t, std::pair<UnaryOpType, int> arg) {
                new (t) UnaryWithParam{arg.first, static_cast<float>(arg.second)};
            })
        .def(
            "__init__",
            [](UnaryWithParam* t, std::pair<UnaryOpType, bool> arg) {
                new (t) UnaryWithParam{arg.first, static_cast<float>(arg.second)};
            })
        .def(
            "__init__",
            [](UnaryWithParam* t, const EltwiseUnaryWithParam& param) {
                std::visit(
                    [&](auto params) {
                        std::vector<float> as_float;
                        as_float.reserve(params.size());
                        for (const auto value : params) {
                            as_float.push_back(static_cast<float>(value));
                        }
                        new (t) UnaryWithParam{param.type(), as_float};
                    },
                    param.get_params());
            })
        .def_ro("op_type", &UnaryWithParam::op_type)
        // Python comparison goldens read fused activation parameters from this vector.
        // Register nanobind's vector caster so parameterized POWER goldens remain accessible.
        .def_ro("params", &UnaryWithParam::params)
        .def(nb::init_implicit<UnaryOpType>())
        .def("__repr__", [](const UnaryWithParam& param) {
            if (param.params.empty()) {
                return fmt::format("UnaryWithParam(op_type={})", param.op_type);
            }
            return fmt::format("UnaryWithParam(op_type={}, params=[{}])", param.op_type, fmt::join(param.params, ", "));
        });

    // Allow implicit construction of UnaryWithParam object without user explicitly creating it
    // Can take in just the op type, or sequence container of op type and param value
    nb::implicitly_convertible<UnaryOpType, UnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, float>, UnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, int>, UnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, bool>, UnaryWithParam>();

    mod.def("string_to_unary_with_param", &utils::string_to_unary_with_param);

    auto eltwise_unary_with_param = static_cast<nb::class_<EltwiseUnaryWithParam>>(mod.attr("UnaryWithParam"));
    eltwise_unary_with_param.def(nb::init<UnaryOpType>())
        .def(nb::init<UnaryOpType, float>())
        .def(nb::init<UnaryOpType, float, float>())
        .def(nb::init<UnaryOpType, int32_t>())
        .def(nb::init<UnaryOpType, int32_t, int32_t>())
        .def(nb::init<UnaryOpType, uint32_t>())
        .def(nb::init<UnaryOpType, uint32_t, uint32_t>())
        .def(nb::init<const EltwiseUnaryWithParam&>())
        .def(nb::init<UnaryWithParam>())
        .def(
            "__init__",
            [](EltwiseUnaryWithParam* t, std::pair<UnaryOpType, float> arg) {
                new (t) EltwiseUnaryWithParam{arg.first, arg.second};
            })
        .def(
            "__init__",
            [](EltwiseUnaryWithParam* t, std::pair<UnaryOpType, int32_t> arg) {
                new (t) EltwiseUnaryWithParam{arg.first, arg.second};
            })
        .def(
            "__init__",
            [](EltwiseUnaryWithParam* t, std::pair<UnaryOpType, uint32_t> arg) {
                new (t) EltwiseUnaryWithParam{arg.first, arg.second};
            })
        .def_prop_ro("op_type", &EltwiseUnaryWithParam::type)
        .def_prop_ro(
            "params",
            [](const EltwiseUnaryWithParam& param) {
                return std::visit(
                    [](auto params) { return nb::cast(std::vector(params.begin(), params.end())); },
                    param.get_params());
            })
        .def("__repr__", [](const EltwiseUnaryWithParam& param) {
            return std::visit(
                [&](auto params) {
                    if (params.empty()) {
                        return fmt::format("UnaryWithParam(op_type={})", param.type());
                    }
                    return fmt::format(
                        "UnaryWithParam(op_type={}, params=[{}])", param.type(), fmt::join(params, ", "));
                },
                param.get_params());
        });

    // Allow implicit construction of EltwiseUnaryWithParam object without user explicitly creating it
    // Can take in just the op type, or sequence container of op type and param value
    nb::implicitly_convertible<UnaryOpType, EltwiseUnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, float>, EltwiseUnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, int32_t>, EltwiseUnaryWithParam>();
    nb::implicitly_convertible<std::pair<UnaryOpType, uint32_t>, EltwiseUnaryWithParam>();
    nb::implicitly_convertible<UnaryWithParam, EltwiseUnaryWithParam>();
    nb::implicitly_convertible<EltwiseUnaryWithParam, UnaryWithParam>();
}

// NOLINTEND(bugprone-unused-raii)

}  // namespace ttnn::activation
