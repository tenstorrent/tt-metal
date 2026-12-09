// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <string_view>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_unary_device_operation_types.hpp"

namespace ttnn::operations::aten_unary {

// "neg" -> AtenUnaryOp::NEG, ...; std::nullopt for a name outside OPS (the entry raises ValueError).
std::optional<AtenUnaryOp> parse_aten_unary_op(std::string_view name);
// The Python op name ("gelu_tanh").
std::string_view aten_unary_op_name(AtenUnaryOp op);
// INT32_OPS: neg, abs, relu, square.
bool aten_unary_op_supports_int32(AtenUnaryOp op);
// "ATEN_UNARY_OP_<NAME>" (op_define).
std::string aten_unary_op_define(AtenUnaryOp op);

// One program for every branch (tile_aligned / edge_tile_stream, tile / half / quarter units).
//   create_descriptor          cache miss: solve_plan, CBs, kernels, every argument.
//   override_runtime_arguments cache hit: x's and y's addresses only (reader common SRC_ADDR, writer common
//                              DST_ADDR, reader per-core DST_ADDR on every core with args); the key pins the rest.
struct AtenUnaryProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenUnaryParams& attrs, const AtenUnaryInputs& tensor_args, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenUnaryParams& attrs,
        const AtenUnaryInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_unary
