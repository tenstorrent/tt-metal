// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::copy {

namespace {

void bind_global_typecast(nb::module_& mod) {
    const char* doc = R"doc(
        Performs typecast on elements of a tensor on the host or device to the desired dtype.
        Optionally changes the layout and the memory configuration in the same call.

        Args:
            input_tensor (ttnn.Tensor): input tensor to be typecast (can be on the host or device).
            dtype (ttnn.DataType): data type to cast the tensor elements to.

        Keyword Args:
            memory_config (Optional[ttnn.MemoryConfig]): Memory configuration of the output. Defaults to the input memory configuration. May differ from it (interleaved, sharded, DRAM, L1). Ignored for host tensors and when output_tensor is given.
            output_tensor (Optional[ttnn.Tensor]): Preallocated tensor to store the output.
            sub_core_grids (Optional[ttnn.CoreRangeSet]): Cores to run the operation on.
            output_layout (Optional[ttnn.Layout]): Layout of the output. Defaults to the input layout. A preallocated output_tensor must have this layout.
            runtime_rows (bool, optional): for a non-empty, unpadded interleaved ROW_MAJOR device tensor with an interleaved ROW_MAJOR output and without sub_core_grids or a preallocated output, one program serves every row count of the same row width and rank from one row per core up, and a cache hit rewrites its per-core runtime args. When memory_config changes the row-major page width, to or from a width or block sharded layout whose shards hold part of a row, the typecast goes through an interleaved DRAM tensor in separate steps, and the flag applies to the typecast step when that step's own input and output meet these conditions. A preallocated output then blocks it only where the typecast writes that output itself, not a DRAM tensor resharded into it. Has no effect on other tensors. Defaults to `False`.

        Returns:
            ttnn.Tensor: The tensor with the given data type, layout and memory configuration.

        Note:
            This operations supports tensors according to the following data types and layout:

            .. list-table:: input_tensor
                :header-rows: 1

                * - dtype
                    - layout
                * - BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, UINT32, INT32, UINT16, UINT8, INT8
                    - TILE
                * - BFLOAT16, FLOAT32, UINT32, INT32, UINT16, UINT8, INT8
                    - ROW_MAJOR

            Memory Support:
                - Interleaved: DRAM and L1
                - Height, Width, and Block Sharded: DRAM and L1

            Limitations:
                -  ND Sharded tensors are not supported.
                -  Narrowing to UINT8 or INT8 truncates towards zero and wraps modulo 256; it does not saturate.
                -  Widening from INT8 sign-extends to INT32 and UINT32, but clamps negatives to 0 for UINT16.
                -  If preallocated output tensor is used, it must match the input tensor's shape and the output layout (output_layout, or the input layout when not given).
                -  BFLOAT8_B and BFLOAT4_B outputs require TILE output layout.
                -  With a layout change, sub_core_grids is supported only when the op runs in one pass (32x32 tiles, full-row row-major pages, aligned block width); otherwise it raises.
                -  MX formats (``ttnn.MX_DTYPES``) exist in TILE layout only. An MX tensor can be cast to or from
                   BFLOAT16, FLOAT32 or another MX format; casts between an MX format and an integer or fp8 type
                   are rejected (cast through BFLOAT16 first).
        )doc";

    ttnn::bind_function<"typecast">(
        mod,
        doc,
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const DataType&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                const std::optional<CoreRangeSet>&,
                const std::optional<Layout>&,
                bool>(&ttnn::typecast),
            nb::arg("input_tensor"),
            nb::arg("dtype"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("output_layout") = nb::none(),
            nb::arg("runtime_rows") = false),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const DataType&,
                const DataType&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                const std::optional<CoreRangeSet>&,
                const std::optional<Layout>&,
                bool>(&ttnn::typecast),
            nb::arg("input_tensor"),
            nb::arg("input_dtype"),
            nb::arg("output_dtype"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("output_layout") = nb::none(),
            nb::arg("runtime_rows") = false));
}

}  // namespace

void py_module(nb::module_& mod) { bind_global_typecast(mod); }

}  // namespace ttnn::operations::copy
