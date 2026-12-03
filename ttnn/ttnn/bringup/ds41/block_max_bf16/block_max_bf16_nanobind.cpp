// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "block_max_bf16_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "block_max_bf16.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::bringup::ds41::block_max_bf16 {

// The op refuses only through TT_FATAL (raised as RuntimeError), so there is no support-refusal translator.
void bind_block_max_bf16_operation(nb::module_& mod) {
    ttnn::bind_function<"block_max_bf16", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        Block maxima to bf16, for the exact block pre-selected top-k (deepseek_v41_flash_d_p PB.BM).

        Strip-major (``strip_major=True``, required, PB.FBM): block_max [.., S NB / 8, 256] bfloat16 ROW_MAJOR, strip-major in
        512-byte pages of 8 blocks -> ``output_tensor`` [.., 32 S, NB] bfloat16 ROW_MAJOR (required: it gives S and
        NB; a transpose of each strip, exact), the first ``n`` blocks (rounded up to 8).

        Args:
            block_max (ttnn.Tensor): the input, DRAM interleaved ROW_MAJOR.

        Keyword Args:
            n (int, optional): output columns / blocks, a runtime value (one program for every n).
            n_tensor (ttnn.Tensor, optional): [1] uint32 ROW_MAJOR DRAM tensor holding n, read on the device.
                Exactly one of n / n_tensor.
            output_tensor (ttnn.Tensor, optional): preallocated output (required with strip_major).
            memory_config (ttnn.MemoryConfig, optional): output placement; defaults to DRAM interleaved.
            max_grid (ttnn.CoreCoord or tuple[int, int], optional): cap on the worker grid (x, y); defaults to the
                whole grid.
            strip_major (bool): must be True (the reduce, ``strip_major=False`` with ``factor``, was removed by
                deepseek_v41_flash_d_p CU.2). Defaults to False for the callers' keyword.

        Returns:
            ttnn.Tensor: the output (``output_tensor`` when given).

        Raises:
            RuntimeError: an input outside the operation's contract.
        )doc",
        &ttnn::bringup::ds41::block_max_bf16,
        nb::arg("block_max"),
        nb::kw_only(),
        nb::arg("n") = nb::none(),
        nb::arg("n_tensor") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("max_grid") = nb::none(),
        nb::arg("strip_major") = false);
}

}  // namespace ttnn::operations::bringup::ds41::block_max_bf16
