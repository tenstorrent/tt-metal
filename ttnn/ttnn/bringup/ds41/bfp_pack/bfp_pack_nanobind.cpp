// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "bfp_pack.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace nb = nanobind;

namespace ttnn::operations::bringup::ds41::bfp_pack {

void bind_bfp_pack_operation(nb::module_& mod) {
    ttnn::bind_function<"ckv_bfp4", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        bf16 TILE rows [.., n, 512] -> 320-byte bfloat4_b (or 576-byte bfloat8_b) row records written into a row table
        at row0, rounded to nearest even like tt-metal's host packer (an SFPU round before the pack), plus optionally
        the same rounded values as bf16 TILE. On a mesh, the same program on every chip. Native C++ (DS.4; was a
        Python ProgramDescriptor program): one cached program a structure, row0 and the addresses runtime args.

        Args:
            ckv (ttnn.Tensor): [1, 1, n, 512] bf16 TILE (with prefix: n + m rows a multiple of 32).
            rows (ttnn.Tensor): [1, 1, R, 320 | 576] uint8 ROW_MAJOR (blocks: [1, 1, R / 32, BLOCK_BYTES]), in place.
            row0 (int): the first record row.

        Keyword Args:
            rounded (bool): also return the rounded values as a new bf16 TILE tensor (else None). Not with prefix.
            dtype (ttnn.DataType): bfloat4_b (default) or bfloat8_b.
            blocks (bool): bfloat8_b window blocks, 32 rows a page (row0 % 32 == 0).
            memory_config (ttnn.MemoryConfig): the rounded output's (default DRAM).
            prefix (ttnn.Tensor): bf16 TILE [1, 1, m, 512] whose rows go first ([prefix | ckv] at row0).
            compact (bool): the cores as merged rectangles, every split from common args.
            max_grid (ttnn.CoreCoord): the cores from the rectangle (0, 0) .. max_grid - 1 (default the whole grid).
        )doc",
        &ttnn::bringup::ds41::ckv_bfp4,
        nb::arg("ckv"),
        nb::arg("rows"),
        nb::arg("row0") = 0,
        nb::kw_only(),
        nb::arg("rounded") = false,
        nb::arg("dtype") = nb::none(),
        nb::arg("blocks") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("prefix") = nb::none(),
        nb::arg("compact") = false,
        nb::arg("max_grid") = nb::none());

    ttnn::bind_function<"bfp_round", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        x bf16 TILE (any rank, its tiles in order) -> its values rounded to nearest even onto the dtype grid
        (bfloat4_b default, or bfloat8_b), as a new TILE tensor of x's shape, or written in place into ``out`` (TILE,
        dtype, x's width) at row ``row0`` (a multiple of 32) of its flattened rows; returns that tensor. Native C++
        (DS.4; was a Python ProgramDescriptor program).

        Args:
            x (ttnn.Tensor): bf16 TILE.
            dtype (ttnn.DataType, optional): bfloat4_b / bfloat8_b (default: out's, else bfloat4_b).

        Keyword Args:
            out (ttnn.Tensor): written in place at row0.
            row0 (int): a multiple of 32 (with out).
            memory_config (ttnn.MemoryConfig): the new output's (default DRAM).
            compact (bool), max_grid (ttnn.CoreCoord): as ckv_bfp4's.
        )doc",
        &ttnn::bringup::ds41::bfp_round,
        nb::arg("x"),
        nb::arg("dtype") = nb::none(),
        nb::kw_only(),
        nb::arg("out") = nb::none(),
        nb::arg("row0") = 0,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compact") = false,
        nb::arg("max_grid") = nb::none());
}

}  // namespace ttnn::operations::bringup::ds41::bfp_pack
