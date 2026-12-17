# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The matmul perf kernels time production's block pack: their pack thread calls the compute API's pack_block through pack_api_shim.h, not a copy of llk_pack_block."""

import pathlib
import re
import shutil
import subprocess

import pytest

TESTS = pathlib.Path(__file__).resolve().parents[2]

# the argument lists are not compared: a reformat, a renamed template parameter or a new defaulted argument is not a change of what is called
SHIM_CALLS_PRODUCTION = re.compile(
    r"\bllk_pack_block\s*<[^;]*>\s*\(\s*start_tile_index\s*,\s*output\s*\)"
)
KERNEL_CALLS_SHIM = re.compile(r"\bpack_api_shim::pack_block\s*<[^;]*>\s*\(")
# a block pack of the kernel's own, in either spelling (the include of llk_pack_block.h is not a call)
OWN_BLOCK_PACK = re.compile(r"\b_?llk_pack_block\s*[<(]")


def test_matmul_harness_packs_through_production():
    shim = (TESTS / "helpers/include/pack_api_shim.h").read_text()
    assert SHIM_CALLS_PRODUCTION.search(
        shim
    ), "pack_api_shim::pack_block no longer calls llk_pack_block"
    for name in ("matmul_test.cpp",):
        src = (TESTS / "sources" / name).read_text()
        assert '#include "pack_api_shim.h"' in src, name
        assert KERNEL_CALLS_SHIM.search(
            src
        ), f"{name} no longer packs a block through production's pack_block"
        assert not OWN_BLOCK_PACK.search(
            src
        ), f"{name} calls a block pack of its own instead of production's"


@pytest.mark.parametrize(
    "src",
    [
        "pack_api_shim::pack_block<ntiles, acc, kt>(tile, out);",
        "pack_api_shim::pack_block<num_tiles, acc, kt>(tile, out);",
        "pack_api_shim::pack_block<\n    ntiles,\n    acc,\n    kt,\n    new_defaulted_argument>(tile, out);",
        "pack_api_shim::pack_block  <ntiles>  (tile, out);",
    ],
)
def test_guard_tolerates_a_rename_or_reformat(src):
    assert KERNEL_CALLS_SHIM.search(src)
    assert not OWN_BLOCK_PACK.search(src)


@pytest.mark.parametrize(
    "src",
    [
        "_llk_pack_block<ntiles>(tile, out);",
        "llk_pack_block<ntiles>(tile, out);",
        "llk_pack_block (tile, out);",
    ],
)
def test_guard_catches_a_block_pack_of_its_own(src):
    assert OWN_BLOCK_PACK.search(src)


def test_guard_catches_a_kernel_without_the_shim_call():
    assert not KERNEL_CALLS_SHIM.search("pack_api_shim::pack_tile<ntiles>(tile, out);")


HARNESS_FORMS = TESTS / "helpers/include/matmul_harness_forms.h"
LLK_MATMUL_FORMS = TESTS.parent / "tt_llk_blackhole/llk_lib/llk_matmul_forms.h"
# the values of tensix_types.h; the forms headers hold packed cells that name them
FORMS_STUB = """#pragma once
#include <cstdint>
namespace ckernel {
enum class DataFormat : std::uint8_t { Float32 = 0, Float16 = 1, Bfp8 = 2, Bfp4 = 3, Tf32 = 4, Float16_b = 5, Bfp8_b = 6, Bfp4_b = 7, Int32 = 8, Bfp2 = 11, Int8 = 14, Bfp2_b = 15, UInt8 = 30, Invalid = 0xff };
enum class MathFidelity { LoFi = 0, HiFi2 = 2, HiFi3 = 3, HiFi4 = 4 };
enum class DstSync { SyncHalf, SyncFull };
}
"""
# every cell of the grid: block float outputs (dense pages or not) against the formats of the sweeps; counts the forms taken
GRID_CPP = """#include <cstdio>
#include "matmul_harness_forms.h"
using namespace ckernel;
int main()
{
    const MathFidelity fids[]  = {MathFidelity::LoFi, MathFidelity::HiFi2, MathFidelity::HiFi3, MathFidelity::HiFi4};
    const DataFormat ins[]     = {DataFormat::Float16_b, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp4_b, DataFormat::Float16, DataFormat::Bfp8};
    const DataFormat outs[]    = {DataFormat::Bfp8_b, DataFormat::Bfp4_b, DataFormat::Bfp8, DataFormat::Bfp4, DataFormat::Bfp2_b, DataFormat::Bfp2};
    const std::uint32_t thr[]  = {0, 2, 3, 4};
    const std::uint32_t kts[]  = {1, 2, 3, 4, 8, 16};
    const std::uint32_t dims[] = {1, 2, 3, 4, 5, 6, 8};
    const std::uint32_t tile[] = {32, 16};
    long cells = 0, form1 = 0, form2 = 0, dense_hit = 0;
    for (const MathFidelity f : fids) for (const bool half : {false, true}) for (const std::uint32_t t : thr) for (const std::uint32_t kt : kts)
    for (const std::uint32_t rt : dims) for (const std::uint32_t ct : dims) for (const DataFormat a : ins) for (const DataFormat b : ins) for (const DataFormat o : outs)
    for (const std::uint32_t r0 : tile) for (const std::uint32_t c1 : tile) for (const bool dense : {false, true}) for (const bool acc : {false, true})
    {
        const int form = matmul_pack_form_k(f, half, t, kt, rt, ct, a, b, o, r0, c1, dense, acc);
        const int base = matmul_pack_form_base_k(f, half, t, kt, rt, ct, a, b, o, r0, c1, dense, acc);
        cells++;
        form1 += (form == 1) + (base == 1);
        form2 += form == 2;
        dense_hit += dense && matmul_pack_dense_form(f, kt, rt, ct, a, b, o) >= 0;
    }
    for (const matmul_pack_dense_cell& c : matmul_pack_dense_cells)
    {
        form1 += matmul_format_block_float(c.out) && c.form == 1;
    }
    std::printf("%ld %ld %ld %ld\\n", cells, form1, form2, dense_hit);
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_block_float_output_never_takes_the_block_run(tmp_path):
    """The harness never picks form 1 (one program run, which writes wrong data on block float pages) for a Bfp8_b, Bfp4_b, Bfp8, Bfp4, Bfp2_b or Bfp2 output,
    on dense pages (the math only sweep) or not, nor does a dense cell hold it; the closed block (2) and the dense cells' per tile form (0) are the reachable forms.
    """
    (tmp_path / "llk_defs.h").write_text(FORMS_STUB)
    (tmp_path / "llk_matmul_forms.h").write_text(LLK_MATMUL_FORMS.read_text())
    (tmp_path / "matmul_harness_forms.h").write_text(HARNESS_FORMS.read_text())
    (tmp_path / "grid.cpp").write_text(GRID_CPP)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O1",
            "-w",
            f"-I{tmp_path}",
            str(tmp_path / "grid.cpp"),
            "-o",
            str(tmp_path / "grid"),
        ],
        check=True,
    )
    out = subprocess.run(
        [str(tmp_path / "grid")], check=True, capture_output=True, text=True
    ).stdout.split()
    cells, form1, form2, dense_hit = map(int, out)
    # not vacuous: the grid reaches the closed block and the dense cells of Bfp8_b
    assert form2 > 0 and dense_hit > 0, out
    assert form1 == 0, f"{form1} block float cells take the block run (form 1): {out}"
