# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The matmul perf kernels time production's block pack: their pack thread calls the compute API's pack_block through pack_api_shim.h, not a copy of llk_pack_block."""

import pathlib
import re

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
