# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The skipped live repeat of the constant-output pack reconfigure keeps the reduce-mask assert.

llk_pack_reconfig_data_format_ct (llk_pack_common_api.h) and its test shim copy (tests/helpers/include/pack_api_shim.h) skip the
writers when the live output is already the new one. The assert that pack_reads_per_xy_plane is 1 sits in those writers, so a skipped
repeat reached with the reduce mask left set (the mask writer changes the counter without forgetting the live output) would pass
unnoticed. The skip path therefore asserts it itself. One test per file checks the else branch of the live-output comparison.

Skip in standalone tt-llk checkouts, where the metal headers are absent.
"""

import re
from pathlib import Path

import pytest

# tests/hardware_free/kernels -> hardware_free -> tests -> tt-llk -> tt_metal
_TT_METAL = Path(__file__).resolve().parents[4]
_API = _TT_METAL / "hw" / "ckernels" / "blackhole" / "metal"
_COMMON = _API / "llk_api" / "llk_pack_common_api.h"
_SHIM = Path(__file__).resolve().parents[2] / "helpers" / "include" / "pack_api_shim.h"

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT = re.compile(r"//[^\n]*")
# the live-output comparison, its writer branch, and the else branch that follows it
_SKIP_PATH = re.compile(
    r"pack_live_output\s*!=\s*live\s*\)\s*\{[^{}]*\}\s*else\s*\{(?P<else>[^{}]*)\}"
)

pytestmark = pytest.mark.skipif(
    not _API.exists(), reason="metal headers are absent in a standalone tt-llk"
)


def _stripped(path):
    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", path.read_text()))


def _skip_branch(path):
    match = _SKIP_PATH.search(_stripped(path))
    assert match, f"{path.name}: no else branch on the live-output comparison"
    return "".join(match.group("else").split())


def _asserts_the_mask_is_clear(path):
    branch = _skip_branch(path)
    return "LLK_ASSERT(" in branch and "is_pack_reads_per_xy_plane(1)" in branch


def test_metal_skipped_live_repeat_asserts_the_reduce_mask_is_clear():
    assert _asserts_the_mask_is_clear(_COMMON)


def test_shim_skipped_live_repeat_asserts_the_reduce_mask_is_clear():
    assert _asserts_the_mask_is_clear(_SHIM)
