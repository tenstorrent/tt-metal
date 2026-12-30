# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Blackhole ``_llk_pack_reduce_mask_config_`` accepts ``PackMode::Untilize`` only for
``REDUCE_ROW``. ``_llk_pack_untilize_`` closes every output row with Last, and the
packer's row table is indexed from the start of the current tile, so each row starts
again at the first table entry: a column or scalar mask cannot keep row 0 apart and
would pass every row. Those instantiations must fail to compile instead.

Compile-only (``-fsyntax-only`` with the sfpi compiler against the Blackhole headers),
so it needs no device.
"""

import subprocess
from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_TT_METAL = Path(__file__).resolve().parents[4]
_COMPILER = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-g++"
_BLACKHOLE_LLK = _TT_METAL / "tt-llk/tt_llk_blackhole"

_DIAGNOSTIC = (
    "Reduce masks support PackMode::Default, and PackMode::Untilize for REDUCE_ROW only"
)

if not (_TT_METAL / "hw" / "inc").is_dir():
    pytest.skip(
        "tt-metal hw/inc is absent; the probe includes those headers",
        allow_module_level=True,
    )
if not _COMPILER.exists():
    pytest.skip(f"sfpi compiler not present at {_COMPILER}", allow_module_level=True)


def _compile(tmp_path: Path, dim: str, pack_mode: str) -> subprocess.CompletedProcess:
    source = tmp_path / "probe.cpp"
    source.write_text(
        '#include "llk_pack_common.h"\n'
        "using namespace ckernel;\n"
        f"void probe() {{ _llk_pack_reduce_mask_config_<ReduceDim::{dim}, PackMode::{pack_mode}>(); }}\n"
    )
    return subprocess.run(
        [
            str(_COMPILER),
            "-mcpu=tt-bh-tensix",
            "-std=c++17",
            "-ftt-nttp",
            "-ftt-constinit",
            "-ftt-consteval",
            "-fsyntax-only",
            "-DTENSIX_FIRMWARE",
            "-DENV_LLK_INFRA",
            "-DKERNEL_BUILD",
            "-DARCH_BLACKHOLE",
            "-DCOMPILE_FOR_TRISC=2",
            "-DLLK_TRISC_PACK",
            f"-I{_TESTS_ROOT / 'sfpi/include'}",
            f"-I{_BLACKHOLE_LLK / 'llk_lib'}",
            f"-I{_BLACKHOLE_LLK / 'common/inc'}",
            f"-I{_BLACKHOLE_LLK / 'common/inc/sfpu'}",
            f"-I{_TT_METAL / 'tt-llk/common'}",
            f"-I{_TT_METAL / 'hw/inc'}",
            f"-I{_TT_METAL / 'hw/inc/internal/tt-1xx/blackhole'}",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize(
    "dim, pack_mode",
    [
        ("REDUCE_ROW", "Default"),
        ("REDUCE_COL", "Default"),
        ("REDUCE_SCALAR", "Default"),
        ("REDUCE_ROW", "Untilize"),
    ],
)
def test_supported_reduce_mask_compiles(tmp_path, dim, pack_mode):
    result = _compile(tmp_path, dim, pack_mode)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "dim, pack_mode",
    [
        ("REDUCE_COL", "Untilize"),
        ("REDUCE_SCALAR", "Untilize"),
        ("REDUCE_ROW", "Tilize"),
    ],
)
def test_unsupported_reduce_mask_is_rejected(tmp_path, dim, pack_mode):
    result = _compile(tmp_path, dim, pack_mode)
    assert (
        result.returncode != 0
    ), f"<{dim}, PackMode::{pack_mode}> compiled; the static_assert must reject it"
    assert _DIAGNOSTIC in result.stderr, result.stderr
