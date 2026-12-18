# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The pack conversion matrix of ``helpers.pack_conversion_space`` against the C++ it copies.

``is_packer_to_L1_early_conversion_supported`` and ``is_packer_to_L1_late_conversion_supported`` (cpack_common.h) are plain switch
functions over ``DataFormat``. This test cuts them out of the header, compiles them host-side with a stub ``DataFormat`` enum that carries the encodings of ``tensix_types.h``, and checks
every (pack_src, output) pair against ``llk_accepts``, so a change of the matrix on either side fails here and not on a card.
The stub applies the ``& 0xF`` of ``configure_pack`` itself; ``llk_accepts`` is compared as it is, with no fold applied by the test.
Host-only: needs a C++ compiler, no device.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from helpers.format_config import DataFormat
from helpers.pack_conversion_space import llk_accepts

HEADER = (
    Path(__file__).resolve().parents[3] / "tt_llk_blackhole/common/inc/cpack_common.h"
)
TENSIX_TYPES = (
    Path(__file__).resolve().parents[3]
    / ".."
    / "hw/inc/internal/tt-1xx/blackhole/tensix_types.h"
).resolve()
FUNCTIONS = [
    "is_packer_fp32_late_column_output",
    "is_packer_combined_late_column_output",
    "is_packer_to_L1_early_conversion_supported",
    "is_packer_to_L1_late_conversion_supported",
    "is_packer_to_L1_conversion_supported",
]


def _cut(text: str, name: str) -> str:
    m = re.search(
        r"(?:__attribute__\(\([^;{]*?\)\)\s*)?bool\s+" + name + r"\s*\(", text
    )
    assert m, f"{name} not found in cpack_common.h"
    i = text.index("{", m.end())
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return "bool " + text[m.start() : j + 1].split("bool ", 1)[1]
    raise AssertionError(name)


def _encodings():
    """name -> encoding of every enumerator of ``enum class DataFormat`` in tensix_types.h."""
    text = TENSIX_TYPES.read_text()
    block = re.search(r"enum class DataFormat\b[^{]*\{(.*?)\};", text, re.S).group(1)
    block = re.sub(r"//[^\n]*", "", block)
    return {
        m.group(1): int(m.group(2), 0)
        for m in re.finditer(r"(\w+)\s*=\s*(0[xX][0-9a-fA-F]+|\d+)", block)
    }


def _cpp_matrix(names):
    codes = _encodings()
    text = HEADER.read_text()
    body = "\n".join(_cut(text, f) for f in FUNCTIONS)
    body = re.sub(r"__attribute__\(\([^;{]*?\)\)", "", body)
    pairs = [(a, b) for a in names for b in names]
    src = (
        "#include <cstdio>\n#include <cstdint>\nenum class DataFormat : std::uint8_t { "
        + ", ".join(f"{n} = {codes[n]}" for n in names)
        + " };\n"
        + body
        + "\nstatic DataFormat fold(DataFormat f) { return static_cast<DataFormat>(static_cast<unsigned>(f) & 0xF); }\n"
        + "\nint main() {\n"
        + "\n".join(
            f'  std::printf("{a} {b} %d\\n", (int)is_packer_to_L1_conversion_supported(fold(DataFormat::{a}), fold(DataFormat::{b})));'
            for a, b in pairs
        )
        + "\n  return 0;\n}\n"
    )
    return src


@pytest.fixture(scope="module")
def cpp_accepts(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    if not HEADER.exists():
        pytest.skip("cpack_common.h is not in this source tree")
    names = sorted(
        {m.group(1) for m in re.finditer(r"DataFormat::(\w+)", HEADER.read_text())}
        & {f.name for f in DataFormat}
        & set(_encodings())
    )
    d = tmp_path_factory.mktemp("conv")
    (d / "m.cpp").write_text(_cpp_matrix(names))
    subprocess.run(
        [cxx, "-std=c++17", "-O0", str(d / "m.cpp"), "-o", str(d / "m")], check=True
    )
    out = subprocess.run(
        [str(d / "m")], check=True, capture_output=True, text=True
    ).stdout
    return {
        tuple(line.split()[:2]): line.split()[2] == "1" for line in out.splitlines()
    }


def test_llk_accepts_equals_the_cpp_matrix(cpp_accepts):
    wrong = []
    for (a, b), want in cpp_accepts.items():
        fa, fb = DataFormat[a], DataFormat[b]
        got = llk_accepts(fa, fb)
        if got != want:
            wrong.append((a, b, got, want))
    assert (
        not wrong
    ), f"{len(wrong)} pairs differ between pack_conversion_space.llk_accepts and cpack_common.h, first: {wrong[:5]}"
