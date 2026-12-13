# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The pack conversion matrix of ``helpers.pack_conversion_space`` against the C++ it copies.

``is_packer_to_L1_early_conversion_supported`` and ``is_packer_to_L1_late_conversion_supported`` (cpack_common.h) are plain switch
functions over ``DataFormat``. This test cuts them out of the header, compiles them host-side with a stub ``DataFormat`` enum, and checks
every (pack_src, output) pair against ``llk_accepts``, so a change of the matrix on either side fails here and not on a card.
Host-only: needs a C++ compiler, no device.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from helpers.format_config import DataFormat
from helpers.pack_conversion_space import _LOW_NIBBLE, llk_accepts

HEADER = (
    Path(__file__).resolve().parents[3] / "tt_llk_blackhole/common/inc/cpack_common.h"
)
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


def _cpp_matrix(names):
    text = HEADER.read_text()
    body = "\n".join(_cut(text, f) for f in FUNCTIONS)
    body = re.sub(r"__attribute__\(\([^;{]*?\)\)", "", body)
    pairs = [(a, b) for a in names for b in names]
    src = (
        "#include <cstdio>\nenum class DataFormat { "
        + ", ".join(names)
        + " };\n"
        + body
        + "\nint main() {\n"
        + "\n".join(
            f'  std::printf("{a} {b} %d\\n", (int)is_packer_to_L1_conversion_supported(DataFormat::{a}, DataFormat::{b}));'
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
        # configure_pack masks both formats with 0xF before it asks the matrix: llk_accepts applies the same low-nibble fold
        got = llk_accepts(fa, fb)
        masked = (_LOW_NIBBLE.get(fa, fa), _LOW_NIBBLE.get(fb, fb))
        want_masked = cpp_accepts.get((masked[0].name, masked[1].name), want)
        if got != want_masked:
            wrong.append((a, b, got, want_masked))
    assert (
        not wrong
    ), f"{len(wrong)} pairs differ between pack_conversion_space.llk_accepts and cpack_common.h, first: {wrong[:5]}"
