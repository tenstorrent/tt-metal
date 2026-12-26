# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where the LLK 2.0 tests find their drivers, headers and compilers."""

from __future__ import annotations

from pathlib import Path

LLK2_ROOT = Path(__file__).resolve().parents[2]  # tt-llk/llk2
LLK_ROOT = LLK2_ROOT.parent  # tt-llk
TT_METAL_ROOT = LLK_ROOT.parent  # tt_metal
TESTS_ROOT = LLK2_ROOT / "tests"
INC_COMMON = LLK2_ROOT / "inc" / "common"
INC_ARCH = LLK2_ROOT / "inc" / "blackhole"  # LLK 2.0 is ported to Blackhole only
DEVICE_CXX = LLK_ROOT / "tests" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-g++"


def cpp_source(name: str) -> str:
    """Absolute driver path, so the harness never resolves it from tt-llk/tests/sources/."""
    path = TESTS_ROOT / "sources" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def include_dirs() -> list[str]:
    """inc/common, inc/blackhole and the test helpers (llk1_ref.h, the DataflowBuffer stand-in), for
    TestConfig(include_dirs=...). The llk2 dirs may not exist yet (LLK 1.0-only variants do not need them);
    a missing -I dir is harmless to the compiler."""
    return [
        str(INC_COMMON),
        str(INC_ARCH),
        str(LLK2_ROOT / "kernels"),
        str(TESTS_ROOT / "helpers"),
    ]


def llk2_header_present(*headers: str) -> bool:
    """Whether every named LLK 2.0 header (relative to inc/common, e.g. "compute_api/copy.h") exists."""
    return all((INC_COMMON / h).is_file() for h in headers)


def host_include_flags() -> list[str]:
    """-I flags for a syntax-only device-compiler build of a host test (no TRISC define: Thread::None).

    Mirrors the harness's include roots (helpers/test_config.py setup_compilation_options) so a test TU can
    include Compute API headers, which reach llk-lib, the HAL and ckernel's headers."""
    bh = LLK_ROOT / "tt_llk_blackhole"
    dirs = [
        TESTS_ROOT / "host" / "stubs",
        INC_COMMON,
        INC_ARCH,
        LLK2_ROOT / "kernels",
        TESTS_ROOT / "helpers",
        LLK_ROOT / "tests" / "sfpi" / "include",
        bh / "llk_lib",
        bh / "llk_lib" / "hal",
        bh / "common" / "inc",
        bh / "common" / "inc" / "sfpu",
        LLK_ROOT / "common",
        LLK_ROOT / "tools" / "include",
        TT_METAL_ROOT / "hw" / "inc",
        LLK_ROOT / "tests" / "helpers" / "include",
        TT_METAL_ROOT / "hostdevcommon" / "api",
        TT_METAL_ROOT / "hw" / "inc" / "internal" / "tt-1xx" / "blackhole",
        TT_METAL_ROOT / "hw" / "ckernels" / "blackhole" / "metal" / "llk_api",
    ]
    return [f"-I{d}" for d in dirs]


# The device dialect the harness and tt-metal's JIT build kernels with (R-070).
DEVICE_FLAGS = [
    "-std=c++17",
    "-mcpu=tt-bh-tensix",
    "-ftt-nttp",
    "-ftt-constinit",
    "-ftt-consteval",
    "-ftt-no-dyninit",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-DTENSIX_FIRMWARE",
    "-DARCH_BLACKHOLE",
]
