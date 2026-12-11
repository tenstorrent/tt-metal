# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
MxFp4 operands of the Quasar matmul LLK API on the 4-row variant.

``llk_unpack_AB_matmul_init`` and ``llk_math_matmul_init`` switch an MxFp4 operand to the 2x-packed source
format MxFp4_2x_B, which exists on base Quasar (8-row) only. On the 4-row variant (trinity) the MxFp4 operand
stays on the generated table format (Float16_b), as it does for an operand that is Float16_b to begin with.
The LLK tests call the ``_llk_*`` functions directly, so nothing else instantiates this API.

Compile-only. Each case builds a probe translation unit against the metal LLK API headers with the sfpi
compiler, in the include order of a JIT kernel build for the math and the unpack thread, and reads the
emitted instructions back out of the assembly, so it needs no Quasar device and no ttnn. The operand
descriptors the JIT build generates are written here with operands 0 and 1 as MxFp4 (source) / Float16_b
(table), or as plain Float16_b for the reference. The cases are:

* 4-row, MxFp4 vs Float16_b operands: the math init is instruction for instruction the same; the unpack inits
  and the uninit emit the same number of tensix instructions, so no MxFp4_2x_B reconfig is left in.
* 4-row, LLK asserts on: the inits and the uninit with MxFp4 operands carry no assert failure, except a
  transposed MxFp4 operand, which no run has exercised on 4-row and which asserts there.
* base Quasar: the MxFp4 operands still take the 2x path (they do not match the Float16_b reference).
"""

import re
import subprocess
from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_TT_METAL = Path(__file__).resolve().parents[4]
_REPO_ROOT = _TT_METAL.parent
_COMPILER = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-g++"
_QUASAR_LLK = _TT_METAL / "tt-llk/tt_llk_quasar"
_CKERNELS = _TT_METAL / "hw/ckernels/quasar/metal"

# The arch directory that overrides MATH_ROWS, or None for base Quasar (8-row).
_VARIANT_INCLUDE = {"base": None, "trinity": _QUASAR_LLK / "arch" / "trinity"}

_N_OPERANDS = 32

_PROBE_SOURCE = """
#include "ckernel.h"
#include "ckernel_gpr_map.h"
#include "api/debug/assert.h"
#include "internal/debug/fw_debug.h"
using namespace ckernel;
#include "chlkc_descriptors.h"
#if defined(UCK_CHLKC_MATH)
#include "llk_math_matmul_api.h"
extern "C" __attribute__((flatten)) void probe_math() { llk_math_matmul_init<MATH_FIDELITY>(0, 1); }
#else
#include "llk_unpack_AB_matmul_api.h"
extern "C" __attribute__((flatten)) void probe_unpack_nt() { llk_unpack_AB_matmul_init<false>(0, 1, 1, 1, 1); }
extern "C" __attribute__((flatten)) void probe_unpack_t() { llk_unpack_AB_matmul_init<true>(0, 1, 1, 1, 1); }
extern "C" __attribute__((flatten)) void probe_unpack_uninit() { llk_unpack_AB_matmul_uninit(0, 1); }
#endif
"""

_FLAGS = [
    "-mcpu=tt-qsr32-tensix",
    "-std=c++17",
    "-O3",
    "-ftt-nttp",
    "-ftt-constinit",
    "-ftt-consteval",
    "-ftt-no-dyninit",
    "-ffast-math",
    "-fno-finite-math-only",
    "-fsigned-zeros",
    "-fno-associative-math",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-use-cxa-atexit",
    "-fno-extern-tls-init",
    "-ftls-model=local-exec",
    "--param=min-pagesize=0",
]


def _descriptors(src_format: str) -> str:
    """The chlkc_descriptors.h a JIT build writes, for operands 0 and 1 with L1 format ``src_format``.

    The generated unpack_dst_format[] table keeps Float16_b for an MxFp4 operand: it is op-agnostic.
    """

    def fmt(name):
        return f"static_cast<std::uint8_t>(DataFormat::{name})"

    def arr(ctype, name, values):
        return f"{ctype} {name}[{_N_OPERANDS}] = {{{','.join(values)}}};\n"

    src = [fmt(src_format)] * 2 + [fmt("Float16_b")] * (_N_OPERANDS - 2)
    text = (
        '#pragma once\n#include "llk_defs.h"\n'
        "constexpr ckernel::MathFidelity MATH_FIDELITY = ckernel::MathFidelity::HiFi4;\n"
        "constexpr bool APPROX = false;\n"
    )
    text += arr("constexpr std::uint8_t", "unpack_src_format", src)
    text += arr(
        "constexpr std::uint8_t", "unpack_dst_format", [fmt("Float16_b")] * _N_OPERANDS
    )
    for name, value in (
        ("unpack_tile_num_faces", "4"),
        ("unpack_partial_face", "0"),
        ("unpack_tile_face_r_dim", "16"),
        ("unpack_narrow_tile", "0"),
        ("unpack_tile_r_dim", "32"),
        ("unpack_tile_c_dim", "32"),
        ("unpack_num_faces_r_dim", "2"),
        ("unpack_num_faces_c_dim", "2"),
    ):
        text += arr("constexpr std::uint8_t", name, [value] * _N_OPERANDS)
    text += arr("constexpr std::uint16_t", "unpack_tile_size", ["2176"] * _N_OPERANDS)
    text += (
        "constexpr bool DST_ACCUM_MODE = false;\n"
        "#define DST_SYNC_MODE DstSync::SyncHalf\n"
        "constexpr bool UnpackToDestEn = false;\n"
    )
    return text


def _include_dirs(variant: str) -> list:
    dirs = []
    if _VARIANT_INCLUDE[variant] is not None:
        dirs.append(_VARIANT_INCLUDE[variant])
    dirs += [
        _REPO_ROOT,
        _TT_METAL / "hw/inc",
        _TT_METAL / "tt-llk/common",
        _TT_METAL / "hostdevcommon/api",
        _TESTS_ROOT / "sfpi/include",
        _CKERNELS / "common",
        _CKERNELS / "llk_io",
        _CKERNELS / "llk_api",
        _TT_METAL / "hw/inc/internal",
        _TT_METAL / "hw/inc/internal/tt-2xx",
        _TT_METAL / "hw/inc/internal/tt-2xx/quasar",
        _TT_METAL / "hw/inc/internal/tt-2xx/quasar/quasar_defines",
        _TT_METAL / "hw/inc/internal/tt-2xx/quasar/noc",
        _TT_METAL / "hw/inc/internal/tt-2xx/tt-2.0.0/meta",
        _QUASAR_LLK / "common/inc",
        _QUASAR_LLK,
        _QUASAR_LLK / "llk_lib",
    ]
    return dirs


_FUNCTION = re.compile(r"^(probe_\w+):")
_TTINSN = re.compile(r"^\.ttinsn\b")
_LOCAL_LABEL = re.compile(r"\.L\d+")


def _functions(assembly: str) -> dict:
    """Map each ``probe_*`` function to its instruction lines, local labels renumbered to ``.L``."""
    functions, current = {}, None
    for line in assembly.splitlines():
        stripped = line.strip()
        label = _FUNCTION.match(stripped)
        if label:
            current = label.group(1)
            functions[current] = []
            continue
        if stripped.startswith(".size") and current is not None:
            current = None
            continue
        if current is not None and (
            not stripped.startswith(".") or _TTINSN.match(stripped)
        ):
            functions[current].append(_LOCAL_LABEL.sub(".L", stripped))
    return functions


class _Build:
    """The probe functions of one (variant, source format, LLK asserts) build, as instruction lines."""

    def __init__(self, functions):
        self.functions = functions

    def body(self, name):
        return self.functions[name]

    def tensix_words(self, name):
        return [line for line in self.functions[name] if _TTINSN.match(line)]

    def ebreaks(self, name):
        return self.functions[name].count("ebreak")


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    if not (_CKERNELS / "llk_api").is_dir():
        pytest.skip(
            "tt-metal Quasar ckernels are absent; the probe includes those headers"
        )
    if not _COMPILER.exists():
        pytest.skip(f"sfpi compiler not present at {_COMPILER}")

    cache = {}

    def compile_probe(variant: str, src_format: str, asserts: bool) -> _Build:
        key = (variant, src_format, asserts)
        if key in cache:
            return cache[key]
        functions = {}
        for thread, trisc_id in (("MATH", 1), ("UNPACK", 0)):
            tmp = tmp_path_factory.mktemp(
                f"mxfp4_matmul_{variant}_{src_format}_{int(asserts)}_{thread}"
            )
            (tmp / "chlkc_descriptors.h").write_text(_descriptors(src_format))
            source = tmp / "probe.cpp"
            source.write_text(_PROBE_SOURCE)
            assembly = tmp / "probe.s"
            defines = [
                "-DTENSIX_FIRMWARE",
                "-DKERNEL_BUILD",
                "-DARCH_QUASAR",
                "-DNOC_API_V2",
                "-DNUM_DRAM_BANKS=8",
                "-DNUM_L1_BANKS=64",
                "-DPCIE_NOC_X=0",
                "-DPCIE_NOC_Y=0",
                "-DLOCAL_MEM_EN=0",
                "-DPROGRAMMABLE_CORE_TYPE=0",
                f"-DUCK_CHLKC_{thread}",
                f"-DCOMPILE_FOR_TRISC={trisc_id}",
            ]
            if asserts:
                # A failed LLK_ASSERT is an ebreak in the emitted code.
                defines += ["-DENABLE_LLK_ASSERT", "-DENABLE_LLK_ASSERT_ONLY"]
            subprocess.run(
                [
                    str(_COMPILER),
                    *_FLAGS,
                    *defines,
                    *[f"-I{d}" for d in _include_dirs(variant)],
                    f"-I{tmp}",
                    "-S",
                    "-o",
                    str(assembly),
                    str(source),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            functions.update(_functions(assembly.read_text()))
        cache[key] = _Build(functions)
        return cache[key]

    return compile_probe


_ASSERTS = pytest.mark.parametrize(
    "asserts", [False, True], ids=["asserts_off", "asserts_on"]
)
_UNPACK_INITS = ["probe_unpack_nt", "probe_unpack_t"]


@_ASSERTS
def test_trinity_math_init_mxfp4_is_the_table_format_init(build, asserts):
    mxfp4 = build("trinity", "MxFp4", asserts)
    reference = build("trinity", "Float16_b", asserts)
    assert mxfp4.tensix_words(
        "probe_math"
    ), "the math init emitted no tensix instruction"
    assert mxfp4.body("probe_math") == reference.body("probe_math"), (
        "llk_math_matmul_init with MxFp4 operands on the 4-row variant differs from the same init with "
        "Float16_b operands: an MxFp4_2x_B source format is still selected"
    )


@pytest.mark.parametrize("probe", ["probe_unpack_nt", "probe_unpack_uninit"])
@_ASSERTS
def test_trinity_unpack_mxfp4_has_no_2x_reconfig(build, asserts, probe):
    mxfp4 = build("trinity", "MxFp4", asserts)
    reference = build("trinity", "Float16_b", asserts)
    assert mxfp4.tensix_words(probe) == reference.tensix_words(probe), (
        f"{probe} with MxFp4 operands on the 4-row variant emits tensix instructions the Float16_b "
        f"reference does not: an MxFp4_2x_B unpacker reconfig is still emitted"
    )
    assert (
        mxfp4.ebreaks(probe) == 0
    ), f"{probe} with MxFp4 operands asserts on the 4-row variant"


def test_trinity_transposed_unpack_mxfp4_has_no_2x_reconfig(build):
    mxfp4 = build("trinity", "MxFp4", False)
    reference = build("trinity", "Float16_b", False)
    assert mxfp4.tensix_words("probe_unpack_t") == reference.tensix_words(
        "probe_unpack_t"
    )


def test_trinity_uninit_emits_nothing(build):
    for src_format in ("MxFp4", "Float16_b"):
        assert not build("trinity", src_format, False).tensix_words(
            "probe_unpack_uninit"
        )


def test_trinity_math_init_mxfp4_does_not_assert(build):
    assert build("trinity", "MxFp4", True).ebreaks("probe_math") == 0


def test_trinity_transposed_unpack_mxfp4_asserts(build):
    # Nothing has run a transposed MxFp4 matmul on 4-row: the assert stays until a run confirms it.
    assert build("trinity", "MxFp4", True).ebreaks("probe_unpack_t") > 0
    assert build("trinity", "Float16_b", True).ebreaks("probe_unpack_t") == 0


@pytest.mark.parametrize("probe", _UNPACK_INITS + ["probe_unpack_uninit"])
def test_trinity_float16_b_reference_does_not_assert(build, probe):
    # Guards the references above: a Float16_b operand must never trip an assert, or the cases compare nothing.
    assert build("trinity", "Float16_b", True).ebreaks(probe) == 0


def test_base_math_init_mxfp4_stays_on_the_2x_path(build):
    mxfp4 = build("base", "MxFp4", False)
    reference = build("base", "Float16_b", False)
    assert mxfp4.body("probe_math") != reference.body("probe_math")


@pytest.mark.parametrize("probe", _UNPACK_INITS + ["probe_unpack_uninit"])
def test_base_unpack_mxfp4_stays_on_the_2x_path(build, probe):
    mxfp4 = build("base", "MxFp4", False)
    reference = build("base", "Float16_b", False)
    assert len(mxfp4.tensix_words(probe)) > len(reference.tensix_words(probe))
