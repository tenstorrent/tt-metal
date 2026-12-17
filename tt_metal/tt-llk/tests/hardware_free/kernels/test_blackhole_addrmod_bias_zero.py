# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Invariant: no Blackhole code sets a nonzero address mod bias increment.

hal_lib::addr_mod::set_with_bias<..., false> (hal_lib/addr_mod.h) never writes the bias word and so saves a SETC16 per mod. That is
only correct while the bias register of every address mod stays 0, so this test keeps that precondition true. It
fails on any code that could change it: a nonzero bias increment in an addr_mod_t (also across lines or as a member
assignment), a direct write of an ADDR_MOD_BIAS register, a SETC16 of an address mod bias register with anything but a
zero bias, a HAL write of an AddrMod[Bias] field with anything but a literal 0, or a use of addr_mod_bias_t outside the addr mod header. A writer that is needed must keep the bias write on
its own path and extend this test.
"""

import re
from pathlib import Path

import pytest

TT_METAL = Path(__file__).resolve().parents[4]
ROOTS = [TT_METAL / "tt-llk" / "tt_llk_blackhole", TT_METAL / "hw"]
SUFFIXES = {".h", ".hpp", ".cpp", ".cc", ".inc"}
# the hw tree also holds the other architectures, which have their own address mod programs
OTHER_ARCH = ("wormhole", "quasar", "tt-2xx")
# the addr mod header defines the bias fields and set(); the generated register definitions name the registers
ALLOWED = {
    "tt-llk/tt_llk_blackhole/common/inc/ckernel_addrmod.h",
    "hw/inc/internal/tt-1xx/blackhole/cfg_defines.h",
}

NONZERO_BIAS = re.compile(r"\.bias\s*=\s*\{[^}]*\bincr\s*=\s*(?!0\b)[0-9A-Za-z_]+")
BIAS_MEMBER = re.compile(r"\.bias\s*\.\s*incr\s*=(?!=)\s*(?!0\b)[0-9A-Za-z_(]+")
BIAS_REGISTER = re.compile(r"ADDR_MOD_BIAS_SEC\d")
BIAS_TYPE = re.compile(r"\baddr_mod_bias_t\b")
# a bias register write is zero when it stores a literal 0 or the bias word of an addr_mod_t, which the patterns above keep 0
BIAS_SETC16 = re.compile(
    r"\bT?TI?_SETC16\s*\(\s*(?:addr_mod_t::)?addr_mod_bias_reg_addr\b[^;]*?,\s*(?P<value>[^;]*?)\)\s*;"
)
ZERO_BIAS_VALUE = re.compile(r"\s*(?:0|[A-Za-z_][A-Za-z_0-9]*\.bias\.val\(\))\s*")
# The HAL names the bias word cfg::AddrMod[cfg::Bias]; hal_lib::addr_mod::set writes it as a literal 0, in one of two forms:
# cfg::write<..., AddrMod[Bias].field>(section, 0) and cfg::set<AddrMod[Bias].field, section, 0>(). Any other use of the field is a hit.
HAL_BIAS = re.compile(r"\bAddrMod\s*\[\s*(?:\w+\s*::\s*)*Bias\s*\][^;,>]*")
HAL_ZERO_TAIL = re.compile(
    r">\s*\((?:[^;()]|\([^;()]*\))*,\s*0\s*\)\s*;|,\s*\w+\s*,\s*0\s*>"
)


def _code_text(path):
    text = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        path.read_text(errors="replace"),
        flags=re.S,
    )
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _sources():
    for root in ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(TT_METAL).as_posix()
            if (
                path.suffix in SUFFIXES
                and relative not in ALLOWED
                and "build" not in path.parts[len(root.parts) :]
                and not any(arch in relative for arch in OTHER_ARCH)
            ):
                yield path, relative


def _scan(text):
    """(line number, text) of every bias write in the comment-stripped text of one file"""
    found = []
    for pattern in (NONZERO_BIAS, BIAS_MEMBER, BIAS_REGISTER, BIAS_TYPE):
        for match in pattern.finditer(text):
            found.append(match)
    for match in BIAS_SETC16.finditer(text):
        if not ZERO_BIAS_VALUE.fullmatch(match.group("value")):
            found.append(match)
    for match in HAL_BIAS.finditer(text):
        if not HAL_ZERO_TAIL.match(text, match.end()):
            found.append(match)
    return [
        (text.count("\n", 0, match.start()) + 1, " ".join(match.group(0).split()))
        for match in found
    ]


def test_no_nonzero_addr_mod_bias_in_blackhole_code():
    if not any(root.is_dir() for root in ROOTS):
        pytest.skip("no tt_llk_blackhole or hw tree")
    found = []
    for path, relative in _sources():
        for number, line in _scan(_code_text(path)):
            found.append(f"{relative}:{number}: {line}")
    assert not found, (
        "address mod bias is written, so the matmul inits must write it too:\n"
        + "\n".join(found)
    )


@pytest.mark.parametrize(
    "code, hits",
    [
        ("addr_mod_t{.bias = {.incr = 1}}.set(ADDR_MOD_0);", 1),
        ("addr_mod_t{.bias = {\n.incr = 1}}.set(ADDR_MOD_0);", 1),
        ("x.bias.incr = 1;", 1),
        ("x.bias.incr = 0;", 0),
        ("TTI_SETC16(addr_mod_t::addr_mod_bias_reg_addr[ADDR_MOD_6], 5);", 1),
        ("TTI_SETC16(addr_mod_t::addr_mod_bias_reg_addr[ADDR_MOD_6], 0);", 0),
        (
            "TTI_SETC16(addr_mod_t::addr_mod_bias_reg_addr[ADDR_MOD_6], next_tile.bias.val());",
            0,
        ),
        (
            "TT_SETC16(addr_mod_t::addr_mod_bias_reg_addr[ADDR_MOD_6],\n next_tile.fidelity.val());",
            1,
        ),
        (
            "cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Bias].Incr>(hal::to_underlying(S), 0);",
            0,
        ),
        ("cfg::set<cfg::AddrMod[cfg::Bias].Incr, S, 0>(),", 0),
        (
            "cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Bias].Incr>(hal::to_underlying(S), 1);",
            1,
        ),
        ("cfg::set<cfg::AddrMod[cfg::Bias].Incr, S>(bias_incr),", 1),
        ("cfg::set<hal::cfg::AddrMod[hal::cfg::Bias].Clear,\n S, 1>(),", 1),
    ],
)
def test_guard_patterns_catch_bias_writes(code, hits):
    assert len(_scan(code)) == hits
