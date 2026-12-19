# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Hardware free: the friend-injection marks of cpack_common.h (llk_pack_shape_tag/set, llk_pack_out_tag/set) read as the readers need.

A mark is `sizeof(llk_pack_X_set<N>)`; a reader probes `llk_pack_X_used(llk_pack_X_tag<N + 0 * dep>{})` in a SFINAE default argument.
The tag and set definitions are taken from the header text and built with the shipped sfpi compiler (compile only, no device), with the
probe written the way the readers write it, and the result is read back out of the assembly:

* a probe of a mark nobody set is false;
* a probe after its mark is true;
* a probe in a function template that is instantiated at the end of the unit (a non constexpr entry, as every llk entry is) is true
  although the mark follows it in the text;
* a probe made through a function template already instantiated for a constant before the mark stays false after it. This pins the
  required order (the mark first) on the toolchain we ship, so a compiler change fails here and not in a kernel;
* with the suppression of -Wsfinae-incomplete taken out, GCC 16 warns exactly for that last case; with it, the build is silent.

usage: python3 test_pack_friend_injection_marks.py (or pytest).
"""

import re
import subprocess
import tempfile
from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_COMPILER = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-g++"
_HEADER = _TESTS_ROOT.parent / "tt_llk_blackhole/common/inc/cpack_common.h"
_SFINAE_PRAGMA = re.compile(
    r'#if __GNUC__ >= 16\n#pragma GCC diagnostic ignored "-Wsfinae-incomplete"\n#endif\n'
)


def _marks(kind):
    """The tag and set definitions of llk_pack_<kind>_tag / llk_pack_<kind>_set as written in the header."""
    text = _HEADER.read_text()
    m = re.search(
        r"#pragma GCC diagnostic push\n"
        r'#pragma GCC diagnostic ignored "-Wnon-template-friend"\n'
        rf"template <int>\nstruct llk_pack_{kind}_tag\n.*?"
        rf"struct llk_pack_{kind}_set\n\{{.*?\n\}};\n"
        r"\s*#pragma GCC diagnostic pop\n",
        text,
        re.S,
    )
    assert m, f"llk_pack_{kind}_tag / llk_pack_{kind}_set not found in cpack_common.h"
    return m.group(0)


def _unit(kind, definitions):
    # N=1 never marked; N=2 mark then probe; N=3 non constexpr entry written before its mark; N=4 constant read before the mark.
    return (
        "#include <cstdint>\n"
        + definitions
        + f"""
template <int N, std::uint32_t dep, typename = decltype(llk_pack_{kind}_used(llk_pack_{kind}_tag<N + 0 * dep>{{}}))>
constexpr bool marked(int) {{ return true; }}
template <int N, std::uint32_t dep>
constexpr bool marked(...) {{ return false; }}
template <int N, std::uint32_t dep>
constexpr bool read() {{ return marked<N, dep>(0); }}
template <int N, std::uint32_t dep>
int entry() {{ return marked<N, dep>(0) ? 1 : 0; }}

extern "C" int never_marked() {{ return read<1, 1>(); }}

inline constexpr auto mark2 = sizeof(llk_pack_{kind}_set<2>);
extern "C" int mark_then_probe() {{ return read<2, 1>(); }}

extern "C" int entry_before_mark() {{ return entry<3, 1>(); }}
inline constexpr auto mark3 = sizeof(llk_pack_{kind}_set<3>);

constexpr bool early4 = read<4, 1>();
inline constexpr auto mark4 = sizeof(llk_pack_{kind}_set<4>);
extern "C" int probe_made_before_mark() {{ return early4; }}
extern "C" int same_read_after_mark() {{ return read<4, 1>(); }}
extern "C" int new_read_after_mark() {{ return read<4, 2>(); }}
"""
    )


def _build(source):
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "unit.cpp"
        src.write_text(source)
        r = subprocess.run(
            [
                str(_COMPILER),
                "-mcpu=tt-bh",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-S",
                "-o",
                "-",
                str(src),
            ],
            capture_output=True,
            text=True,
        )
    assert r.returncode == 0, r.stderr
    return r.stdout, r.stderr


def _results(asm):
    out = {}
    for name in (
        "never_marked",
        "mark_then_probe",
        "entry_before_mark",
        "probe_made_before_mark",
        "same_read_after_mark",
        "new_read_after_mark",
    ):
        m = re.search(rf"^{name}:\n(.*?)\n\s*\.size\s+{name},", asm, re.S | re.M)
        assert m, f"{name} not in the assembly"
        v = re.search(r"\bli\s+a0,\s*(\d)\b", m.group(1))
        assert v, f"{name} does not return a constant:\n{m.group(1)}"
        out[name] = int(v.group(1))
    return out


@pytest.fixture(scope="module")
def compiler():
    if not _COMPILER.is_file():
        pytest.skip("the sfpi compiler is not linked at tests/sfpi")
    return _COMPILER


@pytest.mark.parametrize("kind", ["shape", "out"])
def test_marks_read_as_the_readers_need(compiler, kind):
    asm, stderr = _build(_unit(kind, _marks(kind)))
    assert _results(asm) == {
        "never_marked": 0,
        "mark_then_probe": 1,
        "entry_before_mark": 1,
        # the order the readers rely on is the mark first: a read made for a constant before the mark stays false
        "probe_made_before_mark": 0,
        "same_read_after_mark": 0,
        "new_read_after_mark": 1,
    }
    assert stderr == "", stderr


@pytest.mark.parametrize("kind", ["shape", "out"])
def test_toolchain_can_report_a_probe_that_ran_before_its_mark(compiler, kind):
    definitions = _marks(kind)
    assert _SFINAE_PRAGMA.search(
        definitions
    ), "the -Wsfinae-incomplete suppression is gone from the header"
    asm, stderr = _build(_unit(kind, _SFINAE_PRAGMA.sub("", definitions)))
    version = subprocess.run(
        [str(compiler), "-dumpversion"], capture_output=True, text=True
    ).stdout.strip()
    if int(version.split(".")[0]) >= 16:
        # only the N = 4 mark, the one made after a probe failed, is reported
        warned = re.findall(
            rf"llk_pack_{kind}_used\(llk_pack_{kind}_tag<(\d+)>\).*\[-Wsfinae-incomplete",
            stderr,
        )
        assert warned == ["4"], stderr
    else:
        assert "sfinae-incomplete" not in stderr


if __name__ == "__main__":
    for kind in ("shape", "out"):
        if _COMPILER.is_file():
            test_marks_read_as_the_readers_need(_COMPILER, kind)
            test_toolchain_can_report_a_probe_that_ran_before_its_mark(_COMPILER, kind)
    print("ok")
