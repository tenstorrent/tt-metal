# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the program digest of a model (fused/common/program_digest.py programs_digest / model_digest;
hy4_backbone_decode_spec.md 3.5, the tool of B4: the preview's programs before and after a change, program for
program). Stand-in descriptors (plain objects with the attributes ``describe`` reads), no mesh, no ttnn:

* every program of ``model.programs`` on each chip of COORDS gives one row, in order, named "name (row, column)";
* a change of a kernel's define, compile-time argument or source text changes that row's text sha1 and the digest's
  text; a change of a common runtime argument or a buffer address only the arguments; equal builds are equal;
* ``compare`` names the first differing row, from dicts and from the files ``write`` makes;
* ``model_digest`` refuses a model whose programs are not built yet (they are built at its first pass);
* ``recording`` sees every program placed on a chip range inside its block (a stand-in of MeshProgramDescriptor),
  none before or after it, and puts the class back as it was.
"""

from types import SimpleNamespace

import pytest

from models.experimental.hy4_preview.fused.common import program_digest as PD


def kernel(source, defines=(), ct=(), crt=()):
    config = SimpleNamespace(processor="RISCV_0", noc="NOC_0")
    return SimpleNamespace(
        kernel_source=source,
        defines=list(defines),
        compile_time_args=list(ct),
        config=config,
        core_ranges="{[(0,0) - (1,1)]}",
        common_runtime_args=list(crt),
    )


def cb(address=4096):
    fmt = SimpleNamespace(buffer_index=0, data_format_as_uint8=5, page_size=2048)
    return SimpleNamespace(
        total_size=4096,
        core_ranges="{[(0,0) - (0,0)]}",
        format_descriptors=[fmt],
        has_buffer=lambda: True,
        buffer_address=lambda: address,
        address_offset=0,
    )


def program(defines=(("HY4P_NORM_EPS", "1e-05f"),), ct=(925353388,), crt=(1, 2), address=4096, source="a.cpp"):
    """A mesh descriptor stand-in: the same ProgramDescriptor on every chip (``pick`` indexes it by chip)."""
    desc = SimpleNamespace(
        kernels=[kernel(source, defines, ct, crt), kernel("b.cpp")],
        cbs=[cb(address)],
        semaphores=[SimpleNamespace(id=0, core_ranges="{[(0,0) - (0,0)]}", initial_value=0)],
    )
    return {c: desc for c in PD.COORDS}


def pick(desc, coord):
    return desc[tuple(coord)]


def digest(**kw):
    programs = [("p1[0]", None, program(**kw)), ("p2[0]", None, program())]
    return PD.programs_digest(programs, pick=pick)


def test_rows_and_equal_builds():
    d = digest()
    assert d["programs"] == 2 * len(PD.COORDS) == 6
    assert [r[1] for r in d["list"]] == [f"{n} {c}" for n in ("p1[0]", "p2[0]") for c in PD.COORDS]
    # (a source that is not a file is hashed as text and named "<text>": describe's rule)
    assert [r[0] for r in d["list"]] == list(range(6)) and d["list"][0][2] == ["<text>", "<text>"]
    assert digest() == d and PD.COORDS == ((0, 0), (0, 1), (3, 2))
    assert PD.compare(d, digest()).startswith("6 / 6 programs; text EQUAL") and "difference" not in PD.compare(d, d)


@pytest.mark.parametrize(
    "change, what",
    [
        (dict(defines=()), "text"),  # the preview's form: no HY4P_NORM_EPS
        (dict(ct=(897988541,)), "text"),  # another eps word
        (dict(source="c.cpp"), "text"),
        (dict(crt=(1, 3)), "arguments"),
        (dict(address=8192), "arguments"),
    ],
    ids=["define", "compile-time word", "source", "runtime argument", "buffer address"],
)
def test_a_change_is_found(change, what):
    a, b = digest(), digest(**change)
    assert (a["text"] != b["text"]) == (what == "text") and (a["args"] != b["args"]) == (what == "arguments")
    differ = [r for r, s in zip(a["list"], b["list"]) if r[3:] != s[3:]]
    assert [r[1] for r in differ] == [f"p1[0] {c}" for c in PD.COORDS]
    assert f"the first difference: program 0 ({what}) p1[0] (0, 0)" in PD.compare(a, b)


def test_files_and_model(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    PD.write(digest(), str(a))
    PD.write(digest(defines=()), str(b))
    line = PD.compare(str(a), str(b))
    assert "text DIFFERENT" in line and "arguments EQUAL" in line and "program 0 (text) p1[0] (0, 0)" in line
    with pytest.raises(AssertionError, match="built at its first pass"):  # allow-pytest.raises: a host check
        PD.model_digest(SimpleNamespace(programs=None))


class Mesh:
    """A stand-in of ttnn.MeshProgramDescriptor: programs placed per chip range by ``__setitem__``."""

    def __init__(self):
        self.placed = {}

    def __setitem__(self, where, desc):
        self.placed[where] = desc


def test_recording_sees_every_program():
    one, two = program(), program(defines=())
    original = Mesh.__setitem__
    Mesh()["before"] = one[(0, 0)]
    with PD.recording(Mesh) as r:
        m = Mesh()
        m["(0, 0)"] = one[(0, 0)]  # (e.g. IN or HEAD: programs model.programs does not hold)
        m["(3, 2)"] = two[(3, 2)]
        assert m.placed == {"(0, 0)": one[(0, 0)], "(3, 2)": two[(3, 2)]}, "the program is still placed"
    Mesh()["after"] = one[(0, 0)]
    assert Mesh.__setitem__ is original
    d = r.result()
    assert d["programs"] == 2 and [row[1] for row in d["list"]] == ["(0, 0)", "(3, 2)"]
    with PD.recording(Mesh) as again:
        m = Mesh()
        m["(0, 0)"] = one[(0, 0)]
        m["(3, 2)"] = one[(3, 2)]
    line = PD.compare(d, again.result())
    assert "text DIFFERENT" in line and "arguments EQUAL" in line and "program 1 (text) (3, 2)" in line
