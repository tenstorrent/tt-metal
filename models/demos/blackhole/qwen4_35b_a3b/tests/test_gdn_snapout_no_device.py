# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn L-A (``QWEN4_GDN_SNAPOUT``) CPU tests: ``gdn_step.run(recurrent_out=...)`` validation, the kernel sources (every state WRITE goes through
``state_w``, every state READ through ``state``, the runtime-arg order the host builds), and the call sequence of the two-row mixers with the flag off / on
(faked ops).  The kernels' behaviour is checked on the simulator by ``tests/perf/gdn/snapout_smoke.py``."""

import re
from pathlib import Path

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

KDIR = Path(gs.__file__).parent / "kernels"
READER, WRITER = (KDIR / "reader.cpp").read_text(), (KDIR / "writer.cpp").read_text()


class T:
    """Just enough tensor for check_state_out."""

    def __init__(self, addr, shape=(8, 4, 128, 128), mc="mc", dtype="fp32", layout="tile", args=(1, 2, 3)):
        self.addr, self.shape, self.mc, self.dtype, self.layout, self.args = addr, shape, mc, dtype, layout, list(args)

    def buffer_address(self):
        return self.addr

    def memory_config(self):
        return self.mc


@pytest.fixture(autouse=True)
def fake_accessor(monkeypatch):
    monkeypatch.setattr(fp, "accessor_args", lambda t: list(t.args))


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    assert not gs.snapout_enabled()
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    assert gs.snapout_enabled()
    monkeypatch.setenv(gs.SNAPOUT_ENV, "0")
    assert not gs.snapout_enabled()


def test_check_state_out_accepts_a_second_buffer_of_the_same_layout():
    gs.check_state_out(T(0x1000), T(0x2000))


@pytest.mark.parametrize(
    "bad",
    [
        T(0x1000),  # the same buffer: that is the in-place call, spelled without recurrent_out
        T(0x2000, shape=(8, 8, 128, 128)),
        T(0x2000, mc="other"),
        T(0x2000, dtype="bf16"),
        T(0x2000, layout="rm"),
        T(0x2000, args=(1, 2, 4)),  # different accessor description: the kernel builds both from one
    ],
)
def test_check_state_out_refuses(bad):
    try:
        gs.check_state_out(T(0x1000), bad)
    except ValueError:
        return
    raise AssertionError("check_state_out accepted a mismatched recurrent_out")


def test_kernels_write_through_state_w_and_read_through_state():
    for name, src in (("reader", READER), ("writer", WRITER)):
        # every NoC write whose destination is a state accessor names state_w (the second tensor), never state
        for m in re.finditer(r"noc\.async_write\(\s*([^,]+),\s*(\w+),", src):
            dest = m.group(2)
            assert dest not in ("state",), f"{name}: a state write still targets the READ accessor ({m.group(0)!r})"
        assert "state_w," in src, name
        # no state READ through state_w
        for m in re.finditer(r"noc\.async_read\(\s*(\w+),", src):
            assert m.group(1) != "state_w", f"{name}: a state read goes through the write accessor"
        # the second accessor is built from the first one's compile-time args under the define, and aliases it otherwise
        assert re.search(
            r"#if GDN_STATE_OUT\s+const auto state_w = TensorAccessor\(state_args, state_out_addr\);", src
        ), name
        assert re.search(r"#else\s+const auto& state_w = state;\s+#endif", src), name
        assert "#ifndef GDN_STATE_OUT\n#define GDN_STATE_OUT 0\n#endif" in src, name


def test_runtime_arg_order_matches_the_host():
    # reader: ..., newest, items, write_flags, [state_out], then the (lane, head) pairs; writer: state, out, [state_out], items, then the pairs
    names = re.findall(r"const uint32_t (\w+) = get_arg_val<uint32_t>\(arg\+\+\);", READER)
    i = names.index("items")
    assert names[i : i + 3] == ["items", "write_flags", "state_out_addr"], names
    w = re.findall(r"const uint32_t (\w+) = get_arg_val<uint32_t>\(arg\+\+\);", WRITER)
    assert w[:4] == ["state_addr", "out_addr", "state_out_addr", "items"], w
    guarded = r"#if GDN_STATE_OUT\s+const uint32_t state_out_addr = get_arg_val<uint32_t>\(arg\+\+\);\s+#endif"
    assert re.search(guarded, READER) and re.search(guarded, WRITER)


# ---- the mixers' call sequence (faked ops): the flag changes WHICH buffer each call reads / writes and removes the snapshot copy -----------------------------
class Ring(T):
    pass


class Shift:
    def up(self, p):
        return ("up", p)

    def down(self, p):
        return ("down", p)


@pytest.fixture
def mixer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        gs,
        "run",
        lambda proj, hist, write, taps, consts, norm, state, out, recurrent_out=None, **kw: calls.append(
            (
                "run",
                proj.name if hasattr(proj, "name") else proj,
                state.name,
                None if recurrent_out is None else recurrent_out.name,
            )
        ),
    )
    monkeypatch.setattr(ttnn, "copy", lambda a, b, **k: calls.append(("copy", a.name, b.name)))
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    monkeypatch.setattr(ttnn, "add", lambda a, b, **k: ("add", a, b))

    class P:
        def __init__(self, name):
            self.name = name
            self.shape = (1, 1, L.ROWS, 3136)

    class N(T):
        def __init__(self, name):
            super().__init__(0)
            self.name = name

    g = L.GdnShard.__new__(L.GdnShard)
    g.rows, g.ring = L.ROWS, [N("a"), N("b"), N("c"), N("w1")]
    g.state, g.snap, g.w2, g.out, g.out2 = N("state"), N("snap"), N("w2"), N("out"), N("out2")
    g.taps, g.constants, g.norm = [], None, None
    g.out_mc, g.out_direct = None, True
    g.shift = type("S", (), {"up": lambda s, p: P("proj2"), "down": lambda s, p: ("lo", p)})()
    g.project = lambda block, *a, **k: P("proj")
    g.out_project = lambda both=None, **k: "res"
    return g, calls


def test_mixer_v2_flag_off_is_the_in_place_chain_with_a_copy(monkeypatch, mixer):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, calls = mixer
    g.mixer_v2(object())
    assert calls == [("run", "proj", "state", None), ("copy", "state", "snap"), ("run", "proj2", "state", None)]


def test_mixer_v2_flag_on_chains_through_snap_without_a_copy(monkeypatch, mixer):
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    g, calls = mixer
    g.mixer_v2(object())
    # call 1: S0 (state) -> S1 (snap); call 2: S1 (snap) -> S2 (state); afterwards state = S2 and snap = S1, the invariant commit / rollback rely on
    assert calls == [("run", "proj", "state", "snap"), ("run", "proj2", "snap", "state")]


def test_mixer_rows2_flag_on_chains_through_snap_without_a_copy(monkeypatch, mixer):
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    g, calls = mixer
    g.mixer_rows2(object(), 0)
    assert calls == [("run", "proj", "state", "snap"), ("run", "proj2", "snap", "state")]


def test_mixer_rows2_flag_off_unchanged(monkeypatch, mixer):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, calls = mixer
    g.mixer_rows2(object(), 0)
    assert calls == [("run", "proj", "state", None), ("copy", "state", "snap"), ("run", "proj2", "state", None)]
