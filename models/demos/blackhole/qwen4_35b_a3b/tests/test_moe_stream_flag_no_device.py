# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the K2 stream-experts flags (``ttnn/moe_front_flag.py``): default OFF, rows validated, the stream-only / drop-xrm knobs, the F3 per-device guard."""


import inspect
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as ff


def test_default_off(monkeypatch):
    for k in ("QWEN4_MOE_STREAM", "QWEN4_MOE_STREAM_ROWS", "QWEN4_MOE_STREAM_ONLY", "QWEN4_MOE_STREAM_DROP_XRM"):
        monkeypatch.delenv(k, raising=False)
    o = ff.block_opts(4, 8)
    assert not o.stream and not o.stream_only and not o.stream_drop_xrm


def test_on_rows_and_knobs(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_MOE_STREAM_ONLY", "1")
    o = ff.block_opts(4, 8)
    assert o.stream and o.stream_rows == 8 and o.stream_only and not o.stream_drop_xrm and o.fused_front
    assert ff.block_opts(8, 8).stream and ff.block_opts(2, 2).stream_rows == 2
    monkeypatch.setenv("QWEN4_MOE_STREAM_ROWS", "4")  # the env is only the override when the caller gives no rows
    assert ff.block_opts(2).stream_rows == 4
    for bad in (1, 3, 12, 24):  # rows the stream ops do not support raise: never a silent stock fallback
        with expect_error(ValueError, "rows"):
            ff.block_opts(4, bad)


def test_needs_the_front(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_MOE_FRONT", "0")
    with expect_error(ValueError, "needs the fused front"):  # not a silent stock fallback in a measured cell
        ff.block_opts(4, 8)
    monkeypatch.delenv("QWEN4_MOE_STREAM")
    assert not ff.block_opts(4, 8).stream  # flag off: the front being off is the old behaviour


@pytest.fixture
def restore_environ():
    """``apply_lever_defaults`` writes ``os.environ`` directly: nothing may leak into the other tests of the process."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_flag_is_read_after_import_and_after_the_lever_defaults(monkeypatch, restore_environ):
    """The demo order (D-226): the modules are imported FIRST (above / the model modules here), ``apply_lever_defaults`` runs next, the flag is set last: every reader of
    ``QWEN4_MOE_STREAM`` must see the env at call time, and ``apply_lever_defaults`` must neither turn it on nor off."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb

    for k in ("QWEN4_MOE_STREAM", "QWEN4_MOE_STREAM_ROWS", "QWEN4_MOE_STREAM_ONLY", "QWEN4_MOE_STREAM_DROP_XRM"):
        monkeypatch.delenv(k, raising=False)
    M.apply_lever_defaults(4)
    assert not mb.moe_stream_on() and not ff.stream_enabled() and not ff.block_opts(4, 8).stream
    assert "QWEN4_MOE_STREAM" not in os.environ  # the defaults leave the stream flag alone (default OFF)
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    M.apply_lever_defaults(4)  # idempotent, after the flag
    assert os.environ["QWEN4_MOE_STREAM"] == "1" and mb.moe_stream_on() and ff.stream_enabled()
    assert ff.block_opts(4, 8).stream
    monkeypatch.setenv("QWEN4_MOE_STREAM", "0")  # an explicit 0 opts out
    assert not mb.moe_stream_on() and not ff.stream_enabled() and not ff.block_opts(4, 8).stream
    assert (
        "stream_rows" in inspect.signature(L.MoeShard.__init__).parameters
    )  # the keyword model_build passes with the flag on
    frozen = []  # no module-level constant may read the flag at import
    for f in Path(M.__file__).parent.rglob("*.py"):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if re.match(r"[A-Za-z_]\w*\s*(:[^=]+)?=.*(environ|getenv)", line) and "QWEN4_MOE_STREAM" in line:
                frozen.append(f"{f.name}:{i}")
    assert not frozen, f"QWEN4_MOE_STREAM read at import time: {frozen}"


class _Blk:
    """What ``effective`` / ``report_effective`` read off a built ``MoeBlock``."""

    def __init__(self, stream, use_stream=True, rows=8, only=False):
        self.stream = SimpleNamespace(rows=rows, gu=SimpleNamespace(trim_k=9523)) if stream else None
        self.use_stream = use_stream and stream
        self.opts = SimpleNamespace(stream_only=only, stream_drop_xrm=False, stream_off_rows=0)
        self.front, self.tail = object(), None


def test_effective_flags_report_once_per_set(monkeypatch, capsys):
    ff._REPORTED.clear()
    monkeypatch.delenv("QWEN4_PHASE_LOG", raising=False)
    off = ff.report_effective(_Blk(False))
    assert not off["stream"] and off["stream_rows"] == 0 and off["front"] and not off["r1"]
    assert capsys.readouterr().out == ""  # OFF prints nothing new (no phase log either)
    on = ff.report_effective(_Blk(True, rows=8, only=True))
    assert on == dict(
        stream=True,
        stream_rows=8,
        stream_only=True,
        stream_drop_xrm=False,
        stream_off=0,
        trim_k=9523,
        front=True,
        r1=False,
    )
    out = capsys.readouterr().out
    assert (
        out.count("moe_stream_effective:") == 1
        and "stream_rows=8" in out
        and "stream_only=1" in out
        and "trim_k=9523" in out
    )
    ff.report_effective(_Blk(True, rows=8, only=True))  # the other 40 layers of the build: same set, silent
    assert capsys.readouterr().out == ""
    assert not ff.report_effective(_Blk(True, use_stream=False))[
        "stream"
    ]  # built but switched off at run time = reported as off
    monkeypatch.setenv("QWEN4_PHASE_LOG", "1")
    ff.report_effective(_Blk(True, rows=4))
    assert '"name": "moe_stream_effective"' in capsys.readouterr().out


def test_route_refused_without_per_device_list(expect_error):
    """F3: ``make_route`` on a mesh of > 1 device without ``experts_tail.PER_DEVICE_LOCAL_LO`` must refuse (fail closed)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

    class Mesh:
        def get_num_devices(self):
            return 4

    assert et.PER_DEVICE_LOCAL_LO is None
    with expect_error(AssertionError, "PER_DEVICE_LOCAL_LO"):
        cmm.make_route(Mesh(), None, None, 64)
    et.PER_DEVICE_LOCAL_LO = [0, 64, 128, 192]
    try:
        with expect_error(AssertionError, "column 0"):
            cmm.make_route(Mesh(), None, None, 64)  # local_lo != los[0]
    finally:
        et.PER_DEVICE_LOCAL_LO = None


class _Xy:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _FakeMesh:
    """4 device columns; ``banks`` maps a column to its {bank: core} assignment."""

    def __init__(self, banks):
        self.banks = banks

    def get_num_devices(self):
        return len(self.banks)

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coord):
        return {b: _Xy(*xy) for b, xy in self.banks[coord.col].items()} if hasattr(coord, "col") else {}


def test_uniform_devices_and_launch_per_device(monkeypatch, expect_error):
    """F3: the bank-reader cores must be identical on every device column (else refuse), and ``_launch`` builds ONE program per column with its own local_lo."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

    same = {b: (b, 1) for b in range(8)}
    monkeypatch.setattr(cmm.ttnn, "MeshCoordinate", lambda r, c: type("C", (), {"row": r, "col": c})(), raising=False)
    cmm._check_uniform_devices(_FakeMesh([same, same, same, same]))
    odd = dict(same)
    odd[3] = (7, 7)
    with expect_error(AssertionError, "differ from column 0"):
        cmm._check_uniform_devices(_FakeMesh([same, same, odd, same]))
    # _launch: one build per device column, each with its own local_lo; the Route given to the build is a copy, the caller's object is untouched
    built, set_calls = [], []

    class Mpd(dict):
        pass

    monkeypatch.setattr(cmm.ttnn, "MeshProgramDescriptor", Mpd, raising=False)
    monkeypatch.setattr(cmm.ttnn, "MeshCoordinateRange", lambda a, b: (a.col, b.col), raising=False)
    monkeypatch.setattr(cmm.ttnn, "generic_op", lambda io, prog: (io, prog), raising=False)
    route = cmm.Route(idx="i", scores="s", local_lo=0, drain_x=1, drain_y=3)
    et.PER_DEVICE_LOCAL_LO = [0, 64, 128, 192]
    try:
        io, prog = cmm._launch(["t"], lambda r: (built.append(r.local_lo), ("prog", r.local_lo))[1], route)
    finally:
        et.PER_DEVICE_LOCAL_LO = None
    assert built == [0, 64, 128, 192] and route.local_lo == 0
    assert prog == {(c, c): ("prog", lo) for c, lo in enumerate([0, 64, 128, 192])}
    io, prog = cmm._launch(["t"], lambda r: ("spmd", r), None)  # no route: ONE program, no per-device list used
    assert prog == ("spmd", None)


def test_set_dead_live_on_a_stream_block(expect_error):
    """``set_dead_live`` is True on a stream layer (the fused front runs), refuses more live rows than the stream computes, and the fold's undo (n = 32) is not a live-row count."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

    blk = object.__new__(mb.MoeBlock)
    calls = []
    blk.front, blk.use_front = SimpleNamespace(set_live_tokens=calls.append), True
    blk.stream, blk.use_stream = SimpleNamespace(rows=8), True
    assert blk.set_dead_live(8) is True and blk.set_dead_live(4) is True and blk.set_dead_live(32) is True
    assert calls == [8, 4, 32]
    with expect_error(AssertionError, "stream ops compute"):
        blk.set_dead_live(16)
    blk.use_front = False  # the stock chain runs: the caller keeps its fill matmul
    assert blk.set_dead_live(8) is False


def test_rows_above_8_run_the_stock_block_and_say_so(monkeypatch, capsys, expect_error):
    """D-253: the stream path is a rows <= 8 lever only (rows 16 = NBLK 2 loses to the stock block): the flag ON with 16 / 32 rows builds the STOCK block (no stream, no stream
    weights, stream_only not applied), the effective print says ``off (rows N)``, and a MoeBlock asked for stream rows > 8 directly refuses before building anything.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

    ff._REPORTED.clear()
    monkeypatch.delenv("QWEN4_PHASE_LOG", raising=False)
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_MOE_STREAM_ONLY", "1")
    for n in (16, 32):
        o = ff.block_opts(8, n)
        assert not o.stream and not o.stream_only and o.stream_off_rows == n and o.fused_front
    assert ff.block_opts(4, 8).stream and ff.block_opts(4, 8).stream_off_rows == 0
    blk = _Blk(False)
    blk.opts = SimpleNamespace(stream_only=False, stream_drop_xrm=False, stream_off_rows=16)
    eff = ff.report_effective(blk)
    out = capsys.readouterr().out
    assert not eff["stream"] and eff["stream_off"] == 16
    assert "stream=off (rows 16)" in out and out.count("moe_stream_effective:") == 1
    with expect_error(ValueError, "rows <= 8"):
        mb.MoeBlock(None, None, None, 0, mb.BlockOpts(fused_front=True, stream=True, stream_rows=16))


def test_wide_round_never_builds_stream(monkeypatch):
    """Served-spec corruption bisect (D-774 follow-up): QWEN4_MOE_STREAM=1 + QWEN4_WIDE=8 must not build the 8-row stream experts (rows >= 8 of the 32-row round lost their routed experts)."""
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_WIDE", "8")
    assert not ff.stream_enabled() and not ff.block_opts(4).stream
    monkeypatch.delenv("QWEN4_WIDE")
    monkeypatch.delenv("QWEN4_DFL_K", raising=False)
    assert ff.stream_enabled()
