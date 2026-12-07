# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the K2 stream-experts flags (``ttnn/moe_front_flag.py``): default OFF, rows validated, the stream-only / drop-xrm knobs, the F3 per-device guard."""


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
    assert ff.block_opts(8, 16).stream_rows == 16
    monkeypatch.setenv("QWEN4_MOE_STREAM_ROWS", "4")  # the env is only the override when the caller gives no rows
    assert ff.block_opts(2).stream_rows == 4
    for bad in (1, 3, 12, 24, 32):  # rows the stream ops do not support raise: never a silent stock fallback
        with expect_error(ValueError, "rows"):
            ff.block_opts(4, bad)


def test_needs_the_front(monkeypatch):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_MOE_FRONT", "0")
    assert not ff.block_opts(4, 8).stream  # stream_enabled() requires the fused front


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
