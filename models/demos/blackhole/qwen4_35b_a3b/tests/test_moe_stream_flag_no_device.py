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
