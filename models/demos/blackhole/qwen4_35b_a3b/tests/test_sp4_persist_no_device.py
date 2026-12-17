# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Persistent SP4 constants vs the decode traces, CPU only: the QSA owner-flag rows (``MeshIO._const``) exist after attach (``warm_consts``) and the mixer creates none; a persistent allocation made after the
first trace capture is loud (``persist_guard``); the per-request QSA tables are freed at the end of every request."""

import logging
import os
from types import SimpleNamespace

import pytest

os.environ.pop("TT_VISIBLE_DEVICES", None)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard, sp4, sp4_dev  # noqa: E402

STRICT = persist_guard.STRICT_ENV


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(STRICT, raising=False)
    monkeypatch.delenv(sp4_dev.QSA_MASK_ENV, raising=False)
    monkeypatch.delenv(sp4_dev.EAGER_ENV, raising=False)
    monkeypatch.delenv(sp4_dev.KEEP_PREP_ENV, raising=False)
    persist_guard.LATE.clear()
    persist_guard.FIRST_USE.clear()
    persist_guard.ACTIVE[0] = 0
    yield
    persist_guard.LATE.clear()
    persist_guard.FIRST_USE.clear()
    persist_guard.ACTIVE[0] = 0


def fake_io(captured=lambda: False):
    """The real ``MeshIO._const`` / ``scalar_row`` logic, the device upload replaced by a marker."""
    io = object.__new__(sp4_dev.MeshIO)
    io._const, io.captured = {}, captured
    io.shards = lambda vals, dtype, layout: ("row", tuple(float(v[0, 0, 0, 0]) for v in vals), int(vals[0].shape[3]))
    return io


def fake_layer(io, chips=(0, 1, 2, 3)):
    L = object.__new__(sp4_dev.LayerPF)
    L.kind, L.chips, L.io_getter = "qsa", tuple(chips), lambda: io
    L.qp = SimpleNamespace(
        chain=SimpleNamespace(kv_cols=512), s=SimpleNamespace(idx_dim=128), write_mask=None, rowmaps=None, rm=None
    )
    return L


def test_late_logs_an_error_and_raises_only_under_strict(monkeypatch, caplog, expect_error):
    with caplog.at_level(logging.ERROR, logger="qwen4.persist_guard"):
        persist_guard.late("MeshIO._const", ("own", (0.0, 1.0)))
    assert persist_guard.LATE == [("MeshIO._const", ("own", (0.0, 1.0)))]
    assert len([r for r in caplog.records if "AFTER a decode trace" in r.getMessage()]) == 1
    assert "('own', (0.0, 1.0))" in caplog.text and "test_late_logs" in caplog.text  # the key and the stack
    monkeypatch.setenv(STRICT, "1")
    with expect_error(RuntimeError, "AFTER a decode trace"):
        persist_guard.late("MeshIO._const", "k")


def test_a_new_const_after_a_capture_is_late_but_an_existing_one_is_not(monkeypatch, expect_error):
    cap = [False]
    io = fake_io(lambda: cap[0])
    io.scalar_row([1.0, 0.0], ("own", (1.0, 0.0)), 8)  # before any capture: fine
    cap[0] = True
    io.scalar_row([1.0, 0.0], ("own", (1.0, 0.0)), 8)  # cached
    assert persist_guard.LATE == []
    io.scalar_row([1.0, 0.0], ("own", (1.0, 0.0)), 16)  # a new width after the capture
    assert [k for _, k in persist_guard.LATE] == [(("own", (1.0, 0.0)), 16)]
    monkeypatch.setenv(STRICT, "1")
    with expect_error(RuntimeError, "AFTER a decode trace"):
        io.scalar_row([0.0, 1.0], ("own", (0.0, 1.0)), 8)


def test_warm_consts_creates_every_row_the_mixer_asks_for(monkeypatch):
    io = fake_io()
    L = fake_layer(io)
    assert L.warm_consts() == 12  # 2 pairs x (own, keep) x widths kv_cols 512, idx_dim 128, HID 2048
    assert {(k[1]) for k in io._const} == {512, 128, sp4_dev.HID}
    held = dict(io._const)
    cap = [True]
    io.captured = lambda: cap[0]  # from now on every creation is late
    for pair in (0, 1):  # what the mixer asks for: the same helper, same tensors
        mask, rs = L._pair_rows(pair)
        assert set(mask) == {512, 128} and rs[2] == sp4_dev.HID
    assert persist_guard.LATE == [] and io._const == held
    # the owner flags are per pair: pair 1 owns chips 2,3
    assert io._const[(("own", (0.0, 0.0, 1.0, 1.0)), 2048)][1] == (0.0, 0.0, 1.0, 1.0)
    assert io._const[(("keep", (0.0, 0.0, 1.0, 1.0)), 2048)][1] == (1.0, 1.0, 0.0, 0.0)


def test_the_real_mixer_creates_no_const_after_warm_and_uses_the_pair_rows(monkeypatch):
    io = fake_io()
    L = fake_layer(io)
    seen = {}
    L.qp._pad_rows = lambda t: t

    def forward(x, qslot, pos0, t):
        seen["mask"] = L.qp.write_mask
        return "out"

    L.qp.forward = forward
    monkeypatch.setattr(ttnn, "multiply", lambda out, row, memory_config=None: seen.update(row=row) or "mul")
    L.warm_consts()
    held = dict(io._const)
    io.captured = lambda: True  # a capture happened: the mixer must not create anything
    ctx = SimpleNamespace(n_real=32, pos0=0, binding=SimpleNamespace(dp_pair=1, qslot=3))
    assert L.mixer(SimpleNamespace(shape=(1, 1, 32, sp4_dev.HID)), ctx, None) == "mul"
    assert persist_guard.LATE == [] and io._const == held
    own = (0.0, 0.0, 1.0, 1.0)
    assert seen["mask"][512] == (io._const[(("own", own), 512)], io._const[(("keep", own), 512)])
    assert seen["row"] is io._const[(("own", own), sp4_dev.HID)] and L.qp.write_mask is None


def test_warm_consts_other_flag_configurations(monkeypatch):
    io = fake_io()
    assert fake_layer(io, chips=(0, 1)).warm_consts() == 0  # one pair: every chip owns, no flags at all
    monkeypatch.setenv(
        sp4_dev.QSA_MASK_ENV, "0"
    )  # no write mask, but the non-owner zeroing before the reduce-scatter stays
    io = fake_io()
    assert fake_layer(io).warm_consts() == 4  # 2 pairs x (own, keep) at HID
    assert {k[1] for k in io._const} == {sp4_dev.HID}


def test_a_lazy_key_after_a_simulated_capture_is_caught(monkeypatch, expect_error):
    """The mutation: a warm that forgets a row (here the HID row of pair 1) leaves the creation to the mixer, after the capture."""
    io = fake_io()
    L = fake_layer(io)
    real = L._flag_rows
    monkeypatch.setattr(
        L, "_flag_rows", lambda flags, w: (None, None) if (w == sp4_dev.HID and flags[2] == 1.0) else real(flags, w)
    )
    L.warm_consts()
    monkeypatch.undo()  # the mixer runs the real helper
    monkeypatch.delenv(STRICT, raising=False)
    io.captured = lambda: True
    L._pair_rows(0)
    assert persist_guard.LATE == []
    L._pair_rows(1)
    assert [w for _, (_, w) in persist_guard.LATE] == [sp4_dev.HID, sp4_dev.HID]  # own + keep of pair 1 at HID
    monkeypatch.setenv(STRICT, "1")
    io2 = fake_io(lambda: True)
    with expect_error(RuntimeError, "AFTER a decode trace"):
        fake_layer(io2).warm_consts()  # nothing warm and already captured: the first creation raises


def ops_with(io, layers):
    o = object.__new__(sp4_dev.Sp4Ops)
    o.io, o.layers, o.model = io, layers, SimpleNamespace(pos=0, _pos_fed=1)
    o.steady, o._eos = persist_guard.Steady(lambda: None), 0
    return o


def test_sp4ops_warm_consts_is_env_gated_and_covers_every_qsa_layer(monkeypatch):
    io = fake_io()
    gdn = SimpleNamespace(qp=None)
    ops = ops_with(io, [gdn, fake_layer(io), gdn, fake_layer(io)])
    assert ops.warm_consts() == 12  # the rows are shared by the layers
    monkeypatch.setenv(sp4_dev.EAGER_ENV, "0")  # the old lazy order (A/B only)
    io2 = fake_io()
    assert ops_with(io2, [fake_layer(io2)]).warm_consts() == 0 and io2._const == {}


def test_request_end_and_abort_free_the_per_request_tables_unless_kept(monkeypatch):
    freed = []
    qp = lambda i: SimpleNamespace(free_prepared=lambda: freed.append(i))  # noqa: E731
    layers = [SimpleNamespace(qp=None), SimpleNamespace(qp=qp(1)), SimpleNamespace(qp=qp(2))]
    ops = ops_with(fake_io(), layers)
    ops.finish_request(None, 17)
    assert freed == [1, 2] and ops.model.pos == 17 and ops.model._pos_fed is None
    ops.abort_request(None)
    assert freed == [1, 2, 1, 2]
    monkeypatch.setenv(sp4_dev.KEEP_PREP_ENV, "1")
    ops.finish_request(None, 3)
    assert freed == [1, 2, 1, 2]


def test_backend_abort_reaches_the_views_that_have_a_hook():
    hits = []
    with_hook = SimpleNamespace(abort_request=lambda b: hits.append(b), layers=[], layer_ids=[])
    be = sp4.Sp4Backend([with_hook], devices=4, resolve_mesh=object())
    be.states = ["x"]
    be.abort("binding")
    assert hits == ["binding"] and be.states == []
    sp4.Sp4Backend([SimpleNamespace(layers=[], layer_ids=[])], devices=4, resolve_mesh=object()).abort(
        "b"
    )  # no hook: fine


def test_free_prepared_frees_the_expander_matrices_too(monkeypatch):
    freed = []
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    qp = object.__new__(qsa_prefill.QsaPrefill)
    qp._prep, qp._expm = {(0, 64): {"tp": 64}}, {512: "E512", 1024: "E1024"}
    qp._store = qsa_prefill.PrepStore()  # P4: the rows path's per-chunk tables live in the store (empty here)
    qp.free_prepared()
    assert freed == ["E512", "E1024"] and qp._prep == {} and qp._expm == {}


def test_steady_flags_growth_between_requests_only_without_a_capture_in_between(monkeypatch, expect_error):
    seq = iter([None, (100, 1), (100, 1), (164, 1), (200, 2), (200, 2), (230, 2)])
    st = persist_guard.Steady(lambda: next(seq))
    for _ in range(3):
        st.mark("r")  # before any capture / baseline / equal
    assert persist_guard.LATE == []
    st.mark("r")  # +64 B per bank, no capture in between
    assert len(persist_guard.LATE) == 1 and "+64 B" in persist_guard.LATE[0][1]
    st.mark("r")  # a capture happened in between: growth is the new trace's own, re-baseline
    st.mark("r")
    assert len(persist_guard.LATE) == 1
    monkeypatch.setenv(STRICT, "1")
    seq2 = iter([(10, 1), (20, 1), (30, 1), (40, 1)])
    st2 = persist_guard.Steady(lambda: next(seq2))
    st2.mark("r")
    st2.mark("r")  # STRICT alone: the byte net only logs
    assert len(persist_guard.LATE) == 2
    monkeypatch.setenv(persist_guard.BYTES_RAISE_ENV, "1")
    with expect_error(RuntimeError, "DRAM growth"):
        st2.mark("r")


def test_finish_request_marks_the_steady_check_after_freeing():
    marks = []
    ops = ops_with(fake_io(), [])
    ops.steady = SimpleNamespace(mark=lambda what, key=None: marks.append((what, key)))
    ops.finish_request(SimpleNamespace(user=3), 5)
    ops.request_sig = ((4864, 4977),)
    ops.finish_request(None, 7)
    assert marks == [
        ("Sp4Ops.finish_request", (3, 5, ())),
        ("Sp4Ops.finish_request", (None, 7, ((4864, 4977),))),
    ]  # D-341: the key is (lane, n); D-646: plus the chunk geometry the request ran (a resume from another record position)


def test_a_prompt_of_the_same_length_resumed_from_another_position_is_a_first_use_not_a_leak():
    """tau run w2v4_tau1m_1212_2318Z: (lane 4, n 9773) first resumed at 9216, later (another prompt) at 9088: other chunk shapes = other programs = new kernel binaries (+4096 B per bank), flagged as a leak by the old key."""
    seq = iter([(100, 1), (104, 1), (108, 1)])
    ops = ops_with(fake_io(), [])
    ops.steady = persist_guard.Steady(lambda: next(seq))
    b = SimpleNamespace(user=4)
    ops.request_sig = ((0, 4096), (4096, 8192), (9216, 9773))
    ops.finish_request(b, 9773)
    ops.request_sig = ((0, 4096), (4096, 8192), (9088, 9773))
    ops.finish_request(b, 9773)  # +4 B per bank at a NEW geometry: a first use
    assert persist_guard.LATE == [] and len(persist_guard.FIRST_USE) == 1
    ops.finish_request(b, 9773)  # the same geometry again must not grow
    assert len(persist_guard.LATE) == 1


def test_steady_growth_at_the_first_use_of_a_lane_and_n_is_a_warning_a_repeat_that_grows_raises(
    monkeypatch, caplog, expect_error
):
    """D-341 (SP4_N_PROGRAMS): the kernel binaries of the programs a NEW prompt length builds are per-n and unbounded in n: first-use growth must NOT raise even under STRICT; a repeat of a seen (lane, n) that grows must."""
    monkeypatch.setenv(STRICT, "1")
    seq = iter([(100, 1), (100, 1), (300, 1), (300, 1), (350, 1), (350, 1), (400, 1)])
    st = persist_guard.Steady(lambda: next(seq))
    st.mark("r", (0, 30))  # the first mark after a capture only stores the baseline
    st.mark("r", (0, 30))  # a repeat, 0 bytes
    with caplog.at_level(logging.WARNING, logger="qwen4.sp4_first_use"):
        st.mark(
            "r", (0, 178)
        )  # first use of (0, 178): +200 B per bank: a warning with the bytes, no raise, not a late allocation
    assert persist_guard.LATE == [] and persist_guard.FIRST_USE == [((0, 178), 200)]
    assert any(
        "first use of (0, 178)" in r.getMessage() and "+200 B per bank" in r.getMessage() for r in caplog.records
    )
    st.mark("r", (0, 178))  # the repeat allocates nothing
    with expect_error(RuntimeError, "DRAM growth.*already seen"):
        st.mark("r", (0, 178))  # the repeat grew +50 B: a leak, raises under STRICT
    assert (
        len(persist_guard.LATE) == 1
        and "+50 B" in persist_guard.LATE[0][1]
        and persist_guard.FIRST_USE == [((0, 178), 200)]
    )
    st.mark(
        "r", (1, 178)
    )  # the same n on another lane is a new (lane, n): first use again (+0 B here: nothing to report)
    monkeypatch.delenv(STRICT)
    seq2 = iter([(10, 1), (10, 1), (30, 1)])
    st2 = persist_guard.Steady(lambda: next(seq2))
    for _ in range(3):
        st2.mark("r", (2, 64))  # without STRICT a repeat that grows only logs
    assert len(persist_guard.LATE) == 2 and persist_guard.FIRST_USE == [((0, 178), 200)]


def test_first_use_warning_never_carries_the_gate_string_in_any_log_format_a_leak_error_always_does(
    monkeypatch, caplog, expect_error
):
    """S4 cell A: the TIS server's root logger prints ``%(name)s``; the windows' gate string (``persist_guard`` | the late-allocation message) must match a leak / late ERROR in every format and the D-341 first-use WARNING in none."""
    import re

    gate = re.compile(
        r"Traceback|TT_FATAL|no prefill slot|d2d fallback|recompute|persistent device allocation AFTER a decode trace|persist_guard"
    )
    fmts = [
        logging.Formatter("%(message)s"),  # the bare lastResort / vLLM-launch print
        logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ),  # TIS (utils.prompt_client basicConfig)
    ]
    monkeypatch.setenv(STRICT, "1")
    seq = iter([(100, 1), (100, 1), (300, 1), (350, 1)])
    st = persist_guard.Steady(lambda: next(seq))
    st.mark("r", (0, 30))
    st.mark("r", (0, 30))
    with caplog.at_level(logging.WARNING, logger="qwen4.sp4_first_use"):
        st.mark("r", (0, 178))  # first use, +200 B: the WARNING
    with caplog.at_level(logging.ERROR, logger="qwen4.persist_guard"):
        with expect_error(RuntimeError, "already seen"):
            st.mark("r", (0, 178))  # a repeat that grew: the ERROR
    first = [r for r in caplog.records if "first use of (0, 178)" in r.getMessage()]
    leak = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(first) == 1 and len(leak) == 1
    for f in fmts:
        assert gate.search(f.format(first[0])) is None
        assert gate.search(f.format(leak[0])) is not None


def test_steady_without_a_key_keeps_the_old_byte_rule(monkeypatch, expect_error):
    monkeypatch.setenv(STRICT, "1")
    seq = iter([(10, 1), (20, 1), (30, 1)])
    st = persist_guard.Steady(lambda: next(seq))
    st.mark("r")
    st.mark("r")  # STRICT alone: key None only logs (the byte count was never checked against chips)
    assert len(persist_guard.LATE) == 1 and persist_guard.FIRST_USE == []
    monkeypatch.setenv(persist_guard.BYTES_RAISE_ENV, "1")
    with expect_error(RuntimeError, "DRAM growth"):
        st.mark("r")


def test_a_decode_replay_while_an_sp4_request_is_in_flight_is_loud(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as model_mod

    ran = []
    monkeypatch.setattr(ttnn, "execute_trace", lambda mesh, handle, cq_id=0, blocking=False: ran.append(handle))
    drv = model_mod.TraceDriver("mesh")
    ops = ops_with(fake_io(), [])
    drv.replay("t0")  # no request: fine
    assert persist_guard.LATE == []
    ops.begin_request(None)
    ops.begin_request(None)  # a request that never ended (error path) does not stack
    drv.replay("t1")
    assert len(persist_guard.LATE) == 1 and "in flight" in persist_guard.LATE[0][0]
    ops.finish_request(None, 4)
    drv.replay("t2")  # the request ended
    assert len(persist_guard.LATE) == 1 and ran == ["t0", "t1", "t2"]
    ops.begin_request(None)
    ops.abort_request(None)  # abort ends it too
    drv.replay("t3")
    assert len(persist_guard.LATE) == 1
    ops.begin_request(None)
    monkeypatch.setenv(STRICT, "1")
    with expect_error(RuntimeError, "in flight"):
        drv.replay("t4")


def test_trace_prints_bytes_and_delta_only_when_asked(monkeypatch, capsys):
    seq = iter([1000, 1000, 1512])
    monkeypatch.setattr(persist_guard, "dram_bytes", lambda mesh: next(seq))
    monkeypatch.setattr(persist_guard, "l1_small_bytes", lambda mesh: 2048)
    persist_guard._trace_last[0] = None
    persist_guard._trace_l1_last[0] = None
    io = SimpleNamespace(mesh="m")
    persist_guard.trace("a", io)  # env unset: silent, probe not read
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(persist_guard.TRACE_ENV, "1")
    for what in ("a", "b", "c"):
        persist_guard.trace(what, io)
    assert capsys.readouterr().out.splitlines() == [
        "persist_trace a bytes_per_bank=1000 delta=+0 l1_small=2048 l1_small_delta=+0",
        "persist_trace b bytes_per_bank=1000 delta=+0 l1_small=2048 l1_small_delta=+0",
        "persist_trace c bytes_per_bank=1512 delta=+512 l1_small=2048 l1_small_delta=+0",
    ]
    ops = ops_with(SimpleNamespace(mesh="m", _const={}), [])  # the Sp4Ops hooks reach it
    seq2 = iter([1600, 1600])
    monkeypatch.setattr(persist_guard, "dram_bytes", lambda mesh: next(seq2))
    ops.begin_request(SimpleNamespace(user=3))
    ops.finish_request(None, 4)
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("persist_trace user3 begin_request") and "finish_request (tables freed)" in out[1]


def test_backend_begin_marks_the_carry_swap_in_order_and_tolerates_views_without_the_hook():
    order = []
    layer = SimpleNamespace(new_carry=lambda: order.append("carry") or "c")
    ple = SimpleNamespace(zero_state=lambda: order.append("ple") or "z")
    v = SimpleNamespace(
        layers=[layer, layer], layer_ids=[0, 1], ple=ple, trace_mark=order.append, begin_request=lambda b: None
    )
    be = sp4.Sp4Backend([v], devices=4, resolve_mesh=object())
    be.begin("binding")
    marks = [o for o in order if o.startswith("begin:")]
    assert [m.split(":")[1].split("(")[0].strip() for m in marks] == [
        "start",
        "previous request's carries dropped",
        "layer carries allocated",
        "PLE zero state allocated",
    ]
    assert (
        order.index("ple") < order.index(marks[3]) and order.count("carry") == 2 and be.states[0].carries == ["c", "c"]
    )
    plain = SimpleNamespace(layers=[], layer_ids=[], ple=None)
    sp4.Sp4Backend([plain], devices=4, resolve_mesh=object()).begin("b")  # no hook: fine


def test_trace_line_carries_the_l1_small_bytes_and_their_delta(monkeypatch, capsys):
    """D-343 (SP4_L1SMALL): the persist_trace line prints the L1_SMALL bytes per bank and the delta (+256 B at every new width, flat otherwise)."""
    monkeypatch.setenv(persist_guard.TRACE_ENV, "1")
    dram, l1 = iter([1000, 1000, 1500]), iter([2048, 2304, 2304])
    monkeypatch.setattr(persist_guard, "dram_bytes", lambda mesh: next(dram))
    monkeypatch.setattr(persist_guard, "l1_small_bytes", lambda mesh: next(l1))
    monkeypatch.setattr(persist_guard, "_trace_last", [None])
    monkeypatch.setattr(persist_guard, "_trace_l1_last", [None])
    io = type("IO", (), {"mesh": object()})()
    for what in ("begin_request", "chunk0 stage", "finish_request"):
        persist_guard.trace(what, io)
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "persist_trace begin_request bytes_per_bank=1000 delta=+0 l1_small=2048 l1_small_delta=+0",
        "persist_trace chunk0 stage bytes_per_bank=1000 delta=+0 l1_small=2304 l1_small_delta=+256",
        "persist_trace finish_request bytes_per_bank=1500 delta=+500 l1_small=2304 l1_small_delta=+0",
    ]
    monkeypatch.setenv(persist_guard.TRACE_ENV, "0")
    persist_guard.trace("x", io)
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------------------------------------------- D-628 pooled carries
def _pool_view(log):
    layer = SimpleNamespace(new_carry=lambda: log.append("alloc") or object())
    return SimpleNamespace(
        layers=[layer, layer],
        layer_ids=[0, 1],
        ple=SimpleNamespace(zero_state=lambda: log.append("zero") or object()),
        begin_request=lambda b, tail=None: log.append(("begin_request", tail)),
        pool_state=lambda: log.append("pool_state") or sp4.ChunkState([object(), object()], object()),
        reset_state=lambda pool: log.append("reset"),
        park=lambda st, pool: log.append("park"),
    )


def test_pooled_begin_allocates_the_carries_once_and_resets_them_in_place(monkeypatch):
    monkeypatch.setenv("QWEN4_CHUNKED_PREFILL", "1")
    monkeypatch.setattr(persist_guard, "POOLED", [False])
    log = []
    be = sp4.Sp4Backend([_pool_view(log)], devices=4, resolve_mesh=object())
    be.begin("b1")
    be.begin("b2", tail=[5, 6])
    assert log.count("pool_state") == 1 and log.count("reset") == 2 and "alloc" not in log  # no per-request allocation
    assert persist_guard.POOLED[0] is True
    st1, st2 = be.states[0], be.states[0]
    assert (
        st2.carries == be.pool[0].carries
        and st2.ple_carry is be.pool[0].ple_carry
        and st1.row is None
        and st1.cand is None
    )
    assert ("begin_request", [5, 6]) in log


def test_pooled_chunks_park_the_ple_carry_after_every_non_last_chunk_only(monkeypatch):
    monkeypatch.setenv("QWEN4_CHUNKED_PREFILL", "1")
    monkeypatch.setattr(persist_guard, "POOLED", [False])
    log = []
    be = sp4.Sp4Backend([_pool_view(log)], devices=4, resolve_mesh=object())
    be.begin("b")
    monkeypatch.setattr(sp4, "chunk_body", lambda *a, **k: iter(()))
    monkeypatch.setattr(sp4, "drive_mesh", lambda gen, resolve: None)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks

    plan = plan_chunks(9000, 4096)
    for c in plan:
        be.run_chunk(SimpleNamespace(user=0), SimpleNamespace(chunk=c))
    assert log.count("park") == len(plan) - 1  # the last chunk's window goes straight to the hand-off


def test_the_unpooled_backend_is_the_old_begin(monkeypatch):
    monkeypatch.delenv("QWEN4_CHUNKED_PREFILL", raising=False)
    monkeypatch.setattr(persist_guard, "POOLED", [False])
    log = []
    be = sp4.Sp4Backend([_pool_view(log)], devices=4, resolve_mesh=object())
    be.begin("b")
    assert be.pool is None and log.count("alloc") == 2 and "pool_state" not in log and persist_guard.POOLED[0] is False


def test_a_pooled_replay_between_chunks_is_not_a_late_allocation(monkeypatch):
    monkeypatch.setattr(persist_guard, "LATE", [])
    persist_guard.request_begin()
    try:
        monkeypatch.setattr(persist_guard, "POOLED", [False])
        persist_guard.replay()
        assert persist_guard.LATE and persist_guard.LATE[0][0].startswith(
            "decode trace replay"
        )  # unpooled carries: the old tripwire
        persist_guard.LATE.clear()
        monkeypatch.setattr(persist_guard, "POOLED", [True])
        persist_guard.replay()
        assert persist_guard.LATE == []
    finally:
        persist_guard.request_end()


def test_eval22_foreign_chunk_first_shape_is_not_billed_as_a_repeat_leak(monkeypatch):
    """eval22 (D-811): (lane 1, n 486) repeated and 'grew' +16384 B/bank because chunks of OTHER in-flight requests (new (start, end) shapes) ran since the previous mark.  Under QWEN4_SPEC_CHUNKED_PREFILL=1
    that is a first-use warning; a repeat with only already-seen chunk shapes that grows is still a leak; flag off = old behaviour.
    """
    for flag, excused in (("1", True), ("0", False)):
        monkeypatch.setenv(persist_guard.CHUNKED_ENV, flag)
        persist_guard.LATE.clear(), persist_guard.FIRST_USE.clear()
        seq = iter([(100, 1), (110, 1), (130, 1), (140, 1), (150, 1)])
        st = persist_guard.Steady(lambda: next(seq))
        k = (1, 486, ((0, 486),))
        st.mark("r")  # baseline
        st.note_chunk((0, 486))
        st.mark("r", k)  # first use: +10 warning
        st.note_chunk((131072, 135168))  # another request's chunk, first time
        st.mark("r", k)  # repeat, +20
        assert (persist_guard.LATE == []) is excused
        st.note_chunk((0, 486)), st.note_chunk((131072, 135168))  # nothing new ran
        st.mark("r", k)  # repeat, +10: a leak either way
        assert len(persist_guard.LATE) == (1 if excused else 2)
