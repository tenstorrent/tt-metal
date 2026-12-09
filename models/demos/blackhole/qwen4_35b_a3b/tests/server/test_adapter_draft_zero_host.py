# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the A12 (D-551) hook of the plugin adapter (``_bind_and_prefill``): flag OFF is the old sequence of events and not one ttnn op (and ``draft_zero`` is never constructed); flag ON adds exactly one ``zero_lane``
call per admission, after the pages are reserved and before the first prefill chunk, with the pages ``reserve`` returned, inside the failure handling of the prefill, never at release."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dzm  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import reserved_pages  # noqa: E402

B, CONTEXT, H, POOL_USERS = 8, 1024, 4, 8
IDS = list(range(1, 21))


class Log(list):
    pass


def make(paged=True, pages=None):
    """The toy adapter; every reserve / release / prefill / driver release lands in ONE event list."""
    ev = Log()
    model = fk.FakeMtp(B, CONTEXT)
    pg = None
    if paged:
        pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=CONTEXT + 128, pages_per_pair=pages)
        model.paged = pg
        for name in ("reserve", "release"):
            f = getattr(pg, name)

            def wrapped(*a, f=f, name=name):
                r = f(*a)
                ev.append((name, a[0], tuple(r)))
                return r

            setattr(pg, name, wrapped)
    drv = fk.FakeDriver(model)
    f = drv.prefill_forward

    def prefill(ids, tag, user=None, **kw):
        hook = kw.pop(
            "on_reserve", None
        )  # the driver's A12 hook: after the pages are mapped, before the first chunk (``PrefillDriver.prefill_forward``)
        if hook is not None:
            hook(SimpleNamespace(user=user), pg.take_fresh(user) if pg is not None else None)
        ev.append(("prefill", user))
        if user in drv.fail:
            raise RuntimeError("device error")
        return f(ids, tag, user=user, **kw)

    drv.prefill_forward, drv.fail = prefill, set()
    r = drv.release
    drv.release = lambda tag: (ev.append(("driver_release",)), r(tag))[1]
    a = ad.Qwen4MTPForCausalLM(model, drv, None, B, CONTEXT, mrope=True, ms_cls=None)
    return a, pg, drv, ev


def scenario(a, drv, expect_error):
    a._bind_and_prefill(0, IDS)
    a._bind_and_prefill(5, IDS)
    a._release_lane(0)
    a._bind_and_prefill(0, IDS)
    drv.fail.add(1)
    with expect_error(RuntimeError, "device error"):
        a._bind_and_prefill(1, IDS)


@pytest.fixture
def rec(monkeypatch):
    """A recording stand-in for ``draft_zero.DraftZero`` (the device form is the other test files' business)."""

    class Rec:
        events, inits, warms, fail = None, [], [0], ()

        def __init__(self, model, io, lanes_per_pair=None):
            Rec.inits.append((model, io, lanes_per_pair))

        def warm(self):
            Rec.warms[0] += 1
            return 0

        def zero_lane(self, lane, new):
            Rec.events.append(("zero", lane, None if new is None else tuple(new)))
            if lane in Rec.fail:
                raise RuntimeError("zero failed")
            return 0

    Rec.inits, Rec.warms = [], [0]
    monkeypatch.setattr(dzm, "DraftZero", Rec)
    return Rec


@pytest.fixture
def no_ttnn(monkeypatch):
    """Flag off must not issue one ttnn op."""

    def boom(*a, **k):
        raise AssertionError("a ttnn op was issued with QWEN4_DRAFT_ZERO off")

    for name in ("slice", "from_torch", "embedding", "multiply", "add", "to_layout", "reshape", "deallocate", "zeros"):
        monkeypatch.setattr(ttnn, name, boom, raising=False)
    monkeypatch.setattr(ttnn.experimental, "slice_write", boom, raising=False)


def test_flag_off_is_the_old_event_sequence_and_touches_neither_draft_zero_nor_ttnn(
    monkeypatch, rec, no_ttnn, expect_error
):
    monkeypatch.delenv(ad.DRAFT_ZERO_ENV, raising=False)
    a, pg, drv, ev = make()
    rec.events = ev
    scenario(a, drv, expect_error)
    assert [e[0] for e in ev] == [
        "reserve", "prefill", "reserve", "prefill", "release", "driver_release", "reserve", "prefill", "reserve", "prefill", "release",
    ]  # fmt: skip
    assert a._dz is None and rec.inits == [] and rec.warms == [0]
    assert not [e for e in ev if e[0] == "zero"]


def test_flag_off_with_the_static_slab_is_the_old_sequence_too(monkeypatch, rec, no_ttnn, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "0")
    a, pg, drv, ev = make(paged=False)
    rec.events = ev
    scenario(a, drv, expect_error)
    assert [e[0] for e in ev] == ["prefill", "prefill", "driver_release", "prefill", "prefill"]
    assert a._dz is None and rec.inits == []


@pytest.mark.parametrize("paged", [True, False])
def test_flag_on_adds_only_the_zero_call_between_reserve_and_prefill(monkeypatch, rec, expect_error, paged):
    monkeypatch.delenv(ad.DRAFT_ZERO_ENV, raising=False)
    a0, _, drv0, off = make(paged)
    scenario(a0, drv0, expect_error)
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    a1, _, drv1, on = make(paged)
    rec.events = on
    assert (
        rec.warms == [1] and rec.inits[0][2] == B // 2 and rec.inits[0][0] is a1.model
    )  # built once, warmed in __init__
    scenario(a1, drv1, expect_error)
    assert [e for e in on if e[0] != "zero"] == off  # everything else is the old sequence, event for event
    zeros = [i for i, e in enumerate(on) if e[0] == "zero"]
    assert len(zeros) == 4  # one per admission (the failing prefill included)
    for i in zeros:
        lane = on[i][1]
        assert on[i + 1] == ("prefill", lane)  # directly before the first prefill chunk
        if paged:
            assert (
                on[i - 1][0] == "reserve" and on[i - 1][1] == lane and on[i][2] == on[i - 1][2]
            )  # with exactly reserve()'s return
        else:
            assert on[i][2] is None


def test_the_zero_is_inside_the_failure_handling_and_a_pool_full_never_reaches_it(monkeypatch, rec, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    a, pg, drv, ev = make()
    rec.events, rec.fail = ev, {2}
    free = [len(p.free) for p in pg.pools]
    with expect_error(RuntimeError, "zero failed"):
        a._bind_and_prefill(2, IDS)
    assert (
        [len(p.free) for p in pg.pools] == free and not a._tags and ("prefill", 2) not in ev
    )  # pages back, prefill never ran
    assert [e[0] for e in ev] == ["reserve", "zero", "release"]
    # pool exhausted: the request error comes before any zero
    one_lane = -(-(CONTEXT + 2) // 128)
    a, pg, drv, ev = make(pages=reserved_pages(POOL_USERS) + one_lane)
    rec.events, rec.fail = ev, ()
    a._bind_and_prefill(0, IDS)
    with expect_error(ad.Qwen4RequestError, "no KV pages"):
        a._bind_and_prefill(1, IDS)  # lane 1 = pair 0 too
    assert [e[0] for e in ev] == ["reserve", "zero", "prefill"]  # (the failing reserve logs nothing)


def test_nothing_is_zeroed_at_release_or_by_a_decode_round(monkeypatch, rec, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    a, pg, drv, ev = make()
    rec.events = ev
    a._bind_and_prefill(0, IDS)
    n = len([e for e in ev if e[0] == "zero"])
    a._release_lane(0)
    assert len([e for e in ev if e[0] == "zero"]) == n and ev[-2:] == [("release", 0, ev[-2][2]), ("driver_release",)]
