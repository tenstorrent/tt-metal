# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the A12 hook of the plugin adapter (``_bind_and_prefill``) with an e4m3 draft chain.  The adapter is UNCHANGED by the e4m3 form: ``draft_zero.DraftZero`` picks ``DraftZeroE4M3`` from the chain's pool format, so
flag ON + e4m3 is the same hook calling the e4m3 writer: built (zero source allocated) in ``__init__``, then per admission ``reserve`` -> the W2 calls (``ceil(rows / 4096) + 1``, ``kv_quant_rows`` faked at the module boundary) -> the
first prefill chunk, inside the prefill failure handling; flag OFF = the old sequence and not one W2 call; the static slab has no e4m3 form (the construction is refused).  The device form is ``test_draft_zero_e4m3_no_device.py``."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.tests import draft_zero_e4m3_fakes as fx  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero_e4m3 as e4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402

B, CONTEXT = 4, 1024
IDS = list(range(1, 21))
ROWS = (-(-(CONTEXT + 2) // 128)) * 128  # the pages the adapter reserves per admission: 9 x 128 = 1152 rows


def make(monkeypatch, paged=True, pages=None, ksplit=False):
    """The toy adapter over an e4m3 draft chain; reserve / release / prefill / driver release / W2 calls land in ONE event list."""
    rig = fx.Rig(monkeypatch, ksplit=ksplit, ctx=CONTEXT + 128, build_dz=False)
    ev = []
    model = fk.FakeMtp(B, CONTEXT)
    model.layers, model.draft, model.paged = rig.model.layers, rig.model.draft, rig.pg if paged else None
    pg = rig.pg
    if pages:
        for p in pg.pools:
            p.free = p.free[:pages]
    for name in ("reserve", "release"):
        f = getattr(pg, name)

        def wrapped(*a, f=f, name=name):
            r = f(*a)
            ev.append((name, a[0], tuple(r)))
            return r

        setattr(pg, name, wrapped)
    fail = set()

    def w2(source, ids, pool, *, t_real, lane=0, **kw):
        ev.append(("w2", t_real, lane))
        if "w2" in fail:
            raise RuntimeError("w2 failed")
        return rig.w2(source, ids, pool, t_real=t_real, lane=lane, **kw)

    monkeypatch.setattr(kqr, "kv_quant_rows", w2)
    drv = fk.FakeDriver(model)
    f = drv.prefill_forward

    def prefill(ids, tag, user=None, **kw):
        hook = kw.pop(
            "on_reserve", None
        )  # the driver's admission hook: after the pages are mapped, before the first chunk (``PrefillDriver.prefill_forward``)
        if hook is not None:
            hook(SimpleNamespace(user=user), pg.take_fresh(user))
        ev.append(("prefill", user))
        return f(ids, tag, user=user, **kw)

    drv.prefill_forward = prefill
    r = drv.release
    drv.release = lambda tag: (ev.append(("driver_release",)), r(tag))[1]

    def build():
        return ad.Qwen4MTPForCausalLM(model, drv, rig.io, B, CONTEXT, mrope=True, ms_cls=None)

    return build, rig, ev, fail


def scenario(a):
    a._bind_and_prefill(0, IDS)
    a._bind_and_prefill(3, IDS)
    a._release_lane(0)
    a._bind_and_prefill(0, IDS)


def n_w2(ev):
    return len([e for e in ev if e[0] == "w2"])


def test_flag_off_is_the_old_sequence_and_no_w2_call(monkeypatch):
    monkeypatch.delenv(ad.DRAFT_ZERO_ENV, raising=False)
    build, rig, ev, _ = make(monkeypatch)
    a = build()
    scenario(a)
    assert [e[0] for e in ev] == [
        "reserve",
        "prefill",
        "reserve",
        "prefill",
        "release",
        "driver_release",
        "reserve",
        "prefill",
    ]
    assert a._dz is None and rig.w2.calls == [] and rig.io.reps == []


def test_flag_on_builds_the_e4m3_writer_in_init_and_calls_it_between_reserve_and_prefill(monkeypatch):
    monkeypatch.delenv(ad.DRAFT_ZERO_ENV, raising=False)
    off_build, _, off, _ = make(monkeypatch)
    scenario(off_build())
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    build, rig, on, _ = make(monkeypatch)
    a = build()
    assert type(a._dz) is e4.DraftZeroE4M3 and len(rig.io.reps) == 1  # the persistent zero source: allocated at attach
    scenario(a)
    assert len(rig.io.reps) == 1  # ... and never again
    assert [e for e in on if e[0] != "w2"] == off  # everything else: the old sequence, event for event
    assert n_w2(on) == 3 * 2  # three admissions x (one chunk of ROWS rows + the draft page)
    for i, e in enumerate(on):
        if e[0] != "prefill":
            continue
        lane, user = e[1], e[1] % (B // 2)
        assert on[i - 3][0] == "reserve" and on[i - 3][1] == lane  # reserve -> W2 chunk -> W2 draft page -> prefill
        assert on[i - 2] == ("w2", ROWS, user) and on[i - 1] == ("w2", 128, user)  # pair-local lane
    assert [c.tp for c in rig.w2.calls] == [4096] * 6


def test_a_failing_zero_is_a_failing_prefill_pages_released_prefill_never_ran(monkeypatch, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    build, rig, ev, fail = make(monkeypatch)
    a = build()
    fail.add("w2")
    free = [len(p.free) for p in rig.pg.pools]
    with expect_error(RuntimeError, "w2 failed"):
        a._bind_and_prefill(2, IDS)
    assert [len(p.free) for p in rig.pg.pools] == free and not a._tags and ("prefill", 2) not in ev
    assert [e[0] for e in ev] == ["reserve", "w2", "release"]


def test_a_pool_full_never_reaches_the_zero_and_nothing_is_zeroed_at_release(monkeypatch, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    build, rig, ev, _ = make(monkeypatch, pages=9)  # one request's pages per pair
    a = build()
    a._bind_and_prefill(0, IDS)
    done = n_w2(ev)
    assert done == 2
    with expect_error(ad.Qwen4RequestError, "no KV pages"):
        a._bind_and_prefill(1, IDS)  # lane 1 = pair 0 too
    assert n_w2(ev) == done
    a._release_lane(0)
    assert n_w2(ev) == done and ev[-2:] == [("release", 0, ev[-2][2]), ("driver_release",)]


def test_the_static_slab_has_no_e4m3_form_and_the_adapter_refuses_to_build(monkeypatch, expect_error):
    monkeypatch.setenv(ad.DRAFT_ZERO_ENV, "1")
    build, rig, ev, _ = make(monkeypatch, paged=False)
    with expect_error(ValueError, "needs the paged pool"):
        build()
