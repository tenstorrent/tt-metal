# pone hang track (relpf/pone/audit_hang.md): G0 CPU tests of the combine relay protocol model
# (combine_relay_race_model.py: every port core of a FABRIC_1D_RING mesh, back-to-back calls, random delays).
#  - today's kernel (relay slot flags cleared after wait_released + conn.open, by the relay port) loses landed relay
#    slots and hangs with the pm8 signature (relay heads empty, sources' rings full);
#  - the fix (DS41_COMBINE_RELAY_ZERO_FIRST: cleared before the zero gate's count-in) never does, over meshes, links,
#    depths 1-16, X / Y first and slow-start tails;
#  - the model catches deliberate protocol breaks (credit before the flush, FIN without the atomic barrier).
# No device, no ttnn.
import importlib.util
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "combine_relay_race_model", os.path.join(os.path.dirname(__file__), "combine_relay_race_model.py")
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)


def _run(**kw):
    return model.campaign(model.config(**kw))


def test_late_clear_loses_relay_slots_and_hangs():
    res, kinds, st, lost_hangs, hangs = _run(fix="none", R=4, C=8, depth=9, seeds=3, calls=2, p_slow_dram=0.05)
    assert hangs >= 1 and lost_hangs == hangs, (res, kinds)
    assert kinds["LOST_SLOT"] >= 1 and kinds["EARLY_STATE_WRITE"] == 0, kinds


@pytest.mark.parametrize(
    "kw",
    [
        dict(R=4, C=8, depth=9),
        dict(R=4, C=8, depth=4),
        dict(R=4, C=8, depth=1, rows=24),
        dict(R=4, C=8, depth=2, headers=4, rows=24),
        dict(R=8, C=4, depth=16),
        dict(R=8, C=4, depth=4, yfirst=True),
        dict(R=4, C=4, L=1, depth=3, rows=30),
        dict(R=4, C=8, depth=9, p_slow_dram=0.2, p_slow_open=0.1, slow_dram_us=80.0),
    ],
)
def test_zero_first_never_loses_a_slot(kw):
    res, kinds, st, _, _ = _run(fix="zero_first", seeds=4, calls=3, **kw)
    assert res == {"OK": 4} and not kinds, (res, kinds)
    assert st["relayed"] == st["forwarded"] > 0 and st["slot_write_before_zeroing"] == 0


@pytest.mark.parametrize(
    "mut, expect",
    [("release_before_flush", "SLOT_REUSED_BEFORE_READ"), ("no_atomic_barrier", "LATE_WRITE")],
)
def test_model_catches_protocol_breaks(mut, expect):
    res, kinds, _, _, _ = _run(fix="zero_first", mut=mut, depth=2, seeds=3, calls=2, read_us=3.0)
    assert kinds[expect] >= 1, (res, kinds)


def test_no_clear_takes_stale_descriptors():
    res, kinds, _, _, _ = _run(fix="nozero", seeds=2, calls=3, p_garbage=0.5)
    assert kinds["STALE_SLOT"] >= 1, (res, kinds)
