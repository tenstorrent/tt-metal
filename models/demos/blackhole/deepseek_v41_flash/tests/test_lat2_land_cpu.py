# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks (no device) of the lat2 'land' wiring.

DSV41_QKH_KVFUSE: ``_qkv_q_paged`` sets ``_qk_defer`` only for the ``_qkv_q`` call; ``_paged_attend`` runs the fused op for a Deferred q,
qk_heads + the stock KV step when the fused op is not covered, and the stock KV step alone for a plain q, with the same KV-step
arguments in all three cases. ``ttnn.reshape`` (the first op after the KV step) is replaced to stop the call there.
DSV41_S2_POST: ``sdpa2.post_ok`` is off by default and never takes a T that rope_concat runs unfused (T > 8 and T % 8 != 0).
"""
import types

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.deepseek_v41_flash.tt import attn_pre as AP
from models.demos.blackhole.deepseek_v41_flash.tt import paged_attention as PA
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

KW_REF = dict(ring_base=1003, layer_key=3, ratio=2, src_off=64, topk_out=640, ring_rows=160, nq=4)


class _Stop(Exception):
    pass


class _KV:
    pool, page_table, ring_rows = "POOL", "PT", 160

    def ring_base(self, s):
        return 1000 + s


@pytest.fixture
def wired(monkeypatch):
    calls, seen, fused_ret = [], {}, {"v": None}

    def fused(d, pool, lat, pos, pt, ids, **kw):
        calls.append(("fused", d.kvn, pool, lat, pos, pt, ids, kw))
        return fused_ret["v"]

    def stock(pool, q, lat, pos, pt, ids, **kw):
        calls.append(("stock", q, pool, lat, pos, pt, ids, kw))
        return "IDX_S"

    def qk_heads(kvn, q, ch, sh, T):
        calls.append(("qk_heads", kvn, q, ch, sh, T))
        return "QROT_RUN"

    def stop(q, *a, **k):
        seen["q"] = q
        raise _Stop

    monkeypatch.setattr(QKF, "qkh_kv_step", fused)
    monkeypatch.setattr(P, "paged_kv_step", stock)
    monkeypatch.setattr(AP, "qk_heads", qk_heads)
    monkeypatch.setattr(ttnn, "reshape", stop)

    class Layer(PA._PagedMixin):
        T, ring_slot, nq, kv = 8, 3, 4, _KV()

        def _qkv_q(self, x, st):
            seen["defer"] = getattr(self, "_qk_defer", False)
            return QKF.Deferred("KVN", "Q", "CH", "SH", 8) if seen["defer"] else "QROT_STOCK"

    def run(flag, ret):
        monkeypatch.setenv("DSV41_QKH_KVFUSE", flag)
        fused_ret["v"] = ret
        calls.clear()
        seen.clear()
        lay = Layer()
        q = lay._qkv_q_paged(None, {"pos": "POS", "topk_ids": "IDS"})
        after = getattr(lay, "_qk_defer", None)
        stopped = False
        try:  # the replaced ttnn.reshape ends the call right after the KV step
            lay._paged_attend(q, "LAT", {"pos": "POS", "topk_ids": "IDS"}, 2, 64, 640)
        except _Stop:
            stopped = True
        assert stopped, "_paged_attend returned without reaching ttnn.reshape"
        return types.SimpleNamespace(calls=list(calls), seen=dict(seen), after=after)

    return run


def test_qkh_kvfuse_off_runs_stock_kv_step(wired):
    r = wired("0", None)
    assert r.seen["defer"] is False and r.after is False
    assert [c[0] for c in r.calls] == ["stock"]
    assert (
        r.calls[0][1] == "QROT_STOCK"
        and r.calls[0][2:7] == ("POOL", "LAT", "POS", "PT", "IDS")
        and r.calls[0][7] == KW_REF
    )
    assert r.seen["q"] == "QROT_STOCK"


def test_qkh_kvfuse_on_runs_fused_op(wired):
    r = wired("1", ("QROT_F", "IDX_F"))
    assert r.seen["defer"] is True and r.after is False
    assert [c[0] for c in r.calls] == ["fused"]
    assert r.calls[0][1:7] == ("KVN", "POOL", "LAT", "POS", "PT", "IDS") and r.calls[0][7] == KW_REF
    assert r.seen["q"] == "QROT_F"


def test_qkh_kvfuse_not_covered_falls_back_to_stock_pair(wired):
    r = wired("1", None)
    assert [c[0] for c in r.calls] == ["fused", "qk_heads", "stock"]
    assert r.calls[1][1:] == ("KVN", "Q", "CH", "SH", 8)
    assert r.calls[2][1] == "QROT_RUN" and r.calls[2][7] == KW_REF
    assert r.seen["q"] == "QROT_RUN"


@pytest.mark.parametrize("S", [1, 4, 6, 8, 12, 16, 24, 32])
def test_s2_post_ok(monkeypatch, S):
    ckc = types.SimpleNamespace(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    monkeypatch.delenv("DSV41_S2_POST", raising=False)
    assert not S2.post_ok(S, ckc)
    monkeypatch.setenv("DSV41_S2_POST", "1")
    assert S2.post_ok(S, ckc) == (S <= 8 or S % 8 == 0)
    assert not S2.post_ok(S, types.SimpleNamespace(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True))
    assert not S2.post_ok(S, types.SimpleNamespace(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False))
