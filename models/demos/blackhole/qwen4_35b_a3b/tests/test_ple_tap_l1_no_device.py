# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""U1 (D-301 / D-302) host checks, no device: ``QWEN4_PLE_TAP_L1`` moves ONLY the ``multiply`` output of ``PleLaneRing.tap`` (the 4.7 MB [9,4,32,2048] product) from DRAM to L1.  Flag off = the base call
sequence exactly (same ops, same order, same memory configs); flag on = the same sequence with the product in L1, the ``sum`` output still in DRAM; read once per ring construction; ``PleLaneRingK`` (k >= 2) never reads it;
the default lever sets turn it on only for the V2 ring round at k = 1, B = 4 | 8 | 16 (D-310 default flip).  Placement changes no value (the ops are the same), so the flag is bit-identical by construction; the silicon gate (P-trace median, tokens) is ``e2e/u1_window.sh``.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> python -m pytest tests/test_ple_tap_l1_no_device.py --confcutdir=tests
"""

import os
from pathlib import Path

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2 as mv
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_vk

FLAG = "QWEN4_PLE_TAP_L1"
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


class Rec:
    """Records every ttnn call ``tap`` / ``stash`` makes; tensors are strings (product n = ``prodN``, sum n = ``gN``)."""

    def __init__(self, monkeypatch):
        self.calls, self.nm, self.ns = [], 0, 0
        monkeypatch.setattr(mv, "_dev", lambda mesh, t, mc=DRAM: f"dev{tuple(t.shape)}")
        monkeypatch.setattr(mv.ttnn, "multiply", self.multiply)
        monkeypatch.setattr(mv.ttnn, "sum", self.sum)
        monkeypatch.setattr(mv.ttnn, "deallocate", lambda t: self.calls.append(("deallocate", t)))

    def multiply(self, a, b, **kw):
        self.calls.append(("multiply", a, b, kw))
        self.nm += 1
        return f"prod{self.nm - 1}"

    def sum(self, a, *args, **kw):
        self.calls.append(("sum", a, args, kw))
        self.ns += 1
        return f"g{self.ns - 1}"


def _taps(monkeypatch, env):
    monkeypatch.delenv(FLAG, raising=False)
    if env is not None:
        monkeypatch.setenv(FLAG, env)
    rec = Rec(monkeypatch)
    ring = mv.PleLaneRing(None, 4)
    rec.calls.clear()
    out = [ring.tap(j) for j in range(3)]
    return ring, rec.calls, out


def _base(ring, mem):
    """The calls of ``tap`` 0..2 as the base tree (c12031c2ab0) makes them, written out literally: multiply (ring, this tap's mask) -> sum over slots, DRAM -> deallocate the product."""
    exp = []
    for j in range(3):
        exp += [
            ("multiply", ring.ring, ring.tap_masks[0][j], dict(memory_config=mem)),
            ("sum", f"prod{j}", (), dict(dim=0, keepdim=True, memory_config=DRAM)),
            ("deallocate", f"prod{j}"),
        ]
    return exp


@pytest.mark.parametrize("env", [None, "", "0", "true", "2", " 1"])
def test_flag_reads_literal_one_only(monkeypatch, env):
    monkeypatch.delenv(FLAG, raising=False)
    if env is not None:
        monkeypatch.setenv(FLAG, env)
    assert mv.ple_tap_mem() == DRAM


def test_flag_one_is_l1(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert mv.ple_tap_mem() == L1 and mv.ple_tap_mem() != DRAM


def test_off_is_the_base_call_sequence(monkeypatch):
    ring, calls, out = _taps(monkeypatch, None)
    assert ring.tap_mem == DRAM
    assert calls == _base(ring, DRAM)  # exactly the base ops, order and memory configs
    assert out == ["g0", "g1", "g2"] and ring._tmp == out  # the three sums wait for ``stash``


def test_on_moves_only_the_product(monkeypatch):
    ring_off, off, _ = _taps(monkeypatch, "0")
    ring_on, on, out = _taps(monkeypatch, "1")
    assert ring_off.tap_mem == DRAM and ring_on.tap_mem == L1
    assert off == _base(ring_off, DRAM)
    assert on == _base(ring_on, L1)  # the same sequence, only the multiply's memory config differs
    assert [c for c in on if c[0] != "multiply"] == [c for c in off if c[0] != "multiply"]
    assert all(c[3] == dict(memory_config=L1) for c in on if c[0] == "multiply")
    assert all(c[3]["memory_config"] == DRAM for c in on if c[0] == "sum")  # the 0.5 MB sum stays in DRAM
    assert ring_on._tmp == out and ring_on.call == 0


def test_read_once_per_construction(monkeypatch):
    """An env flip after the ring is built changes nothing (the eager pass and the captures of a stage must agree)."""
    ring, _, _ = _taps(monkeypatch, "1")
    monkeypatch.setenv(FLAG, "0")
    assert ring.tap_mem == L1
    rec = Rec(monkeypatch)
    ring.tap(0)
    assert rec.calls[0][3] == dict(memory_config=L1)
    monkeypatch.delenv(FLAG)
    ring2 = mv.PleLaneRing(None, 4)
    assert ring2.tap_mem == DRAM and ring.tap_mem == L1


def test_k_ring_stays_in_dram(monkeypatch):
    """``PleLaneRingK`` (k >= 2, never measured) has its own constructor: the flag does not reach it, its taps are the base DRAM form."""
    monkeypatch.setenv(FLAG, "1")
    rec = Rec(monkeypatch)
    for k in (2, 3):
        ring = mtp_vk.PleLaneRingK(None, 4, k)
        assert ring.tap_mem == DRAM
        rec.calls.clear()
        ring.call = 0
        ring.tap(0)
        assert rec.calls[0][3] == dict(memory_config=DRAM)
    ring = mtp_vk.PleLaneRingK(None, 4, 3)
    ring.call = 3
    assert ring.tap(2) is ring.stash_buf[0]  # the same-round tap is untouched


def test_default_is_the_v2_ring_k1_b4_b8_b16_set_only(monkeypatch):
    """D-310 default flip: ``apply_lever_defaults`` sets the flag ONLY through ``U1_LEVER`` (the base lever tables never name it) and ONLY for v2 + ring at k = 1, B in (4, 8, 16); every other (B, v2, ring, k) leaves it unset.
    The full matrix of the on-set is in tests/test_model_no_device.py::test_u1_ple_tap_l1_default_is_b4_b8_b16_v2_ring_k1_only.
    """
    assert M.U1_LEVER == (FLAG, "1") and M.U1_LIVE == (4, 8, 16)
    assert FLAG not in [
        n for n, _ in (*M.LEVER_DEFAULTS, *M.HC_LEVERS, M.V2_ABSORB_LEVER, M.QSA_LL_LEVER, *M.STACK_LEVERS, M.F1_LEVER)
    ]
    monkeypatch.setattr(
        os, "environ", os.environ.copy()
    )  # apply_lever_defaults writes os.environ: keep it out of the other tests
    for live in (1, 2, 4, 5, 8, 12, 16, 32):
        for v2 in (False, True):
            for ring in (False, True):
                for k in ("1", "2", "3"):
                    monkeypatch.delenv(FLAG, raising=False)
                    monkeypatch.setenv("QWEN4_MTP_K", k)
                    on = M.apply_lever_defaults(live, v2=v2, ring=ring)
                    want = v2 and ring and k == "1" and live in (4, 8, 16)
                    assert (os.environ.get(FLAG) == "1") == want and (f"{FLAG}=1" in on) == want, (live, v2, ring, k)


def test_default_reaches_the_ring_the_model_builds(monkeypatch):
    """The demo order (D-226 / D-310): ``apply_lever_defaults`` first, the model (and so ``PleLaneRing``) built after: in scope the ring taps into L1, ``=0`` and out-of-scope configurations keep DRAM, an explicit 1 works anywhere."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for live, v2, ring, env, want in (
        (4, True, True, None, L1),
        (8, True, True, None, L1),
        (16, True, True, None, L1),
        (4, True, True, "0", DRAM),
        (2, True, True, None, DRAM),
        (4, True, False, None, DRAM),
        (4, False, True, None, DRAM),
        (32, True, True, None, DRAM),
        (2, True, True, "1", L1),
        (4, False, False, "1", L1),
    ):
        monkeypatch.delenv(FLAG, raising=False)
        monkeypatch.delenv("QWEN4_MTP_K", raising=False)
        if env is not None:
            monkeypatch.setenv(FLAG, env)
        M.apply_lever_defaults(live, v2=v2, ring=ring)
        Rec(monkeypatch)
        assert mv.PleLaneRing(None, live).tap_mem == want, (live, v2, ring, env)


def test_source_shape():
    """The whole flag: one env read, one class default, one use in ``tap`` (the ``sum`` keeps DRAM), one phase line; the only other site is the default table in ``ttnn/model.py`` (``U1_LEVER``); no other site reads or sets it."""
    pkg = Path(mv.__file__).parent
    src = (pkg / "mtp_v2.py").read_text()
    assert src.count("QWEN4_PLE_TAP_L1") == 3  # ple_tap_mem(): docstring + the read, and the class-default comment
    assert src.count("self.tap_mem = ple_tap_mem()") == 1 and "memory_config=self.tap_mem)" in src
    assert "g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)" in src
    assert 'phase("ple_tap_mem"' in src
    for f in pkg.rglob("*.py"):
        if (
            f.name == "model.py" and f.parent.name == "ttnn"
        ):  # the default (D-310) lives here and only here: the lever table
            assert (
                'U1_LEVER = ("QWEN4_PLE_TAP_L1", "1")' in f.read_text() and "env.setdefault(*U1_LEVER)" in f.read_text()
            )
        elif f.name != "mtp_v2.py":
            assert "QWEN4_PLE_TAP_L1" not in f.read_text(), f
