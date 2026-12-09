# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: ``QWEN4_VERDICT_ADVANCE`` S1 (b5-model, VERDICT_ADVANCE_DESIGN.md; ``fused/verdict_advance`` + the ``MtpV2Model`` integration), no device.

* the golden model of P1 == the HOST path's own formulas / classes (``generate_mtp`` acc / where / pos, ``upload_ids``' ids row, ``GdnCommit.set_accept``, ``PleLaneRing._onehot``): the bytes the device
  must write are exactly the bytes the host writes today;
* flag parsing, refusals (A7), the fallback and the STRICT raise;
* the round / commit sequence on stubs (A2 / A4): after the seed the host uploads nothing the device wrote; forced / host-committed rounds re-seed; one commit per round;
* the CHECK-mode comparison and the ``pos_dev`` identity check catch every single corrupted buffer on every device (the negative controls).

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<tt_metal>/tt_metal/soc_descriptors/../../tests/.../blackhole_P150.yaml env -u TT_VISIBLE_DEVICES \
        python -m pytest --confcutdir=tests tests/test_verdict_advance_no_device.py
"""

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import GdnCommit
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import RoundOut
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import ChipMismatch, MtpV2Model, PleLaneRing

V = 1000
VOCAB = 248320


# ---- flags ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_flag_parsing(monkeypatch, expect_error):
    monkeypatch.delenv(va.ENV, raising=False)
    assert va.level() == 0  # default OFF
    for v in "012":
        monkeypatch.setenv(va.ENV, v)
        assert va.level() == int(v)
    for bad in ("3", "on", "", "-1", "1.0"):
        monkeypatch.setenv(va.ENV, bad)
        with expect_error(ValueError):
            va.level()
    monkeypatch.delenv(va.CHECK_ENV, raising=False)
    monkeypatch.delenv(va.STRICT_ENV, raising=False)
    assert not va.check_enabled() and not va.strict()
    monkeypatch.setenv(va.CHECK_ENV, "1")
    monkeypatch.setenv(va.STRICT_ENV, "1")
    assert va.check_enabled() and va.strict()


def test_static_l1_budget():
    assert (
        va.l1_bytes() == 1024 + 9 * 2048 + 64 == 19520
    )  # one scratch CB; the CB end stays far below the 1.5 MB L1 and below 100 KB


# ---- P1 golden == the host path -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _rows(rng, B, p_acc):
    """One round of device rows + the ids / positions it was fed: (x, d, y0, y1, d0, d1, pos)."""
    x, d = rng.integers(0, VOCAB, B), rng.integers(0, VOCAB, B)
    y0, y1, d0, d1 = (rng.integers(0, VOCAB, B) for _ in range(4))
    hit = rng.random(B) < p_acc
    y0 = np.where(hit, d, y0)  # accepted lanes: the verdict equals the draft that was fed
    pos = rng.integers(0, 4000, B)
    return x, d, y0, y1, d0, d1, pos


def _fp32_rows(B, a, b):
    row = np.zeros(32, dtype=np.float32)
    row[:B], row[B : 2 * B] = a, b
    return row


@pytest.mark.parametrize("B", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seed", range(6))
def test_p1_golden_is_the_host_path(B, seed):
    rng = np.random.default_rng(1000 * B + seed)
    x, d, y0, y1, d0, d1, pos = _rows(rng, B, p_acc=[0.0, 0.3, 0.5, 1.0, 0.7, 0.5][seed])
    ids_row = va.host_ids_row(x, d, B)
    g = va.p1_golden(
        _fp32_rows(B, y0, y1), _fp32_rows(B, d0, d1), ids_row, np.pad(pos, (0, 32 - B)), B, B, max_pos=10**6
    )

    # the host path of ``generate_mtp`` (verbatim formulas)
    ro = RoundOut(*(torch.as_tensor(v, dtype=torch.int64) for v in (y0, y1, d0, d1)), 0.0, False)
    dt = torch.as_tensor(d, dtype=torch.int64)
    acc = (ro.y0 == dt).numpy()
    adv = 1 + acc.astype(np.int64)
    at = torch.as_tensor(acc)
    nx, nd, npos = torch.where(at, ro.y1, ro.y0), torch.where(at, ro.d1, ro.d0), pos + adv

    assert np.array_equal(g["acc"], acc)
    assert np.array_equal(g["pos"][:B].astype(np.int64), npos) and not g["pos"][B:].any()
    # ids4: ``round`` uploads ``ids`` = zeros(users) with ids[:B] = x, ids[B:2B] = d into every stream row
    ids = torch.zeros(32, dtype=torch.int64)
    ids[:B], ids[B : 2 * B] = nx, nd
    assert g["ids4"].shape == (4, 32) and all(np.array_equal(r, ids.numpy().astype(np.uint32)) for r in g["ids4"])
    assert np.array_equal(va.host_ids_row(nx, nd, B), g["ids4"][0])
    # the commit table words: ``GdnCommit.set_accept``
    gc = GdnCommit.__new__(GdnCommit)
    gc.rows, gc._host = B, np.zeros(32 + 8 * 3, dtype=np.int32)
    gc._upload = lambda: None
    gc.set_accept(acc, check=False)
    assert np.array_equal(g["flags"].astype(np.int64), gc._host[:16]) and not gc._host[16:32].any()
    # PLE write mask 1: ``PleLaneRing.set_write1``'s one-hot (the logical [9, 1, 32, 1] tensor == column 0 of the 9 padded tiles)
    ring = PleLaneRing.__new__(PleLaneRing)
    want = ring._onehot([int(p) + 1 if a else None for p, a in zip(pos, acc)])
    got = va.mask_tiles(g["slot1"])
    assert torch.equal(got[:, :, :1].float().reshape(want.shape), want) and not got[:, :, 1:].any()


def test_p1_golden_edges():
    B = 4
    pos = np.array([0, 5, 7, 3998])
    d = np.array([10, 20, 30, 40])
    y0 = np.array([10, 21, 30, 40])  # accept, reject, accept, accept
    ids_row = va.host_ids_row(np.arange(B), d, B)
    g = va.p1_golden(
        _fp32_rows(B, y0, y0 + 1), _fp32_rows(B, y0 + 2, y0 + 3), ids_row, np.pad(pos, (0, 28)), B, B, max_pos=3999
    )
    assert g["acc"].tolist() == [True, False, True, True]
    assert (
        g["pos"][:4].tolist() == [2, 6, 9, 4000] and int(g["pos"][31]) == 1
    )  # 3998 + 2 > max_pos 3999: the overflow word
    assert g["slot1"].tolist() == [1, -1, 8 % 9, 3999 % 9]
    ok = va.p1_golden(
        _fp32_rows(B, y0, y0 + 1), _fp32_rows(B, y0 + 2, y0 + 3), ids_row, np.pad(pos, (0, 28)), B, B, max_pos=4000
    )
    assert int(ok["pos"][31]) == 0
    # fp32 rows are read like the host reads them (``.long()`` truncates): 7.9999 -> 7, never 8
    t = _fp32_rows(B, np.array([7.9999, 3.0, 3.0, 3.0]), np.zeros(B))
    g = va.p1_golden(
        t,
        _fp32_rows(B, np.zeros(B), np.zeros(B)),
        va.host_ids_row(np.zeros(B), np.array([7, 3, 4, 5]), B),
        np.zeros(32),
        B,
        B,
        100,
    )
    assert g["acc"].tolist() == [True, True, False, False]


def test_mask_tiles_wrap():
    m = va.mask_tiles([8, 9, 17, None, -1])  # slots wrap mod 9 like ``_onehot``
    assert [int(m[:, u, 0].argmax()) for u in range(3)] == [8, 0, 8]
    assert not m[:, 3:5].any() and m.shape == (9, 32, 32)


# ---- refusals --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Bare(MtpV2Model):
    def __init__(self, B=8, level=1, **kw):
        self.B, self.h, self.uses_ple = B, B // 2, True
        self.opts = SimpleNamespace(mtp_k=1, users=32, context=4096, use_trace=False, live=B)
        self.committer = SimpleNamespace(rows=B)
        self.draft = SimpleNamespace(prune=None)
        self.lane_mutation, self.feed_pairs = 0, None
        self.v2 = SimpleNamespace(mutate_ring=False, pd=object())
        self.pairs, self.ple_lane = object(), object()
        self.va_level = level
        for k, v in kw.items():
            setattr(self, k, v)


def test_no_refusal_on_the_target_config():
    assert Bare(8, 1).va_refusals() == [] and Bare(16, 2).va_refusals() == [] and Bare(4, 2).va_refusals() == []


@pytest.mark.parametrize(
    "what,build",
    [
        ("k = 2", lambda: Bare(opts=SimpleNamespace(mtp_k=2, users=32, context=4096, use_trace=False, live=8))),
        ("QWEN4_GDN_COMMIT", lambda: Bare(committer=None)),
        ("GDN commit has", lambda: Bare(committer=SimpleNamespace(rows=7))),
        ("K5", lambda: Bare(draft=SimpleNamespace(prune=object()))),
        ("mutation", lambda: Bare(lane_mutation=1)),
        ("mutation", lambda: Bare(feed_pairs=object())),
        ("mutation", lambda: Bare(v2=SimpleNamespace(mutate_ring=True, pd=object()))),
        ("B = 17", lambda: Bare(17)),
    ],
)
def test_refusals(what, build):
    assert any(what in r for r in build().va_refusals())


def test_refusal_k1(monkeypatch):
    monkeypatch.setattr(qsa_flag, "one_index_on", lambda: True)
    assert any("K1" in r for r in Bare().va_refusals())


def test_refusals_level2_only():
    for kw in (
        dict(pairs=None),
        dict(v2=SimpleNamespace(mutate_ring=False, pd=None)),
        dict(uses_ple=False),
        dict(ple_lane=None),
    ):
        assert Bare(8, 2, **kw).va_refusals(), kw  # S2 needs the per-device pairs + the PLE ring
        assert not Bare(8, 1, **kw).va_refusals(), kw  # S1 does not


def test_refuse_falls_back_or_raises(monkeypatch, caplog, expect_error):
    m = Bare(8, 2)
    monkeypatch.delenv(va.STRICT_ENV, raising=False)
    with caplog.at_level(logging.WARNING):
        m._va_refuse(["why"])
    assert (m.va_level, m.va_p1, m.va_p2, m.va_refusal) == (0, None, None, ("why",)) and "refused" in caplog.text
    monkeypatch.setenv(va.STRICT_ENV, "1")
    with expect_error(ValueError, match="refused"):
        Bare(8, 2)._va_refuse(["why"])


# ---- generate_mtp loop: the device-advanced path (stubs) ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def toy(hist):
    return (7 * hist[-1] + 3 * hist[-2] + len(hist)) % V if len(hist) > 1 else (7 * hist[-1] + 1) % V


def plain_greedy(prompt, n):
    h, out = list(prompt), []
    for _ in range(n):
        h.append(toy(h))
        out.append(h[-1])
    return out


class LoopFake(MtpV2Model):
    """The toy language model standing in for the device; records ``commit``'s signature use."""

    def __init__(self, B, level):
        self.B, self.h, self.chip, self.uses_ple, self.draft_noise = B, B // 2, 0, False, 0
        self.opts = SimpleNamespace(use_trace=False, context=100000, live=B)
        self.va_level, self.va_p1 = level, object() if level else None
        self.commits, self.checks, self.rounds_in = [], [], []

    def reset_state(self):
        self.hist = [[] for _ in range(self.B)]

    def round(self, x, d, pos):
        B = self.B
        assert [len(h) for h in self.hist] == [int(p) for p in pos]
        self.rounds_in.append((x.clone(), d.clone(), np.asarray(pos).copy(), self._va_active, self._va_seeded))
        y0, y1, d0, d1 = [], [], [], []
        for u in range(B):
            h = self.hist[u] + [int(x[u])]
            a, b = toy(h), toy(h + [int(d[u])])
            y0.append(a), y1.append(b)
            d0.append(a if (u + len(h)) % 3 else (a + 1) % V)
            d1.append(b if (u + len(h)) % 4 else (b + 1) % V)
        self.last = (x.clone(), d.clone())
        t = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
        return RoundOut(t(y0), t(y1), t(d0), t(d1), 0.0, False), None

    def commit(self, pos, acc, **kw):
        self.commits.append((np.asarray(pos).copy(), np.asarray(acc).copy(), kw))
        x, d = self.last
        for u in range(self.B):
            self.hist[u] += [int(x[u])] + ([int(d[u])] if acc[u] else [])
        if kw.get("advance"):
            self._va_seeded = True  # what ``_commit_va`` does
        else:
            self._va_seeded = False

    def _va_check(self, pos, acc, nx, nd, npos):
        self.checks.append(
            (np.asarray(pos).copy(), np.asarray(acc).copy(), nx.clone(), nd.clone(), np.asarray(npos).copy())
        )


def _prompts(B, P=5, seed=0):
    return np.random.default_rng(seed).integers(0, V, (B, P)).tolist()


@pytest.mark.parametrize("B", [2, 4])
def test_loop_device_advanced_tokens_equal_plain(B):
    prompts = _prompts(B)
    ref = [plain_greedy(p, 100) for p in prompts]
    m = LoopFake(B, 1)
    res = m.generate_mtp(prompts, 30)
    assert res.tokens == [r[:30] for r in ref]
    kinds = [bool(kw.get("advance")) for _, _, kw in m.commits]
    first = kinds.index(True)  # the prompt rounds (eager prefill) before it are host commits, as before
    assert first > 0 and all(kinds[first:]) and not any(kinds[:first])  # every loop commit is the device-advancing one
    assert not m._va_active and not m._va_seeded and m._va_pos_expect is None  # reset after the generation
    # the first loop round is the seed (not device fed), the later rounds are seeded + active; the prompt rounds are inactive
    loop = [(a, s) for *_, a, s in m.rounds_in if a]
    assert loop[:3] == [(True, False), (True, True), (True, True)] and len(loop) == sum(kinds)
    assert not any(a for *_, a, _ in m.rounds_in[:first])


def test_loop_flag_off_keeps_the_commit_signature():
    m = LoopFake(2, 0)
    m.generate_mtp(_prompts(2), 12)
    assert m.commits and all(kw == {} for _, _, kw in m.commits) and not any(s for *_, s in m.rounds_in)


def test_loop_draft_hook_falls_back(monkeypatch, caplog, expect_error):
    monkeypatch.delenv(va.STRICT_ENV, raising=False)
    m = LoopFake(2, 1)
    with caplog.at_level(logging.WARNING):
        m.generate_mtp(_prompts(2), 12, draft_hook=lambda rnd, emitted, d: d)
    assert (
        all(kw == {} for _, _, kw in m.commits)
        and "draft_hook" in caplog.text
        and not any(a for *_, a, _ in m.rounds_in)
    )
    monkeypatch.setenv(va.STRICT_ENV, "1")
    with expect_error(ValueError, match="draft_hook"):
        LoopFake(2, 1).generate_mtp(_prompts(2), 12, draft_hook=lambda rnd, emitted, d: d)


def test_loop_check_mode_gets_the_next_rounds_inputs(monkeypatch):
    monkeypatch.setenv(va.CHECK_ENV, "1")
    m = LoopFake(4, 1)
    m.generate_mtp(_prompts(4), 20)
    loop = [
        r for r in m.rounds_in if r[3]
    ]  # the device-advanced rounds (the prompt rounds are host committed, never checked)
    assert len(m.checks) == len(loop) > 5
    for i in range(1, len(loop)):
        x, d, pos, *_ = loop[i]
        _, _, nx, nd, npos = m.checks[i - 1]
        assert (
            torch.equal(nx, x) and torch.equal(nd, d) and np.array_equal(npos, pos)
        )  # what the check compares the device against == the next round's host feed
    monkeypatch.setenv(va.CHECK_ENV, "0")
    m = LoopFake(4, 1)
    m.generate_mtp(_prompts(4), 20)
    assert not m.checks


# ---- round / commit sequence on stubs (A2, A4) --------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Rec:
    def __init__(self, log, name, **attrs):
        self._log, self._name = log, name
        self.__dict__.update(attrs)

    def __getattr__(self, k):  # any method call is logged
        if k.startswith("__"):
            raise AttributeError(k)

        def call(*a, **kw):
            self._log.append(f"{self._name}.{k}")

        return call


class Harness(MtpV2Model):
    """``round`` / ``commit`` with every device interaction stubbed to a log line."""

    def __init__(self, B=4, level=1, ple=True):
        self.log = []
        L = self.log
        self.B, self.h, self.chip, self.uses_ple = B, B // 2, 0, ple
        self.opts = SimpleNamespace(users=32, context=4096, use_trace=False, live=B, mtp_k=1)
        self.stats = dict(steps=5, eager=0)
        self.lane_mutation, self.feed_pairs = 0, None
        self.va_level, self._va_active, self._va_seeded = level, True, False
        self.parts = Rec(L, "parts")
        self.ids4 = object()
        self.va_p1 = Rec(L, "p1")
        self.va_p2 = Rec(L, "p2") if level >= 2 else None
        self.committer = Rec(L, "committer", rows=B, _host=np.zeros(32, np.int32))
        self.ple_lane = Rec(L, "ple") if ple else None
        self.stages, self.driver, self._pending, self._write0_pos, self._cm_va, self._cm = (
            [],
            None,
            False,
            None,
            None,
            None,
        )
        self.v2 = SimpleNamespace(mutate_ring=False, pd=None)
        self.layers = []
        self._yd = (torch.arange(2 * B), torch.arange(2 * B) + 100)

    def _feed_positions(self, pos, prepared=None):
        self.log.append("feed_positions")

    def _feed_ple_round(self, x, d, looked=None):
        self.log.append("feed_ple_round")

    def _va_prepare_p2(self):
        self.log.append("prepare_p2")

    def _read_verdict_rows(self):
        self.log.append("read_verdict")
        return self._yd

    def _feed_forced(self, *a):
        self.log.append("feed_forced")

    def _commit_body(self):
        self.log.append("commit_body_host")


def _x(B):
    return torch.arange(B), torch.arange(B) + 50, np.arange(B) + 3


def test_round_seed_then_device_fed_level1():
    h = Harness(level=1)
    x, d, pos = _x(4)
    h.round(x, d, pos)
    assert [e for e in h.log if e in ("parts.upload_ids", "p1.seed", "feed_positions", "ple.set_taps", "ple.set_write0")] == [
        "parts.upload_ids", "p1.seed", "feed_positions", "ple.set_taps", "ple.set_write0",
    ]  # fmt: skip
    h.log.clear()
    h.commit(pos, np.ones(4, bool), advance=True)
    assert h._va_seeded and h.log[:2] == ["committer.check_addresses", "p1.run"]
    h.log.clear()
    h.round(
        x, d, pos + 2
    )  # the device holds ids4 / pos_dev / write mask 1; level 1: the lane tables and the masks of rows 0 / taps are still host fed
    assert "parts.upload_ids" not in h.log and "p1.seed" not in h.log
    assert (
        "feed_positions" in h.log
        and "ple.set_taps" in h.log
        and "ple.set_write0" in h.log
        and "feed_ple_round" in h.log
    )


def test_round_seed_then_device_fed_level2():
    h = Harness(level=2)
    x, d, pos = _x(4)
    h.round(x, d, pos)
    assert (
        "prepare_p2" in h.log
        and "parts.upload_ids" in h.log
        and "p1.seed" in h.log
        and "feed_positions" in h.log
        and "ple.set_taps" in h.log
    )
    h.log.clear()
    h.commit(pos, np.ones(4, bool), advance=True)
    h.log.clear()
    h.round(x, d, pos + 2)
    host_writes = {"parts.upload_ids", "p1.seed", "feed_positions", "ple.set_taps", "ple.set_write0", "prepare_p2"}
    assert not host_writes & set(h.log)  # nothing the device wrote is built or uploaded again
    assert "feed_ple_round" in h.log  # the PLE rows stay host work
    assert h._write0_pos is None


def test_round_zero_warms_p1_p2_once_before_any_capture():
    """D-315 / audit 10.2: P1 / P2 are dispatched once in the first host-fed round (so their DRAM kernel binaries exist before the first trace capture), P1 before the
    ids / seed writes, P2 after ``_va_prepare_p2`` and before the PLE mask feeds; never again (device-fed rounds, re-seeded rounds); level 1 has no P2.
    """
    for level in (1, 2):
        h = Harness(level=level)
        x, d, pos = _x(4)
        h.round(x, d, pos)
        L = h.log
        assert L.count("p1.run") == 1 and L.index("p1.run") < L.index("parts.upload_ids") < L.index("p1.seed")
        if level == 2:
            assert L.count("p2.run") == 1 and L.index("prepare_p2") < L.index("p2.run") < L.index("ple.set_taps")
        else:
            assert "p2.run" not in L
        assert h._va_warmed
        h.log.clear()
        h.commit(pos, np.ones(4, bool), advance=True)
        h.log.clear()
        h.round(x, d, pos + 2)  # device-fed
        assert "p1.run" not in h.log and "p2.run" not in h.log
        h.commit(pos + 2, np.zeros(4, bool))  # host commit: the next round is host-fed again (re-seeded)
        h.log.clear()
        h.round(x, d, pos + 3)
        assert "p1.seed" in h.log and "p1.run" not in h.log and "p2.run" not in h.log


def test_round_flag_off_or_host_loop_never_warms():
    h = Harness(level=1)
    h._va_active = False  # a draft_hook / flag-off generation runs the host loop
    h.round(*_x(4))
    assert "p1.run" not in h.log and "p2.run" not in h.log and not h._va_warmed


def test_round_after_a_host_commit_reseeds():
    h = Harness(level=2)
    x, d, pos = _x(4)
    h.round(x, d, pos)
    h.commit(pos, np.ones(4, bool), advance=True)
    assert h._va_seeded
    h.round(x, d, pos + 2)
    h.commit(pos + 2, np.zeros(4, bool))  # a forced / prefill style round: the host commit (no ``advance``)
    assert not h._va_seeded
    h.log.clear()
    h.round(x, d, pos + 3)
    assert "parts.upload_ids" in h.log and "p1.seed" in h.log and "feed_positions" in h.log and "ple.set_taps" in h.log


def test_seed_after_reset_state(monkeypatch):
    h = Harness(level=1)
    h._va_seeded = True
    monkeypatch.setattr(MtpV2Model.__mro__[1], "reset_state", lambda self: None)
    h._drop_prefetch = lambda: None
    h.draft = Rec(h.log, "draft")
    h.reset_state()
    assert not h._va_seeded


def test_commit_trace_order_and_p2_last():
    for level in (1, 2):
        h = Harness(level=level)
        x, d, pos = _x(4)
        h.round(x, d, pos)
        h.log.clear()
        acc = np.array([True, False, True, False])
        h.commit(pos, acc, advance=True)
        want = ["p1.run", "committer.run", "ple.commit"] + (["p2.run"] if level >= 2 else [])
        assert [e for e in h.log if e in ("p1.run", "committer.run", "ple.commit", "p2.run")] == want
        assert h.committer._host[:4].tolist() == [1, 0, 1, 0] and h._va_seeded  # the host mirror of the table words
        assert (
            "parts.upload_ids" not in h.log and "committer.set_accept" not in h.log
        )  # the host uploads no accept flags / masks


def test_one_commit_per_round_and_no_commit_without_a_round(expect_error):
    h = Harness(level=1)
    x, d, pos = _x(4)
    with expect_error(RuntimeError, match="no uncommitted round"):
        h.commit(pos, np.ones(4, bool), advance=True)
    h.round(x, d, pos)
    h.commit(pos, np.ones(4, bool), advance=True)
    with expect_error(RuntimeError, match="no uncommitted round"):
        h.commit(pos, np.ones(4, bool), advance=True)  # a second commit would flip the roles again
    with expect_error(RuntimeError, match="not committed"):
        h.round(x, d, pos)
        h.round(x, d, pos)


def test_commit_advance_outside_a_va_generation_raises(expect_error):
    h = Harness(level=1)
    h._va_active = False
    h._pending = True
    with expect_error(RuntimeError, match="outside"):
        h.commit(np.zeros(4), np.ones(4, bool), advance=True)


def test_mutation_knob_after_seed_raises(expect_error):
    h = Harness(level=1)
    x, d, pos = _x(4)
    h.round(x, d, pos)
    h.commit(pos, np.ones(4, bool), advance=True)
    h.lane_mutation = 1
    with expect_error(RuntimeError, match="mutation"):
        h.round(x, d, pos + 2)


def test_flag_off_round_is_the_host_feed_every_round():
    h = Harness(level=0)
    h._va_active = False
    x, d, pos = _x(4)
    for r in range(3):
        h.log.clear()
        h.round(x, d, pos + r)
        assert {"parts.upload_ids", "feed_positions", "ple.set_taps"} <= set(h.log) and "p1.seed" not in h.log
        h.commit(pos + r, np.ones(4, bool))
        assert "committer.set_accept" in h.log and "p1.run" not in h.log


# ---- CHECK mode / pos_dev identity: every corrupted buffer on every device is caught -------------------------------------------------------------------------------------------------------------------------------------------------
NDEV = 4


class CheckFake(Harness):
    def __init__(self, B=4):
        super().__init__(B, level=1)
        self.token_row, self.draft = object(), SimpleNamespace(draft_row=object())
        self.ids4, self.va_p1 = object(), SimpleNamespace(pos_dev=object())
        self.committer = SimpleNamespace(rows=B, table=object())
        self.ple_lane = PleLaneRing.__new__(PleLaneRing)
        self.ple_lane.write_masks = [object(), object()]
        self.bufs = {}
        self.parts = SimpleNamespace(read_all=lambda t: self.bufs[id(t)].clone())
        self.va_p2 = None

    def fill(self, x, d, pos, acc, nx, nd, npos):
        B = self.B
        ids = torch.from_numpy(va.host_ids_row(nx, nd, B).astype(np.int64))
        self.bufs[id(self.ids4)] = ids.reshape(1, 1, 32).expand(NDEV, 4, 32).clone()
        p = torch.zeros(32, dtype=torch.int64)
        p[:B] = torch.as_tensor(npos)
        self.bufs[id(self.va_p1.pos_dev)] = p.reshape(1, 32).expand(NDEV, 32).clone()
        table = torch.zeros(32 + 24, dtype=torch.int64)
        table[:B] = torch.as_tensor(acc.astype(np.int64))
        table[40:] = 12345  # the other words of the table (addresses) are not flags and are not compared
        self.bufs[id(self.committer.table)] = table.reshape(1, 1, 1, -1).expand(NDEV, 1, 1, -1).clone()
        m = self.ple_lane._onehot([int(q) + 1 if a else None for q, a in zip(pos, acc)]).bfloat16()
        self.bufs[id(self.ple_lane.write_masks[1])] = m.reshape(1, *m.shape).expand(NDEV, *m.shape).clone()


def _check_case(B=4):
    m = CheckFake(B)
    x, d, pos = torch.arange(B), torch.arange(B) + 50, np.arange(B) + 3
    acc = np.array([True, False] * (B // 2) + [True] * (B % 2))
    nx, nd = torch.where(torch.as_tensor(acc), x + 7, x + 8), torch.where(torch.as_tensor(acc), d + 9, d + 10)
    npos = pos + 1 + acc
    m.fill(x, d, pos, acc, nx, nd, npos)
    return m, (pos, acc, nx, nd, npos)


@pytest.mark.parametrize("B", [2, 4, 8, 16])
def test_check_passes_on_the_host_bytes(B):
    m, args = _check_case(B)
    m._va_check(*args)


@pytest.mark.parametrize("buf,dev", [(b, d) for b in ("ids4", "pos", "flags", "mask1") for d in range(NDEV)])
def test_check_catches_one_corrupt_device(buf, dev, expect_error):
    m, args = _check_case(4)
    key = dict(
        ids4=id(m.ids4), pos=id(m.va_p1.pos_dev), flags=id(m.committer.table), mask1=id(m.ple_lane.write_masks[1])
    )[buf]
    t = m.bufs[key]
    if buf == "mask1":  # one lane's slot moves
        t[dev] = torch.roll(t[dev], 1, dims=0)
    else:
        t[dev].reshape(-1)[1] += 1
    with expect_error(va.VerdictAdvanceMismatch, match=f"dev {dev}"):
        m._va_check(*args)


class PosFake(CheckFake):
    def __init__(self, B=4):
        super().__init__(B)
        self.rows = {}
        self.parts = SimpleNamespace(read_tokens_all=lambda t: self.rows[id(t)].clone())
        self.stats = dict(steps=9)

    def set(self, pos, overflow=0, bad_dev=None):
        B = self.B
        verdict = torch.zeros(NDEV, 32, dtype=torch.int64) + 5
        pd = torch.zeros(NDEV, 32, dtype=torch.int64)
        pd[:, :B] = torch.as_tensor(pos)
        pd[:, 31] = overflow
        if bad_dev is not None:
            pd[bad_dev, 0] += 1
        self.rows = {id(self.token_row): verdict, id(self.draft.draft_row): verdict.clone(), id(self.va_p1.pos_dev): pd}
        self._va_pos_expect = np.asarray(pos)


def test_pos_dev_identity_check(expect_error):
    m = PosFake()
    pos = np.array([3, 9, 11, 40])
    m.set(pos)
    m._read_rows_checked(None, with_pos=True)  # equal everywhere: passes
    m.set(pos, bad_dev=2)
    with expect_error(ChipMismatch, match=r"pos_dev differs on device\(s\) \[2\]"):
        m._read_rows_checked(None, with_pos=True)
    m.set(pos)
    m._va_pos_expect = pos + 1  # the device ran from other positions than the host believes
    with expect_error(va.VerdictAdvanceMismatch, match="host positions"):
        m._read_rows_checked(None, with_pos=True)
    m.set(pos, overflow=1)  # the device saw pos + 2 > the context
    with expect_error(va.VerdictAdvanceMismatch, match="overflow"):
        m._read_rows_checked(None, with_pos=True)
    m.set(pos)
    m._read_rows_checked(None, with_pos=False)  # without the VA path pos_dev is not read at all


def test_read_verdict_rows_reads_pos_dev_only_in_a_va_round():
    class F(PosFake):
        check_chips, async_read, read0 = True, False, 0
        _cand = None

    m = F()
    m.set(np.array([3, 9, 11, 40]))
    m.draft.ids_of = lambda dd: dd
    seen = []
    orig = m._read_rows_checked
    m._read_rows_checked = lambda pending=None, with_pos=False: (seen.append(with_pos), orig(pending, with_pos))[1]
    MtpV2Model._read_verdict_rows(m)  # (the Harness stubs the method)
    m._va_pos_expect = None
    MtpV2Model._read_verdict_rows(m)
    assert seen == [True, False]


# ---- S2 (P2): setup refusals, program arguments, prefetch, CHECK ----------------------------------------------------------------------------------------------------------------------------------------------------
def test_p2_constants_follow_the_host_builders():
    ring = PleLaneRing.__new__(PleLaneRing)
    ring.slot_offset = 0
    pos = np.array([3, 17, 100, 8])
    host = [ring.write0_host(pos)] + [t for row in ring.tap_hosts(pos) for t in row]  # write0, then taps (c, j) c-major
    for m, off in enumerate(va.mask_offsets()):
        assert torch.equal(host[m], ring._onehot(pos + off)), m
    assert va.mask_offsets() == [0, 0, 3, 6, 1, 4, 7]
    assert va.p2_job_count(32) == 74 and va.p2_job_count(16) == 42
    assert va.p2_l1_bytes() == 512 + 9 * 2048 + 64 < 100 * 1024  # one scratch CB, far below the D-177 canary margins


def _chain(**kw):
    base = dict(
        fused=True, idx_tail=True, idx_fast=True, kv_mode="row", seg_mask=True, mask_out=False, ks=None,
        s=SimpleNamespace(users=4, ratio=4, topk=512, ctx=8320, sel_width=2112, rm=StaticRows(8320)), inp={},
    )  # fmt: skip
    return SimpleNamespace(**{**base, **kw})


def _p2_model(B=8, **kw):
    inp = {}
    chain = _chain(inp=inp)
    layer = SimpleNamespace(
        kind="qsa",
        owns_inputs=True,
        mix=SimpleNamespace(chain=chain, rpu=2, live=B // 2, perm_in=object()),
        cos=torch.zeros(10, 64),
        sin=torch.zeros(10, 64),
    )
    alias = SimpleNamespace(
        kind="qsa",
        owns_inputs=False,
        mix=SimpleNamespace(chain=SimpleNamespace(inp=inp), rpu=2, live=B // 2, perm_in=object()),
    )
    gdn = SimpleNamespace(kind="gdn")
    ple = PleLaneRing.__new__(PleLaneRing)
    ple.slot_offset = 0
    m = Bare(B, 2, layers=[gdn, layer, alias], draft=SimpleNamespace(prune=None, layer=alias), ple_lane=ple)
    m.h = B // 2
    for k, v in kw.items():
        setattr(m, k, v)
    return m, layer, chain


def test_p2_setup_ok_allocates_the_persistent_inputs(monkeypatch):
    got = []
    monkeypatch.setattr(va, "upload_rope", lambda mesh, t: got.append(("rope", t.shape)) or "rope")
    monkeypatch.setattr(va, "upload_cfg", lambda mesh, pairs, pd: got.append(("cfg", tuple(pairs))) or "cfg")
    m, layer, _ = _p2_model(8, mesh=None, pairs=[0, 0, 1, 1])
    m.v2 = SimpleNamespace(mutate_ring=False, pd="pd")
    assert m._va_p2_setup() == [] and m._va_owner is layer and m.va_rope == ("rope", "rope") and m.va_cfg == "cfg"
    assert ("cfg", (0, 0, 1, 1)) in got


@pytest.mark.parametrize(
    "what,tweak",
    [
        ("slot_offset", lambda m, l, c: setattr(m.ple_lane, "slot_offset", 1)),
        ("PleLaneRing", lambda m, l, c: setattr(m, "ple_lane", SimpleNamespace(slot_offset=0))),
        ("even B", lambda m, l, c: setattr(m, "h", 3)),
        ("ONE shared", lambda m, l, c: setattr(m.layers[2], "owns_inputs", True)),
        ("ONE shared", lambda m, l, c: setattr(m.layers[2].mix.chain, "inp", {})),
        ("8 tables", lambda m, l, c: setattr(c, "seg_mask", False)),  # neg_mask joins the used inputs
        ("8 tables", lambda m, l, c: setattr(c, "mask_out", True)),  # row_mask joins
        ("8 tables", lambda m, l, c: setattr(c, "idx_fast", False)),  # not analysed: every table is fed
        ("2 rows per user", lambda m, l, c: setattr(l.mix, "rpu", 1)),
        ("2 rows per user", lambda m, l, c: setattr(l.mix, "perm_in", None)),
        ("selection width", lambda m, l, c: setattr(c.s, "sel_width", 2080)),
        ("dead pool lanes", lambda m, l, c: setattr(c, "ks", SimpleNamespace(lanes=16))),
    ],
)
def test_p2_setup_refusals(what, tweak, monkeypatch):
    monkeypatch.setattr(va, "upload_rope", lambda mesh, t: "rope")
    monkeypatch.setattr(va, "upload_cfg", lambda mesh, pairs, pd: "cfg")
    m, layer, chain = _p2_model(8, mesh=None, pairs=[0, 0, 1, 1])
    m.v2 = SimpleNamespace(mutate_ring=False, pd="pd")
    tweak(m, layer, chain)
    assert any(what in w for w in m._va_p2_setup()), what


def test_prepare_p2_refuses_a_paged_pool(monkeypatch, expect_error):
    """``tables.cpp`` builds ``fill`` / ``mt_row`` as ``user * ctx + pos`` on device: with a paged row map the level-2 setup must raise, not run with static rows."""
    monkeypatch.setattr(va, "TablesP2", lambda *a, **k: pytest.fail("built"))
    m, layer, chain = _p2_model(8, mesh="mesh")
    chain.s.rm = SimpleNamespace(paged=True)
    chain.inp = {n: object() for n in va.P2_NAMES}
    m._va_owner, m.va_rope, m.va_cfg = layer, ("c", "s"), "cfg"
    m.va_p1 = SimpleNamespace(pos_dev="pos_dev")
    with expect_error(ValueError, "paged KV needs QWEN4_VERDICT_ADVANCE 0 or 1"):
        m._va_prepare_p2()


def test_prepare_p2_builds_once_from_the_owner_chain(monkeypatch):
    built = []

    class Fake:
        def __init__(self, mesh, **kw):
            built.append(kw)
            self.n_jobs, self.cores = 42, 16

    monkeypatch.setattr(va, "TablesP2", Fake)
    m, layer, chain = _p2_model(8, mesh="mesh")
    chain.inp = {n: object() for n in va.P2_NAMES}
    m._va_owner, m.va_rope, m.va_cfg = layer, ("c", "s"), "cfg"
    m.va_p1 = SimpleNamespace(pos_dev="pos_dev")
    m.ple_lane = SimpleNamespace(write_masks=["w0", "w1"], tap_masks=[["t00", "t01", "t02"], ["t10", "t11", "t12"]])
    m._va_prepare_p2()
    m._va_prepare_p2()  # idempotent
    assert len(built) == 1
    kw = built[0]
    assert (kw["B"], kw["h"], kw["rpu"], kw["pool_lanes"], kw["ratio"], kw["topk"], kw["ctx"]) == (
        8,
        4,
        2,
        8,
        4,
        512,
        8320,
    )
    assert (
        kw["masks"] == ["w0", "t00", "t01", "t02", "t10", "t11", "t12"]
        and kw["pos_dev"] == "pos_dev"
        and kw["inp"] is chain.inp
        and kw["ks"] is None
    )
    m.va_level = 1
    m.va_p2 = None
    m._va_prepare_p2()
    assert len(built) == 1  # level 1 never builds P2


def test_prefetch_skips_the_lane_and_tap_jobs_when_the_device_writes_them(monkeypatch):
    jobs = []

    class W:
        def submit(self, fn, *a):
            jobs.append(getattr(fn, "__name__", "lambda"))
            return None

    for level, seeded, want_lanes in ((2, True, False), (1, True, True), (2, False, True)):
        jobs.clear()
        monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c3")
        m = Harness(level=level)
        m._va_seeded = seeded
        m._worker = W()
        m._prefetch = None
        m._feed_key = lambda *a: ()
        m.parts = SimpleNamespace(ple_host=SimpleNamespace(contexts=np.zeros(8)))
        m.prefetch_feeds(torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int64), np.arange(4))
        assert ("_prep_lanes" in jobs) is want_lanes and ("<lambda>" in jobs) is want_lanes, (level, seeded, jobs)


class P2Check(CheckFake):
    """CheckFake + the P2 tensors of every device (the masks and tables the checked rounds read back)."""

    def __init__(self, B=4):
        super().__init__(B)
        self.h = B // 2
        self.pairs = [0, 0, 1, 1]
        self.v2 = SimpleNamespace(pd="pd", mutate_ring=False)
        self.want = {}
        self.owner = SimpleNamespace(mix=SimpleNamespace(chain=SimpleNamespace(ksplit_host=lambda h: h)))
        self._va_owner = self.owner
        self.owner.lane_pos_hosts = lambda lp, pd, pairs: [self.hosts[p] for p in pairs]
        self._lane_pos_list = lambda pos: list(pos)
        self.hosts = {}


def test_p2_check_catches_a_corrupt_device(monkeypatch, expect_error):
    # the masks: fake P2 with 7 mask tensors; the tables go through the host builders (stubbed to a fixed dict per pair)
    m = P2Check(4)
    masks = [object() for _ in range(7)]
    p2 = va.TablesP2.__new__(va.TablesP2)
    p2.masks, p2.inp = masks, {n: object() for n in va.P2_NAMES}
    npos = np.array([5, 9, 40, 41])
    for k, off in enumerate(va.mask_offsets()):
        t = m.ple_lane._onehot([int(p) + off for p in npos]).bfloat16()
        m.bufs[id(masks[k])] = t.reshape(1, *t.shape).expand(NDEV, *t.shape).clone()
    table = {n: torch.arange(64, dtype=torch.int64).reshape(1, 1, 2, 32) + 10 * i for i, n in enumerate(va.P2_NAMES)}
    for pair in (0, 1):
        m.hosts[pair] = {n: (table[n].to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) for n in va.P2_NAMES}
    for n in va.P2_NAMES:
        m.bufs[id(p2.inp[n])] = table[n].reshape(1, 1, 1, 2, 32).expand(NDEV, 1, 1, 2, 32).clone()
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(ttnn, "from_torch", lambda t, dtype=None, layout=None: t)
    assert p2.check(m, npos) == []
    m.bufs[id(p2.inp["fill"])][2].reshape(-1)[5] += 1
    m.bufs[id(masks[3])][1] = torch.roll(m.bufs[id(masks[3])][1], 1, dims=0)
    bad = p2.check(m, npos)
    assert "QSA table fill dev 2" in bad and "PLE mask 3 dev 1" in bad and len(bad) == 2, bad


# ---- default-on (D-318): ``model.apply_lever_defaults`` sets level 2 for the V2 ring round at B in ``M.VA_LIVE``; what the device programs do not reproduce runs the HOST path exactly as flag 0 -----------------------------------
class DefaultLoop(LoopFake):
    """LoopFake with the facts ``va_refusals`` reads (the model as a default in-scope config would build it); ``_init_va`` is the REAL method."""

    def __init__(self, B=4, **kw):
        super().__init__(B, 0)
        self.opts = SimpleNamespace(mtp_k=1, users=32, context=100000, use_trace=False, live=B)
        self.committer, self.draft = SimpleNamespace(rows=B, table=None), SimpleNamespace(prune=None, draft_row=None)
        self.lane_mutation, self.feed_pairs = 0, None
        self.v2 = SimpleNamespace(mutate_ring=False, pd=object())
        self.pairs, self.ple_lane, self.uses_ple = object(), SimpleNamespace(write_masks=[0, 1]), True
        self.mesh, self.token_row, self.ids4 = None, None, None
        for k, v in kw.items():
            setattr(self, k, v)


def _default_env(monkeypatch, live=4, **explicit):
    """The env a default cell has: ``apply_lever_defaults`` as the demo calls it, nothing exported (the writes go to a copy of os.environ)."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for k in (va.ENV, va.STRICT_ENV, va.CHECK_ENV, "QWEN4_MTP_K"):
        monkeypatch.delenv(k, raising=False)
    for k, v in explicit.items():
        monkeypatch.setenv(k, v)
    M.apply_lever_defaults(live, v2=True, ring=True)


def _same_as_flag0(m, ref, B, hook=None):
    """Run ``generate_mtp`` on ``m`` and on the flag-0 ``ref``: the same tokens, the same commits (host signature, no ``advance``), the same round inputs, no device-fed round."""
    prompts = _prompts(B)
    m.uses_ple = False  # the toy model has no PLE rows to feed (the refusal facts were read by ``_init_va`` already)
    a, b = m.generate_mtp(prompts, 30, draft_hook=hook), ref.generate_mtp(prompts, 30, draft_hook=hook)
    assert a.tokens == b.tokens
    assert len(m.commits) == len(ref.commits) and all(kw == {} for _, _, kw in m.commits)
    assert all((p1 == p2).all() and (a1 == a2).all() for (p1, a1, _), (p2, a2, _) in zip(m.commits, ref.commits))
    assert len(m.rounds_in) == len(ref.rounds_in)
    for (x1, d1, q1, act1, sd1), (x2, d2, q2, act2, sd2) in zip(m.rounds_in, ref.rounds_in):
        assert (
            (x1 == x2).all() and (d1 == d2).all() and (q1 == q2).all() and not act1 and not sd1 and not act2 and not sd2
        )
    assert not m._va_active and not m._va_seeded and m._va_pos_expect is None


@pytest.mark.parametrize("B", M.VA_LIVE)
def test_default_sets_level_2_and_the_model_reads_it(monkeypatch, B):
    _default_env(monkeypatch, B)
    assert (
        os.environ[va.ENV] == "2" and va.level() == 2 and not va.strict() and not va.check_enabled()
    )  # STRICT / CHECK are never defaulted
    monkeypatch.setattr(DefaultLoop, "_va_p2_setup", lambda self: [])
    monkeypatch.setattr(va, "AdvanceP1", lambda *a, **k: "p1")
    m = DefaultLoop(B)
    m._init_va()  # the real method: no refusal on the target config -> level 2 with P1 built
    assert (m.va_level, m.va_p1, m.va_refusal) == (2, "p1", ())
    _default_env(
        monkeypatch, B, QWEN4_VERDICT_ADVANCE="0"
    )  # the reverse switch: the model runs the host path, no refusal warning
    m = DefaultLoop(B)
    m._init_va()
    assert (m.va_level, m.va_p1, m.va_p2, m.va_refusal) == (0, None, None, ())
    # an explicit level 2 outside the default set (but inside 1..16) still builds
    out = next(b for b in (12, 9, 7, 3) if b not in M.VA_LIVE)
    _default_env(monkeypatch, out, QWEN4_VERDICT_ADVANCE="2")
    m = DefaultLoop(out)
    m._init_va()
    assert (m.va_level, m.va_p1, m.va_refusal) == (2, "p1", ())
    for out in (2, 12, 24, 32):  # nothing exported outside the set: the default is not set, the model reads level 0
        if out not in M.VA_LIVE:
            _default_env(monkeypatch, out)
            assert va.ENV not in os.environ and va.level() == 0


@pytest.mark.parametrize(
    "what,mk",
    [
        ("k = 2", lambda B: dict(opts=SimpleNamespace(mtp_k=2, users=32, context=100000, use_trace=False, live=B))),
        ("QWEN4_GDN_COMMIT", lambda B: dict(committer=None)),
        ("GDN commit has", lambda B: dict(committer=SimpleNamespace(rows=B - 1, table=None))),
        ("K5", lambda B: dict(draft=SimpleNamespace(prune=object(), draft_row=None))),
        ("mutation", lambda B: dict(lane_mutation=1)),
        ("mutation", lambda B: dict(feed_pairs=object())),
        ("mutation", lambda B: dict(v2=SimpleNamespace(mutate_ring=True, pd=object()))),
        ("per-device QSA pairs", lambda B: dict(pairs=None)),  # slice mode: no ring, no pairs
        ("per-device QSA pairs", lambda B: dict(v2=SimpleNamespace(mutate_ring=False, pd=None))),
        ("PLE lane ring", lambda B: dict(uses_ple=False)),
        ("PLE lane ring", lambda B: dict(ple_lane=None)),
    ],
)
@pytest.mark.parametrize("B", M.VA_LIVE)
def test_default_refusal_runs_the_host_path_exactly_like_flag_0(monkeypatch, caplog, what, mk, B):
    """Every refusal of ``va_refusals`` on a default-on model (explicit STRICT unset): level 0, no P1 / P2, a warning, and the generation is the flag-0 one (same tokens, host commits, host-fed rounds)."""
    _default_env(monkeypatch, B)
    m = DefaultLoop(B, **mk(B))
    with caplog.at_level(logging.WARNING):
        m._init_va()
    assert (
        (m.va_level, m.va_p1, m.va_p2) == (0, None, None)
        and any(what in r for r in m.va_refusal)
        and "refused" in caplog.text
    )
    _same_as_flag0(m, LoopFake(B, 0), B)


def test_refuse_clears_every_va_state():
    """``_va_refuse`` itself resets level / P1 / P2 (not only through ``_init_va``'s own reset): a refused model cannot keep a half-built device path."""
    m = DefaultLoop(4, va_level=2, va_p1="p1", va_p2="p2")
    m._va_refuse(["why"])
    assert (m.va_level, m.va_p1, m.va_p2, m.va_refusal) == (0, None, None, ("why",))


@pytest.mark.parametrize("B", M.VA_LIVE)
def test_default_refusal_k1_and_b_outside_1_16_run_the_host_path(monkeypatch, B):
    _default_env(monkeypatch, B)
    monkeypatch.setattr(qsa_flag, "one_index_on", lambda: True)
    m = DefaultLoop(B)
    m._init_va()
    assert (m.va_level, m.va_p1) == (0, None) and any("K1" in r for r in m.va_refusal)
    _same_as_flag0(m, LoopFake(B, 0), B)
    monkeypatch.undo()
    for big in (17, 24, 32):
        _default_env(monkeypatch, B)
        m = DefaultLoop(big)
        m._init_va()  # an explicit flag on a B outside 1..16 (the default never sets it there)
        assert (m.va_level, m.va_p1) == (0, None) and any(f"B = {big}" in r for r in m.va_refusal), big
        _same_as_flag0(m, LoopFake(big, 0), big)


@pytest.mark.parametrize("B", M.VA_LIVE)
def test_default_with_a_draft_hook_runs_the_host_path_like_flag_0(monkeypatch, caplog, B):
    """The hook replaces the drafts with host values: a level-2 model runs that generation exactly as flag 0 does (same hooked drafts, same tokens / commits), with a warning; STRICT would raise."""
    _default_env(monkeypatch, B)
    hook = lambda rnd, emitted, d: (d + 1 + rnd) % V  # noqa: E731
    m = LoopFake(B, 2)
    with caplog.at_level(logging.WARNING):
        _same_as_flag0(m, LoopFake(B, 0), B, hook=hook)
    assert "draft_hook" in caplog.text


def test_only_the_verdict_advance_module_reads_the_flag():
    """The default changes the env only: no module outside ``fused/verdict_advance`` reads ``QWEN4_VERDICT_ADVANCE`` from os.environ (plain decode / slice mode never see it), and ``model.py`` only names it in the lever table."""
    pkg = Path(va.__file__).parents[3]
    for f in pkg.rglob("*.py"):
        if "tests" in f.relative_to(pkg).parts or f.parent.name == "verdict_advance":
            continue
        for l in f.read_text().splitlines():
            assert not ("environ" in l and "VERDICT_ADVANCE" in l), (f, l)
    assert 'VA_LEVER = ("QWEN4_VERDICT_ADVANCE", "2")' in (pkg / "ttnn/model.py").read_text()
    for f in (pkg / "ttnn").glob("*.py"):
        if f.name not in ("model.py", "mtp_v2.py"):
            assert "QWEN4_VERDICT_ADVANCE" not in f.read_text(), f


# ---- image requests (D-329 option B): a generation with a shifted lane runs the host path --------------------------------------------------------------------------------------------------------------------------
def _shifted(B):
    return np.array([0, 11] + [0] * (B - 2), dtype=np.int64)  # user 1 is an image request (S = 11), the others are text


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("B", M.VA_LIVE)
def test_refusal_rope_shift(level, B):
    """P2 / P1 know no per-user rope offset: a shifted lane in the batch is a ``va_refusals`` entry (and only that)."""
    assert Bare(B, level).va_refusals() == []
    assert any("rope shift" in r for r in Bare(B, level, rope_shifts=_shifted(B)).va_refusals())


@pytest.mark.parametrize("B", M.VA_LIVE)
def test_generation_with_a_shifted_lane_runs_the_host_path_like_flag_0(monkeypatch, caplog, expect_error, B):
    """Level 2 + an image lane: the generation is the flag-0 one (same tokens, host commits, host-fed rounds), with a warning; STRICT raises; the text generation of the same model stays device-advanced."""
    monkeypatch.delenv(va.STRICT_ENV, raising=False)
    m = LoopFake(B, 2)
    m.rope_shifts = _shifted(B)
    with caplog.at_level(logging.WARNING):
        _same_as_flag0(m, LoopFake(B, 0), B)
    assert "rope shift" in caplog.text
    m = LoopFake(B, 2)
    m.generate_mtp(_prompts(B), 12)
    assert any(kw.get("advance") for _, _, kw in m.commits)
    monkeypatch.setenv(va.STRICT_ENV, "1")
    m = LoopFake(B, 2)
    m.rope_shifts = _shifted(B)
    with expect_error(ValueError, match="rope shift"):
        m.generate_mtp(_prompts(B), 12)
