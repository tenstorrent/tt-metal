# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt-blaze G53F-0331: the runner's per-chunk reuse report for the prefill worker (no device, no ttnn).

    pytest --noconftest models/demos/glm53_flash/tests/test_reuse_report.py

Two things are pinned here. (1) The file layout the tt-d-gen prefill worker maps (``runner_reuse_report.hpp`` holds the
same offsets; ``test_golden_bytes`` writes the exact record the C++ test ``RunnerReuseReport.ParsesThePythonGoldenBytes``
parses). (2) What ``PrefixRetention.prompt_reuse`` reports: the prefix of the prompt that NO model call made while the
prompt was in flight -- neither its computed chunks nor a silent rebuild of the KDA carries -- checked against the fake
device's own record of every model call (an oracle that does not use the retention's bookkeeping), and the part of it
that was restored from the host store against the store's restore calls.
"""

from __future__ import annotations

import os
import random
import struct

import pytest
import torch

from models.demos.glm53_flash.tests.test_prefix_reuse import C, FakeDevice, chunks_of, toks
from models.demos.glm53_flash.tests.test_prefix_reuse_multi import StoreDevice
from models.demos.glm53_flash.tt.runners import reuse_report
from models.demos.glm53_flash.tt.runners.prefix_reuse import LAST_CHUNK_FLAG, MARKED_FLAG


# ------------------------------------------------------------------------------------------------------ the file
def test_golden_bytes(tmp_path):
    path = str(tmp_path / "rep")
    rep = reuse_report.ReuseReport(path, n_records=4)
    raw = open(path, "rb").read()
    assert len(raw) == 64 + 4 * 32
    assert raw[:8] == b"TTPRRU01"
    assert struct.unpack_from("<IIII", raw, 8) == (1, 4, 32, os.getpid())
    assert struct.unpack_from("<Q", raw, 24) == (0,)  # no record yet
    word = 3 | MARKED_FLAG | LAST_CHUNK_FLAG
    assert rep.write(word, 12288, 20000, 12288, 4096, reuse_report.KINDS["computed"]) == 1
    raw = open(path, "rb").read()
    rec = raw[64 + 1 * 32 : 64 + 2 * 32]  # seq 1 -> slot 1 % 4
    # the exact bytes the C++ reader's golden test parses
    assert rec.hex() == (
        "0100000000000000" "03000060" "00300000" "204e0000" "00300000" "00100000" "00000000"
    ), rec.hex()
    assert struct.unpack_from("<Q", raw, 24) == (1,)
    assert rep.read(1) == (1, word, 12288, 20000, 12288, 4096, 0)
    rep.close(unlink=True)
    assert not os.path.exists(path)


def test_ring_wraps_and_last_seq_follows(tmp_path):
    path = str(tmp_path / "rep")
    rep = reuse_report.ReuseReport(path, n_records=3)
    for k in range(1, 8):
        assert rep.write(MARKED_FLAG, (k - 1) * C, k * C, 0, 0, 0) == k
    assert rep.read(7)[0] == 7 and rep.read(7)[2] == 6 * C  # slot 7 % 3 holds seq 7
    assert rep.read(5)[0] == 5 and rep.read(6)[0] == 6
    assert rep.read(4)[0] == 7  # seq 4's slot was reused by seq 7: a reader asking for 4 sees a different seq
    assert struct.unpack_from("<Q", open(path, "rb").read(), 24) == (7,)


def test_publish_replaces_the_file_atomically(tmp_path):
    """A restarted runner publishes a NEW file (rename): a reader holding the old mapping keeps it, the path's inode
    changes, and no half-written header is ever at the path."""
    path = str(tmp_path / "rep")
    a = reuse_report.ReuseReport(path)
    a.write(0, 0, C, 0, 0, 0)
    ino = os.stat(path).st_ino
    b = reuse_report.ReuseReport(path)
    assert os.stat(path).st_ino != ino
    assert struct.unpack_from("<Q", open(path, "rb").read(), 24) == (0,)
    assert a.read(1)[0] == 1  # the old mapping is intact
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]
    b.close(unlink=True)


def test_path_and_flag(monkeypatch):
    assert reuse_report.report_path("glm53f_prefill") == "/dev/shm/tt_prefill_reuse_glm53f_prefill"
    monkeypatch.delenv("GLM53F_REUSE_REPORT", raising=False)
    assert not reuse_report.enabled()
    monkeypatch.setenv("GLM53F_REUSE_REPORT", "1")
    assert reuse_report.enabled()


# ------------------------------------------------------------------------------------- prompt_reuse vs an oracle
class LoggingStoreDevice(StoreDevice):
    """StoreDevice whose restores are logged, so the oracle sees them without asking the retention."""

    def retention(self, chunk, n_ckpts, logs=None, budget=10**9, spill_tips=2):
        pr = super().retention(chunk, n_ckpts, logs=logs, budget=budget, spill_tips=spill_tips)
        self.restores: list[tuple[int, int]] = []
        inner = pr._restore_rows

        def restore_rows(rows, start):
            self.restores.append((start, start + len(rows)))
            inner(rows, start)

        pr._restore_rows = restore_rows
        return pr


def run_reporting(dev, pr, tokens, *, marks=True, cut=None, store=False):
    """The runtime's prefill_chunk for one prompt, with the report the runtime writes per chunk; returns
    (records, oracle): records = (start, end, reused, restored) per chunk, oracle = (not computed, restored) from the
    device's model calls and restore calls made while this prompt was in flight."""
    n_calls = len(dev.model_chunks)
    n_restores = len(getattr(dev, "restores", []))
    parts = chunks_of(len(tokens), C, cut)
    records = []
    for k, (s, e) in enumerate(parts):
        ids = tokens[s:e]
        last = (k == len(parts) - 1) if marks else None
        if not pr.begin_chunk(torch.tensor(ids), s, e, last):
            dev.prefill(ids, s)
            pr.end_compute(torch.tensor(ids), s, e)
            dev.export(s, e)
            if store and pr.wants_rows(s, e):
                pr.store_rows(torch.tensor(ids), s, e, [dev.rows[p] for p in range(s, e)], 1)
        reused, restored, _rebuilt = pr.prompt_reuse()
        records.append((s, e, reused, restored, pr.last_kind))
        if store and last:
            pr.flush_spills()
    S = parts[-1][1]
    calls = dev.model_chunks[n_calls:]
    not_computed = min([a for a, _b, _k in calls], default=S)
    restores = getattr(dev, "restores", [])[n_restores:]
    restored = sum(min(b, not_computed) - a for a, b in restores if a < not_computed)
    return records, (not_computed, restored)


def _setup(n_ckpts=8, store=False):
    dev = LoggingStoreDevice(n_ckpts) if store else FakeDevice(n_ckpts)
    return dev, dev.retention(C, n_ckpts)


def test_cold_then_extension_then_repeat():
    dev, pr = _setup()
    P1 = toks(3 * C + 5, 1)
    recs, oracle = run_reporting(dev, pr, P1)
    assert recs[-1][2:4] == (0, 0) and oracle == (0, 0)
    P2 = P1 + toks(2 * C + 3, 2)  # next turn: [0, 3C) skipped, resumed from the checkpoint at 3C
    recs, oracle = run_reporting(dev, pr, P2)
    assert [r[2] for r in recs] == [C, 2 * C, 3 * C, 3 * C, 3 * C, 3 * C]
    assert [r[4] for r in recs] == ["retained"] * 3 + ["computed"] * 3
    assert recs[-1][2] == oracle[0] == 3 * C
    recs, oracle = run_reporting(dev, pr, P2)  # the same prompt again: nothing computed
    assert recs[-1][2] == oracle[0] == len(P2)


def test_a_rebuild_is_not_reuse():
    """Resuming where no checkpoint is held recomputes [b, s) silently: only [0, b) was not computed."""
    dev, pr = _setup(n_ckpts=3)
    P1 = toks(12 * C + 1, 11)
    run_reporting(dev, pr, P1)
    held = sorted(p // C for p in pr.pool.by_pos)
    Q = P1[: 5 * C] + toks(2 * C, 12)
    recs, oracle = run_reporting(dev, pr, Q)
    b = max([p for p in held if p <= 5] + [0])
    assert b < 5, held  # the scenario needs a rebuild
    assert recs[-1][2] == oracle[0] == b * C
    assert pr.prompt_reuse()[2] == (5 - b) * C


def test_a_last_chunk_without_its_carries_is_computed_and_counted():
    dev, pr = _setup()
    P1 = toks(5 * C + 2, 5)
    run_reporting(dev, pr, P1)
    P2 = P1[: 2 * C + 3]  # ends inside the retained prompt, off a boundary: its last chunk is computed
    recs, oracle = run_reporting(dev, pr, P2)
    assert recs[-1][2] == oracle[0] == 2 * C


def test_empty_and_divergent_prompts_report_zero():
    dev, pr = _setup()
    P1 = toks(3 * C, 6)
    run_reporting(dev, pr, P1)
    run_reporting(dev, pr, P1)
    assert pr.prompt_reuse()[0] == 3 * C
    pr.note_empty()  # a declined request's empty chunk: its record reports 0, whatever the previous prompt reused
    assert pr.prompt_reuse() == (0, 0, 0) and pr.last_kind == "empty"
    recs, oracle = run_reporting(dev, pr, toks(2 * C + 1, 7))
    assert recs[-1][2] == oracle[0] == 0


def test_a_moved_back_last_chunk_recomputes_part_of_the_reused_prefix():
    """tt-d-gen #430: a final chunk that would pass max_seq_len is moved back and re-sends part of the prefix; the
    runner computes it from its (earlier) start, so the report drops to that start."""
    dev, pr = _setup()
    P1 = toks(3 * C, 23)
    run_reporting(dev, pr, P1)
    run_reporting(dev, pr, P1)
    assert pr.prompt_reuse()[0] == 3 * C
    assert not pr.begin_chunk(torch.tensor(P1[C : 2 * C]), C, 2 * C, True)
    assert pr.prompt_reuse()[0] == C and pr.last_kind == "computed"


def test_restored_chunks_are_reused_and_counted_as_restored():
    dev, pr = _setup(store=True)
    A1 = toks(4 * C + 3, 40)
    B1 = toks(3 * C + 5, 41)
    for P in (A1, B1):
        run_reporting(dev, pr, P, store=True)
    A2 = A1 + toks(2 * C, 42)  # A1's 4 full chunks come back from the store; resume at 4C on the spilled carries
    recs, oracle = run_reporting(dev, pr, A2, store=True)
    assert [r[4] for r in recs[:4]] == ["restored"] * 4
    assert recs[-1][2:4] == oracle == (4 * C, 4 * C)


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_report_equals_oracle(seed):
    """Conversations, siblings, truncations, cuts, empty chunks, pool sizes, mark modes, with and without the host
    store: at every prompt's last chunk the report equals what the device was actually asked to compute."""
    r = random.Random(seed)
    store = seed % 2 == 1
    n_ckpts = r.choice([0, 1, 2, 3, 5, 8])
    dev, pr = _setup(n_ckpts=n_ckpts, store=store)
    docs = [toks(r.randrange(1, 6 * C), 2000 + seed * 10 + k) for k in range(3)]
    history = []
    for _ in range(25):
        kind = r.random()
        if history and kind < 0.45:
            base = r.choice(history[-3:])
            P = base[: r.randrange(max(1, len(base) - 2 * C), len(base) + 1)] + toks(r.randrange(0, 3 * C), r.random())
        elif history and kind < 0.6:
            base = r.choice(history)
            P = base[: r.randrange(1, len(base) + 1)]
        else:
            P = r.choice(docs) + toks(r.randrange(0, 4 * C), r.random())
        if not P:
            continue
        if r.random() < 0.1:
            pr.note_empty()
        marks = r.random() < 0.7
        cut = r.randrange(1, len(chunks_of(len(P), C)) + 1) if r.random() < 0.15 else None
        recs, oracle = run_reporting(dev, pr, P, marks=marks, cut=cut, store=store)
        assert recs[-1][2:4] == oracle, (recs, oracle)
        # the running value never grows once a chunk was computed, and never exceeds what was sent so far
        for s, e, reused, restored, _k in recs:
            assert 0 <= restored <= reused <= e
        S = chunks_of(len(P), C, cut)[-1][1]
        history.append(P[:S])
