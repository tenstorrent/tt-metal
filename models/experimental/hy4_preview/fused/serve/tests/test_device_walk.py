# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The acceptance walk as the DEVICE would do it (goal50/x4 "L4", its host rung; no ttnn, nothing built on the
device): a model of what the root could decide from the ids alone, run beside the real Scheduler on an emulated
device, and compared with what the host hands to the next pass.

Today (DecodeModel.decode_blocks + Scheduler._decode_pass): the host reads a pass's ids, counts the leading drafts
that were right (a), commits a + 1 tokens, and writes the next block: row 0 the last committed token at P + a + 1,
rows 1 .. the drafts of row a, cut to the tokens the request may still take.
The device's walk (``DeviceWalk``), from what it holds: per row its fed token and position, per block its rows (the
host's layout, written when a binding changes) and the request's LAST position (start + max_new - 1: a row beyond
it idles), and the pass's own ids (HEAD's, the fill's, the two draft steps'):
    a = leading rows j >= 1 whose fed token equals HEAD's id of row j - 1
    row 0 := id[row a] at P + a + 1;  row j := the chain of row a (fill, step 1, step 2)[j - 1] at P + a + 1 + j
    a row whose position is beyond the request's last one idles.
The test: wherever a request goes on into the next decode pass on the same rows, the device's rows, tokens, positions
and drafts ARE the host's block, for every acceptance pattern; and every pass where they are not is one of the
host's own decisions, counted by kind: the request ended (its stop token, its length), its rows changed (a join, a
leave, a re-deal), it was not in the next pass. For the ended request the rows the device would run ONCE MORE
(seen by the host one pass late) are listed: they may write cache rows only at positions above the last committed
one and not beyond the request's last position (inside the frames reserved at admission), which no reader uses:
the store keeps a finished request's cache up to its prompt only (Scheduler._finish(cached=req.n))."""

import random

import numpy as np
import pytest

from models.experimental.hy4_preview.fused.kv_store.frames import FRAME_TOKENS as FRAME
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import BlockResult, EmulatedEngine
from models.experimental.hy4_preview.fused.serve.scheduler import Scheduler
from models.experimental.hy4_preview.fused.serve.tests.test_scheduler import Client

EOS, WRONG = 7, 3


class DeviceWalk:
    """What the chips would hold between two passes: row -> (token, position), None: idle."""

    def __init__(self, rows):
        self.row = [None] * rows

    def after_pass(self, block, ids, chain, last_position):
        """block: the rows that ran; ids / chain: HEAD's id and the three drafts of every row; the request's rows
        of the layout are block.rows + the rows the cut left idle (``all_rows``)."""
        rows, fed = block.rows, (block.token,) + tuple(block.drafts)
        a = 0
        while a + 1 < len(rows) and fed[a + 1] == ids[rows[a]]:
            a += 1
        position = block.position + a + 1
        nxt = (ids[rows[a]],) + tuple(chain[rows[a]])
        return a, position, nxt


class WalkedEngine(EmulatedEngine):
    """The emulated device with a TEXT (a request's token at a position is a function of both) and drafts that
    are right by the measured histogram; every pass's ids are walked twice, by the host as today and by
    ``DeviceWalk``, and the device's state is held against the next pass's blocks."""

    def __init__(self, cfg, stops=None):
        super().__init__(cfg)
        self.walk = DeviceWalk(cfg.rows)
        self.stops = stops or {}  # start position -> the position whose token is EOS
        self.last = {}  # start -> the request's last position (the layout's limit page)
        self.tables = None
        self.table_version = 0
        self.expect = {}  # start -> (rows of the layout, position, tokens of rows 0 .., the table version)
        self.kinds = {}
        self.stale = []  # (start, the rows' positions the device would run once more, last committed, last position)
        self.patterns = {}
        self.passes = 0

    def text(self, start, position):
        stop = self.stops.get(start)
        if stop is not None and position >= stop:
            return EOS
        return 1000 + (start * 7919 + position * 104729) % 100000

    def write_tables(self, tables):
        super().write_tables(tables)
        self.table_version += 1
        self.layout = {tuple(rows): slot for slot, rows in tables.get("blocks", {}).items()}

    def note(self, kind):
        self.kinds[kind] = self.kinds.get(kind, 0) + 1

    def decode_blocks(self, blocks):
        self.passes += 1
        self.count["decode"] += 1
        seen = set()
        for b in blocks:  # ---- the device's state against what the host hands over
            seen.add(b.start)
            want = self.expect.pop(b.start, None)
            if want is None:
                self.note("a request's first block (the host writes it: a join)")
                continue
            rows, position, tokens, version, last = want
            live = [j for j in range(len(rows)) if position + j <= last]
            dev = (tuple(rows[j] for j in live), position, tuple(tokens[j] for j in live))
            host = (tuple(b.rows), b.position, (b.token,) + tuple(b.drafts))
            if version != self.table_version:
                self.note("the rows were dealt again in between (a table write: a join or a leave)")
            else:
                assert dev == host, (dev, host)
                self.note("THE DEVICE'S STATE IS THE HOST'S BLOCK")
        for start, (rows, position, tokens, version, last) in list(self.expect.items()):
            if start not in seen:  # (the request is not in this pass: it ended, or lost its rows)
                self.expect.pop(start)
                live = [position + j for j in range(len(rows)) if position + j <= last]
                kind = self.ended.pop(start, "the request lost its rows (a re-deal or a cancel)")
                self.note(f"the request is not in the next pass: {kind}; the device would run {len(live)} stale rows")
                self.stale.append((start, live, position, last))
        out = []
        ids, chain = {}, {}
        for b in blocks:  # ---- the emulated device: every row's id and its chain of three drafts
            fed = (b.token,) + tuple(b.drafts)
            for j, r in enumerate(b.rows):
                q = b.position + j
                right = j == 0 or fed[j] == self.text(b.start, q)  # (row 0's token is committed: the prompt's last one at first)
                ids[r] = self.text(b.start, q + 1) if right else WRONG
                d = self._rng.choices((0, 1, 2, 3), weights=self._hist)[0] if right else 0
                chain[r] = tuple(self.text(b.start, q + 2 + i) if i < d else WRONG for i in range(3))
            # ---- the host's walk (DecodeModel.decode_blocks, chain "rows")
            a = 0
            while a < len(b.drafts) and b.drafts[a] == ids[b.rows[a]]:
                a += 1
            nxt = ((ids[b.rows[a]],) + chain[b.rows[a]])[1 : 1 + b.want]
            out.append(BlockResult(a, tuple(ids[r] for r in b.rows[: a + 1]), tuple(nxt)))
            self.patterns[(len(b.drafts), a)] = self.patterns.get((len(b.drafts), a), 0) + 1
            # ---- the device's walk, from the fed tokens and the ids alone
            da, position, tokens = self.walk.after_pass(b, ids, chain, self.last[b.start])
            assert da == a
            all_rows = self.rows_of.get(b.start, tuple(b.rows))
            self.expect[b.start] = (all_rows, position, tokens[: len(all_rows)], self.table_version, self.last[b.start])
        self.rows_in_passes += sum(len(b.rows) for b in blocks)
        return out


def run(users, wants, stops=(), rows=8, block_max=4, seed=3, **kw):
    cfg = ServeConfig.load(time_scale=0.0, pass_rows=True, rows=rows, block_max=block_max, kv_tokens=400 * FRAME, accept_seed=seed, **kw)
    eng = WalkedEngine(cfg)
    eng.rows_of, eng.ended = {}, {}
    sched = Scheduler(cfg, eng, eos_id=EOS)
    client = Client(sched)
    rng = np.random.default_rng(seed)
    reqs = []
    for i, m in enumerate(wants):
        n = 4100 + 300 * i + int(rng.integers(0, 50))
        req = client.send(rng.integers(1000, 120000, n).astype(np.int32), m, ignore_eos=False)
        eng.last[n - 1] = n - 1 + m - 1
        if i in stops:
            eng.stops[n - 1] = n - 1 + stops[i]
        reqs.append(req)
    # the layout as the device would hold it: a request's rows, taken where the scheduler deals them
    deal = sched._layout

    def layout():
        deal()
        eng.rows_of = {r.n - 1: tuple(r.block_rows) for r in sched.rows if r is not None}

    sched._layout = layout
    finish = sched._finish

    def finished(req, reason, cached):
        eng.ended[req.n - 1] = f"it ended on its {'stop token' if reason == 'stop' else 'length'}"
        return finish(req, reason, cached)

    sched._finish = finished
    sched.start()
    reasons = client.wait(*reqs, timeout=120)
    sched.stop()
    assert sched.fatal is None, sched.fatal
    return eng, sched, reqs, reasons, client


@pytest.mark.parametrize("users, block_max", [(1, 4), (3, 4), (8, 4), (8, 2), (11, 4)])
def test_device_walk_is_the_hosts(users, block_max):
    wants = [37, 5, 64, 1, 2, 50, 23, 41, 3, 60, 17][:users]
    stops = {i: 1 + (7 * i) % max(1, wants[i] - 1) for i in range(users) if i % 3 == 1 and wants[i] > 2}
    eng, sched, reqs, reasons, client = run(users, wants, stops, block_max=block_max)
    for i, (req, why) in enumerate(zip(reqs, reasons)):
        assert why == ("stop" if i in stops else "length"), (i, why)
        text = [eng.text(req.n - 1, req.n - 1 + k) for k in range(1, len(client.out.get(req.rid, [])) + 1)]
        assert client.out.get(req.rid, []) == text, "the committed tokens are the text"
    assert eng.kinds.get("THE DEVICE'S STATE IS THE HOST'S BLOCK", 0) > 0
    for start, live, position, last in eng.stale:  # the one stale row-pass of an ended request
        assert all(position <= q <= last for q in live), (start, live, position, last)


def test_device_walk_counts():
    """A longer run in r17's shape (8 users, blocks of up to 4, outputs of 30 to 3,000 tokens, one request in three
    ending on a stop token): how often the device's state is the host's block, and what the other passes are."""
    rng = random.Random(5)
    wants = [rng.choice((30, 60, 120, 250, 500, 900, 1500, 3000)) for _ in range(40)]
    stops = {i: rng.randrange(2, wants[i]) for i in range(40) if i % 3 == 0}
    eng, sched, reqs, reasons, client = run(40, wants, stops, policy="ratio", policy_k=4)
    total = sum(eng.kinds.values())
    lines = [f"{v:6d}  {100 * v / total:5.1f} %  {k}" for k, v in sorted(eng.kinds.items(), key=lambda kv: -kv[1])]
    stale = [len(live) for _, live, _, _ in eng.stale]
    print(f"\nHY4_WALK {eng.passes} decode passes, {total} block hand-overs of {len(reqs)} requests ({sum(wants)} tokens asked):")
    print("\n".join("HY4_WALK " + line for line in lines))
    print(f"HY4_WALK acceptance patterns (drafts, accepted) -> blocks: {dict(sorted(eng.patterns.items()))}")
    print(f"HY4_WALK stale row-passes at request ends: {len(stale)}, rows each {sorted(set(stale))}, {sum(stale)} rows in all against {eng.rows_in_passes} served rows")
    assert all(position <= q <= last for _, live, position, last in eng.stale for q in live)
