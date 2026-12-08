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
import time

import numpy as np
import pytest

from models.experimental.hy4_preview.fused.kv_store.frames import FRAME_TOKENS as FRAME
from models.experimental.hy4_preview.fused.model import walk as W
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


class WalkPages:
    """The device's pages (fused/model/walk.py) as the host-written passes and the root's walk leave them."""

    def __init__(self):
        self.page = [0] * 8 + [W.IDLE] * 8 + [0] * 16
        self.ids = [[0] * 8 for _ in range(4)]

    def host_pass(self, blocks, layout, last):
        """A pass the host writes: every row's token and position; the wiring and the limits with the tables."""
        self.page = [0] * 8 + [W.IDLE] * 8 + [0] * 16
        for start, rows in layout.items():
            for k, r in enumerate(rows):
                self.page[16 + r] = W.wiring_word(rows[0], k, len(rows))
                self.page[24 + r] = last[start]
        for b in blocks:
            fed = (b.token,) + tuple(b.drafts)
            for j, r in enumerate(b.rows):
                self.page[r], self.page[8 + r] = fed[j], b.position + j

    def device_pass(self):
        tokens, positions = W.walk(self.page, *self.ids, [0] * 8)
        self.page[0:8], self.page[8:16] = tokens, positions
        return tokens, positions

    def outputs(self, ids, chain):
        self.ids = [[ids.get(r, 0) for r in range(8)]] + [
            [chain.get(r, (0, 0, 0))[i] for r in range(8)] for i in range(3)
        ]


class WalkedEngine(EmulatedEngine):
    """The emulated device with a TEXT (a request's token at a position is a function of both) and drafts that
    are right by the measured histogram; every pass's ids are walked twice, by the host as today and by
    ``DeviceWalk``, and the device's state is held against the next pass's blocks."""

    def __init__(self, cfg, stops=None):
        super().__init__(cfg)
        self.model_walk = DeviceWalk(cfg.rows)
        self.stops = stops or {}  # start position -> the position whose token is EOS
        self.last = {}  # start -> the request's last position (the layout's limit page)
        self.tables = None
        self.table_version = 0
        self.expect = {}  # start -> (rows of the layout, position, tokens of rows 0 .., the table version)
        self.kinds = {}
        self.stale = []  # (start, the rows' positions the device would run once more, last committed, last position)
        self.patterns = {}
        self.passes = 0
        self.pages = WalkPages()
        self.page_version = None  # the table version the pages were written at (None: the next pass is the host's)
        self.page_passes = {"the device's pages give the host's pass, every row": 0, "a host-written pass": 0}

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
        # ---- the pages: a device pass when nothing but the walk changed since the pass before, else the host's
        same = (
            self.page_version == self.table_version
            and seen == self.page_starts
            and all(s in self.rows_of for s in seen)
        )
        if same:
            tokens, positions = self.pages.device_pass()
            want_t, want_p = [0] * 8, [W.IDLE] * 8
            for b in blocks:
                fed = (b.token,) + tuple(b.drafts)
                for j, r in enumerate(b.rows):
                    want_t[r], want_p[r] = fed[j], b.position + j
            assert (tokens, positions) == (want_t, want_p), (tokens, positions, want_t, want_p)
            self.page_passes["the device's pages give the host's pass, every row"] += 1
        else:
            self.pages.host_pass(blocks, {b.start: self.rows_of.get(b.start, tuple(b.rows)) for b in blocks}, self.last)
            self.page_version, self.page_starts = self.table_version, set(seen)
            self.page_passes["a host-written pass"] += 1
        out = []
        ids, chain = {}, {}
        for b in blocks:  # ---- the emulated device: every row's id and its chain of three drafts
            fed = (b.token,) + tuple(b.drafts)
            for j, r in enumerate(b.rows):
                q = b.position + j
                right = j == 0 or fed[j] == self.text(
                    b.start, q
                )  # (row 0's token is committed: the prompt's last one at first)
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
            da, position, tokens = self.model_walk.after_pass(b, ids, chain, self.last[b.start])
            assert da == a
            all_rows = self.rows_of.get(b.start, tuple(b.rows))
            self.expect[b.start] = (all_rows, position, tokens[: len(all_rows)], self.table_version, self.last[b.start])
        self.pages.outputs(ids, chain)
        self.rows_in_passes += sum(len(b.rows) for b in blocks)
        return out


def run(users, wants, stops=(), rows=8, block_max=4, seed=3, **kw):
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, rows=rows, block_max=block_max, kv_tokens=400 * FRAME, accept_seed=seed, **kw
    )
    eng = WalkedEngine(cfg)
    eng.rows_of, eng.ended, eng.page_starts = {}, {}, set()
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
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    wants = [rng.choice((30, 60, 120, 250, 500, 900, 1500, 3000)) for _ in range(40)]
    # bearer:disable python_lang_weak_random
    stops = {i: rng.randrange(2, wants[i]) for i in range(40) if i % 3 == 0}
    eng, sched, reqs, reasons, client = run(40, wants, stops, policy="ratio", policy_k=4)
    total = sum(eng.kinds.values())
    lines = [f"{v:6d}  {100 * v / total:5.1f} %  {k}" for k, v in sorted(eng.kinds.items(), key=lambda kv: -kv[1])]
    stale = [len(live) for _, live, _, _ in eng.stale]
    print(
        f"\nHY4_WALK {eng.passes} decode passes, {total} block hand-overs of {len(reqs)} requests ({sum(wants)} tokens asked):"
    )
    print("\n".join("HY4_WALK " + line for line in lines))
    print(f"HY4_WALK passes by who writes them (the pages of fused/model/walk.py): {eng.page_passes}")
    print(f"HY4_WALK acceptance patterns (drafts, accepted) -> blocks: {dict(sorted(eng.patterns.items()))}")
    print(
        f"HY4_WALK stale row-passes at request ends: {len(stale)}, rows each {sorted(set(stale))}, {sum(stale)} rows in all against {eng.rows_in_passes} served rows"
    )
    assert all(position <= q <= last for _, live, position, last in eng.stale for q in live)


# ================================================================================================================
# FORM (a) AS BUILT: the REAL Scheduler's walk path (_decode_pass_walk) and walk.WalkDriver (the object DecodeModel
# runs on the board) on EMULATED CHIPS: pages in "DRAM", the walk in "IN" (walk.walk on the chips' own pages: the
# host's mirror is not consulted), a text, and a cache that knows which of its rows were written from the right
# token: a row's output is right only if its own token is right AND every row of its conversation below it is.
# So a pass that walked wrongly, a host write that came too late or a stale row below a committed position shows
# as a wrong token at the client.


class Chips:
    def __init__(self, engine, clear_forced=True):
        self.e, self.clear = engine, clear_forced
        self.page = [0] * 8 + [W.IDLE] * 8 + [0] * 16
        self.forced = [0] * 16
        self.read = [[0] * 16 for _ in range(4)] + [[0] * 8 + [W.IDLE] * 8]  # ids, fill, step 1, step 2, what was fed
        self.owner = [None] * 8  # the tables: row -> conversation (its start)
        self.good, self.late = {}, {}  # start -> every position below it holds a right row; rows written above it
        self.rows_run = 0

    def write(self, s, q, right):
        g = self.good[s]
        if q < g:
            if not right:
                self.good[s] = q  # (a committed row overwritten from a wrong token)
        elif q == g:
            if right:
                g += 1
                while self.late[s].pop(g, False):
                    g += 1
                self.good[s] = g
        else:
            self.late[s][q] = right

    def run(self):
        e = self.e
        tokens, positions = W.walk(self.page, *self.read[:4], self.forced)
        self.page[0:8], self.page[8:16] = tokens, positions
        if self.clear:
            self.forced = W.forced_after(self.forced)
        ids, chain = [0] * 16, [[0] * 16 for _ in range(3)]
        for r in sorted(range(8), key=lambda r: positions[r]):
            q = positions[r]
            if q >= W.IDLE_FROM:
                continue
            s = self.owner[r]
            assert s is not None, f"row {r} runs at {q} and the tables bind it to nobody"
            assert s <= q <= e.last[s], f"row {r}: position {q} outside the request's [{s}, {e.last[s]}]"
            self.good.setdefault(s, s)
            self.late.setdefault(s, {})
            fed_right = tokens[r] == e.text(s, q)
            right = fed_right and q <= self.good[s]
            self.write(s, q, fed_right)
            ids[r] = e.text(s, q + 1) if right else WRONG
            d = e._rng.choices((0, 1, 2, 3), weights=e._hist)[0] if right else 0
            for i in range(3):
                chain[i][r] = e.text(s, q + 2 + i) if i < d else WRONG
            self.rows_run += 1
        self.read = [ids] + chain + [list(tokens) + list(positions)]


class WalkEngine(EmulatedEngine):
    """The engine as BoardEngine is with HY4_DM_WALK=1: decode_blocks(blocks, ahead), in_flight, drop_flight."""

    walk = True

    def __init__(self, cfg, clear_forced=True):
        super().__init__(cfg)
        self.chips = Chips(self, clear_forced)
        self.problems = []
        self.wd = W.WalkDriver(self, log=self.problems.append)
        self.queued, self.ordinal, self.ahead_refused = None, 0, None
        self.first, self.last, self.stops = {}, {}, {}
        self.host_writes = self.asked = 0

    def text(self, start, position):
        if position == start:
            return self.first[start]  # (the prompt's last token: the first decode pass runs it)
        stop = self.stops.get(start)
        if stop is not None and position >= stop:
            return EOS
        return 1000 + (start * 7919 + position * 104729) % 100000

    # ---- the serving loop's engine
    @property
    def in_flight(self):
        return self.wd.in_flight

    def drop_flight(self):
        return self.wd.drop()

    def walk_stats(self):
        return dict(self.wd.c)

    def _at_rest(self, what):
        assert not self.wd.in_flight and self.queued is None, f"{what} while a decode pass is queued ahead"

    def copy_in(self, pairs):
        self._at_rest("copy_in")
        super().copy_in(pairs)

    def copy_out(self, pairs):
        self._at_rest("copy_out")
        super().copy_out(pairs)

    def copy_pool(self, pairs):
        self._at_rest("copy_pool")
        super().copy_pool(pairs)

    def host_push(self, pairs):
        self._at_rest("a push to the host tier")
        super().host_push(pairs)

    def host_pull(self, pairs):
        self._at_rest("a pull from the host tier")
        super().host_pull(pairs)

    def prefill_pass(self, start, end, ids):
        self._at_rest("a prefill pass")
        super().prefill_pass(start, end, ids)

    def write_tables(self, tables):
        self._at_rest("a table write")
        super().write_tables(tables)

    def decode_pass(self, steps):
        raise AssertionError("the plain pass is not emulated here")

    def decode_blocks(self, blocks, ahead=False):
        self.count["decode"] += 1
        self.rows_in_passes += sum(len(b.rows) for b in blocks)
        self.asked += bool(ahead)
        return [BlockResult(*r) for r in self.wd.decode_blocks(blocks, ahead)]

    # ---- WalkDriver's device
    def _queue(self):
        assert self.queued is None, "a pass queued behind a pass that was not read"
        self.ordinal += 1
        self.chips.run()
        self.queued = self.ordinal
        return self.ordinal

    def walk_write(self, blocks, tokens, positions, page, forced, rows):
        assert self.queued is None, "a host write beside a queued pass"
        self.host_writes += 1
        self.chips.page, self.chips.forced = list(page), list(forced)
        self.chips.owner = [None] * 8
        for b in blocks:
            for k in range(b.want + 1):
                self.chips.owner[b.rows[0] + k] = b.start
            if b.position == b.start:
                self.first[b.start] = b.token
        return self._queue()

    def walk_queue(self):
        return self._queue()

    def walk_fed(self, h, tokens, positions):
        pass

    def walk_collect(self, h):
        assert self.queued == h, (self.queued, h)
        self.queued = None
        r = self.chips.read
        return W.Read(r[0], r[1], r[2], r[3], list(r[4]), 2)

    def walk_step_live(self, row, position, i):
        return True

    def walk_sync(self):
        self.queued = None


def run_walk(
    wants, stops=(), later=(), cancel=(), rows=8, block_max=4, seed=3, clear_forced=True, faults=(), timeout=120, **kw
):
    """wants: the requests' output limits; stops: {request: tokens before its stop token}; later: requests sent
    while the loop runs; cancel: {request: tokens after which the client cancels it}; faults: [(decode pass,
    WalkDriver.fault)]."""
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, rows=rows, block_max=block_max, kv_tokens=400 * FRAME, accept_seed=seed, **kw
    )
    eng = WalkEngine(cfg, clear_forced)
    sched = Scheduler(cfg, eng, eos_id=EOS)
    assert sched._walk
    client = Client(sched)
    rng = np.random.default_rng(seed)
    prompts = []
    for i, m in enumerate(wants):
        n = 4100 + 300 * i + int(rng.integers(0, 50))
        prompts.append(rng.integers(1000, 120000, n).astype(np.int32))
        eng.last[n - 1] = n - 1 + m - 1
        if i in stops:
            eng.stops[n - 1] = n - 1 + stops[i]
    faults = sorted(faults)
    blocks_of = eng.decode_blocks

    def decode_blocks(blocks, ahead=False):
        if faults and eng.wd.fault is None and eng.count["decode"] >= faults[0][0]:
            eng.wd.fault = faults.pop(0)[1]  # (taken by the next host-written pass)
        return blocks_of(blocks, ahead)

    eng.decode_blocks = decode_blocks
    reqs = [None] * len(wants)

    def send(i):
        emit_cancel = cancel.get(i) if isinstance(cancel, dict) else None
        reqs[i] = client.send(prompts[i], wants[i], ignore_eos=False)
        if emit_cancel is not None:
            req, inner = reqs[i], reqs[i].emit

            def emit(tok, fin):
                inner(tok, fin)
                if tok is not None and req.generated >= emit_cancel:
                    sched.cancel(req)

            req.emit = emit

    for i in range(len(wants)):
        if i not in later:
            send(i)
    sched.start()
    for i in sorted(later):
        time.sleep(0.002)
        send(i)
    try:
        reasons = client.wait(*reqs, timeout=timeout)
    finally:
        sched.stop()
    return eng, sched, reqs, reasons, client


def text_of(eng, req, n):
    return [eng.text(req.n - 1, req.n - 1 + k) for k in range(1, n + 1)]


def test_walk_pages_a_device_pass_does_not_take_the_hosts_rows_again():
    """The forced page: a host-written pass forces every row; the pass behind it is the WALK's only if the root
    cleared the page (the committed kernel of 6b1d4d26b93 did not, and the first model of the walk passed zeros
    for it on every device pass, which hid it)."""
    wiring = [W.wiring_word(0, k, 2) for k in range(2)] + [0] * 6
    page, forced, fed = W.host_page([11, 12] + [None] * 6, [100, 101] + [None] * 6, wiring, [500] * 8)
    assert fed == ([11, 12] + [0] * 6, [100, 101] + [W.IDLE] * 6)
    page[0:8], page[8:16] = fed  # (the root writes back what it fed)
    ids, fill, s1, s2 = [12, 77] + [0] * 6, [5, 78] + [0] * 6, [0] * 8, [0] * 8  # (the draft 12 was right)
    cleared = W.forced_after(forced)
    assert not any(cleared)
    assert W.walk(page, ids, fill, s1, s2, cleared) == ([77, 78] + [0] * 6, [102, 103] + [W.IDLE] * 6)
    assert W.walk(page, ids, fill, s1, s2, forced) == fed, "a page left as it is gives the host's pass again"
    sticky = W.host_page([11, 12] + [None] * 6, [100, 101] + [None] * 6, wiring, [500] * 8, sticky=True)[1]
    assert W.forced_after(sticky) == sticky  # (time_pass: the same pass at every replay)


@pytest.mark.parametrize("users, block_max", [(1, 4), (3, 4), (8, 4), (8, 2), (11, 4)])
def test_walk_loop_serves_the_text(users, block_max):
    wants = [37, 5, 64, 1, 2, 50, 23, 41, 3, 60, 17][:users]
    stops = {i: 1 + (7 * i) % max(1, wants[i] - 1) for i in range(users) if i % 3 == 1 and wants[i] > 2}
    eng, sched, reqs, reasons, client = run_walk(
        wants, stops, later={i for i in range(users) if i % 4 == 2}, block_max=block_max
    )
    assert sched.fatal is None, sched.fatal
    for i, (req, why) in enumerate(zip(reqs, reasons)):
        assert why == ("stop" if i in stops else "length"), (i, why)
        got = client.out.get(req.rid, [])
        assert got == text_of(eng, req, len(got)), f"request {i}: the committed tokens are the text"
        assert len(got) == (stops[i] - 1 if i in stops else wants[i]), (i, len(got))
    c = eng.wd.c
    assert c["mismatch"] == 0 and not eng.problems, eng.problems
    assert c["host"] == eng.host_writes and c["host"] + c["device"] == sched.c["decode_passes"]
    assert c["ahead"] == c["device"] + c["dropped"] == sched.c.get("walk_ahead", 0) + sched.c.get("walk_dropped", 0)
    hosts = sum(v for k, v in sched.c.items() if k.startswith("walk_host_"))
    assert hosts == c["host"], (hosts, c)
    assert not eng.wd.in_flight and eng.queued is None


def test_walk_loop_stops_when_the_forced_page_is_left():
    """Chips whose root does NOT clear the forced page: the pass queued behind a host-written one runs the host's
    rows again, below the position the loop has committed meanwhile. The driver sees it in what the device says it
    fed and stops the loop (nothing of that pass is served)."""
    eng, sched, reqs, reasons, client = run_walk([40, 30], clear_forced=False)
    assert sched.fatal is not None and "WalkMismatch" in sched.fatal and "below their committed position" in sched.fatal
    assert all(str(r).startswith("error") for r in reasons), reasons
    assert eng.wd.c["mismatch"] == 1 and eng.wd.c["fallback"] == 0
    for req in reqs:
        got = client.out.get(req.rid, [])
        assert got == text_of(eng, req, len(got)), "what was sent before the stop is the text"


def test_walk_loop_falls_back_on_a_pass_it_cannot_explain():
    """The device holds a limit the host does not (a wrong page on ONE host-written pass): the pass queued behind it
    idles the block where the host's walk runs it. Seen in the read pack's fifth page; both passes' results are
    dropped, the blocks run again host-written; the text does not change."""
    eng, sched, reqs, reasons, client = run_walk(
        [300, 200, 120, 90, 80, 70], faults=[(5, "last"), (30, "last"), (31, "last")]
    )
    assert sched.fatal is None, sched.fatal
    c = eng.wd.c
    # (a fault on a host-written pass with no pass queued behind it is overwritten by the next host-written pass unseen)
    assert c["faults"] == 3 and 1 <= c["mismatch"] == c["fallback"] <= 3, c
    assert len(eng.problems) == c["mismatch"] and all("MISMATCH" in p for p in eng.problems)
    for req, why in zip(reqs, reasons):
        assert why == "length" and client.out[req.rid] == text_of(eng, req, req.max_new)
    assert sched.stats()["walk"]["fallback"] == c["fallback"]
    print(
        f"\nHY4_WALKLOOP faults {c['faults']}, mismatches seen {c['mismatch']}, fallbacks {c['fallback']}: {eng.problems[0][:300]}"
    )


@pytest.mark.parametrize("fault", ["below", "stop"])
def test_walk_loop_ends_cleanly_on_what_it_cannot_serve(fault):
    """WalkMismatch (the device ran a row below a committed position; a host-written pass was not fed what the
    host wrote): the device loop ends with nothing queued, every request in flight gets an error, a request sent
    afterwards is answered with an error at once, the engine is at rest (it can be closed the normal way)."""
    eng, sched, reqs, reasons, client = run_walk([300, 200], faults=[(15, fault)])
    assert sched.fatal is not None and "WalkMismatch" in sched.fatal
    # (the fault is taken by the first host-written pass behind pass 15: a request may have ended before it)
    assert str(reasons[0]).startswith("error") and all(
        str(r).startswith("error") or r == "length" for r in reasons
    ), reasons
    assert not eng.wd.in_flight and eng.queued is None, "nothing is queued when the loop ends"
    late = client.send(np.arange(10, dtype=np.int32) + 1000, 5)
    assert client.wait(late, timeout=5) == ["error: the device loop has ended"]
    for req in reqs:
        got = client.out.get(req.rid, [])
        assert got == text_of(eng, req, len(got))


def test_walk_loop_cancel_inside_a_block_and_a_new_conversation():
    """A cancel while the request's block runs (seen one pass late: the pass queued ahead runs its rows once
    more), a stop token inside a block, and requests that arrive afterwards into the freed rows."""
    wants = [200, 150, 90, 120, 60]
    eng, sched, reqs, reasons, client = run_walk(wants, stops={1: 33}, cancel={0: 41}, later={3, 4})
    assert sched.fatal is None, sched.fatal
    assert reasons[0] == "cancelled" and reasons[1] == "stop" and reasons[2:] == ["length"] * 3, reasons
    for i, req in enumerate(reqs):
        got = client.out.get(req.rid, [])
        assert got == text_of(eng, req, len(got)), i
    assert len(client.out[reqs[1].rid]) == 32 and 41 <= len(client.out[reqs[0].rid]) < 200
    assert eng.wd.c["mismatch"] == 0 and eng.wd.c["stale_rows"] > 0, eng.wd.c
    assert not eng.wd.in_flight


def test_walk_loop_counts():
    """r17's shape (8 users, blocks of up to 4, outputs of 30 to 3,000 tokens, one request in three ending on a stop
    token, prefill : decode 1 : 4): the passes by who writes them and why."""
    rng = random.Random(5)
    # bearer:disable python_lang_weak_random
    wants = [rng.choice((30, 60, 120, 250, 500, 900, 1500, 3000)) for _ in range(40)]
    # bearer:disable python_lang_weak_random
    stops = {i: rng.randrange(2, wants[i]) for i in range(40) if i % 3 == 0}
    eng, sched, reqs, reasons, client = run_walk(wants, stops, policy="ratio", policy_k=4, timeout=300)
    assert sched.fatal is None, sched.fatal
    for i, (req, why) in enumerate(zip(reqs, reasons)):
        got = client.out.get(req.rid, [])
        assert why == ("stop" if i in stops else "length") and got == text_of(eng, req, len(got)), i
    c, s = eng.wd.c, sched.c
    passes = s["decode_passes"]
    print(
        f"\nHY4_WALKLOOP {passes} decode passes for {len(reqs)} requests, {s['tokens']} tokens, {s['prefill_passes']} prefill passes"
    )
    print(
        f"HY4_WALKLOOP the device's own passes (queued ahead, no host write): {c['device']} = {100 * c['device'] / passes:.1f} %; host-written: {c['host']}"
    )
    print(
        "HY4_WALKLOOP host-written by why: "
        + ", ".join(f"{k[10:]} {v}" for k, v in sorted(s.items()) if k.startswith("walk_host_"))
    )
    print(
        f"HY4_WALKLOOP queued ahead and run for nobody: {c['dropped']}; stale rows {c['stale_rows']} in {c['stale_passes']} passes (rows the chips ran: {eng.chips.rows_run}); mismatches {c['mismatch']}"
    )
    assert c["mismatch"] == 0 and c["host"] + c["device"] == passes


def test_walk_ahead_behind_a_held_line_past_the_patience():
    """A request behind a held admission line is not tried again (Scheduler._admit stops at the head that has waited
    max_wait_s). Its age must not keep _kv_pending() True (H3's clock counts only waits for a tier of requests the
    last admission tried), or every turn admits again and no decode pass is queued ahead. Pool of 3 frames, no
    tiers: a fills it and decodes long; b does not fit and holds the line; c waits behind it; both are older than
    the patience."""
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, rows=8, block_max=4, kv_tokens=3 * FRAME, accept_seed=3, max_wait_s=0.05,
        tier_patience_s=0.3,
    )  # fmt: skip
    eng = WalkEngine(cfg, True)
    sched = Scheduler(cfg, eng, eos_id=EOS)
    assert sched._walk
    client = Client(sched)
    rng = np.random.default_rng(3)
    pa = rng.integers(1000, 120000, 2 * FRAME + 100).astype(np.int32)
    eng.last[len(pa) - 1] = len(pa) - 1 + 3000 - 1
    a = client.send(pa, 3000, ignore_eos=False)  # 3 frames: the whole pool
    for _ in range(200):
        sched.turn()
        if a.state == "decode" and a.generated > 20:
            break
    assert a.state == "decode", a.state
    b = client.send(rng.integers(1000, 120000, FRAME + 5).astype(np.int32), 4)
    c = client.send(rng.integers(1000, 120000, FRAME + 9).astype(np.int32), 4)
    for _ in range(3):
        sched.turn()
    assert b.state == c.state == "kv"
    for r in (b, c):  # (both have waited longer than max_wait_s and than the patience)
        r.t_submit -= 100.0
    sched._kv_dirty = True  # (an admission once more: b holds the line, c is not reached)
    for _ in range(4):  # (a turn behind a pass queued ahead runs that pass only; the next one admits)
        sched.turn()
    assert not sched._kv_pending() and sched._patience_at is None and c.t_tier is None
    c0 = dict(sched.c)
    for _ in range(100):
        sched.turn()
    assert a.state == "decode" and b.state == c.state == "kv"
    d = {k: sched.c.get(k, 0) - c0.get(k, 0) for k in set(sched.c) | set(c0)}
    assert d.get("walk_ahead", 0) >= 90 and d.get("walk_host_policy", 0) <= 5, d
    assert d.get("kv_waits", 0) == 0, d
    sched.rest()


# THE KV TIERS BESIDE THE WALK (Scheduler._tier_step, _walk_ahead "move"): pushes and pulls are device calls the host
# makes between two host-written passes (WalkEngine asserts that no pass is queued ahead then); a pass queued ahead
# is not queued while someone waits for a move.
def _walk_loop(kv_frames, host_frames):
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, rows=8, block_max=4, kv_tokens=kv_frames * FRAME, accept_seed=3,
        host_tokens=host_frames * FRAME, host_slice_s=0.006,
    )  # fmt: skip
    eng = WalkEngine(cfg, True)
    sched = Scheduler(cfg, eng, eos_id=EOS)
    assert sched._walk and sched.host_frames == host_frames
    return eng, sched, Client(sched)


def _send(eng, client, ids, max_new):
    eng.last[len(ids) - 1] = len(ids) - 1 + max_new - 1
    return client.send(ids, max_new, ignore_eos=False)


def _until(sched, what, turns=3000):
    for _ in range(turns):
        if what():
            return
        sched.turn()
    raise AssertionError("not reached")


def _host_written(sched):
    return sum(v for k, v in sched.c.items() if k.startswith("walk_host_"))


def test_walk_with_moves():
    """The walk through a pool that forces parks: one row decodes a long answer while conversations of two frames
    come one after the other through a pool of six frames (each parks the least recently used: a push of two
    frames, one a host-written pass), then the first ones return (pulls). Every text is right, no move runs while
    a pass is queued ahead (WalkEngine._at_rest), and the passes the host wrote because of moves are counted."""
    eng, sched, client = _walk_loop(6, 24)
    rng = np.random.default_rng(8)
    long = _send(eng, client, rng.integers(1000, 120000, 1000).astype(np.int32), 3000)
    _until(sched, lambda: long.generated > 20)
    prompts, done = [], []
    for i in range(6):
        prompts.append(rng.integers(1000, 120000, FRAME + 500 + 100 * i).astype(np.int32))
        r = _send(eng, client, prompts[-1], 30)
        _until(sched, lambda: r.rid in client.done)
        done.append(r)
    for i in range(3):  # (second turns: pulled back beside the decoding row)
        r = _send(eng, client, np.concatenate([prompts[i], rng.integers(1000, 120000, 40).astype(np.int32)]), 30)
        _until(sched, lambda: r.rid in client.done)
        assert r.kind == "continue"
        done.append(r)
    sched.cancel(long)
    _until(sched, lambda: long.rid in client.done)
    for r in done:
        assert client.done[r.rid] == "length" and client.out[r.rid] == text_of(eng, r, 30)
    assert client.out[long.rid] == text_of(eng, long, len(client.out[long.rid]))
    s = sched.store.stats
    assert s.host_parks > 0 and s.host_restores == 3 and s.reprefill_tokens == 0, vars(s)
    assert eng.count["host_push"] > s.host_parks and eng.count["host_pull"] > 3  # (in slices of a frame)
    assert eng.wd.c["mismatch"] == 0 and not eng.problems
    assert sched.c.get("walk_host_move", 0) > 0, {k: v for k, v in sched.c.items() if k.startswith("walk")}
    sched.rest()
    assert not eng.wd.in_flight and eng.queued is None
    sched.store.check()


def test_a_return_is_not_held_by_the_walk():
    """One row decodes a long answer (nothing else arrives, ends or is cancelled) while a parked conversation of 6
    frames returns: its victim's push and its pull run one frame a host-written pass, and its first prefill pass
    comes within its 6 frames + 2 host-written passes of its grant."""
    eng, sched, client = _walk_loop(10, 20)
    rng = np.random.default_rng(4)
    pp = rng.integers(1000, 120000, 6 * FRAME - 200).astype(np.int32)
    p = _send(eng, client, pp, 4)
    _until(sched, lambda: p.rid in client.done)
    q = _send(eng, client, rng.integers(1000, 120000, 6 * FRAME - 300).astype(np.int32), 4)
    _until(sched, lambda: q.rid in client.done)
    assert sched.store.state(p.key) == "host"
    long = _send(eng, client, rng.integers(1000, 120000, 1000).astype(np.int32), 3000)
    _until(sched, lambda: long.generated > 20)
    p2 = _send(eng, client, np.concatenate([pp, rng.integers(1000, 120000, 50).astype(np.int32)]), 4)
    _until(sched, lambda: p2.state != "kv" and p2.state != "new")
    assert p2.state == "restore" and p2.kind == "continue"
    granted = _host_written(sched)
    _until(sched, lambda: p2.t_pf_start is not None or p2.t_first is not None)
    assert _host_written(sched) - granted <= 6 + 2, (_host_written(sched) - granted, sched.c)
    assert not sched.restoring and sched.store.stats.reprefill_tokens == 0
    _until(sched, lambda: p2.rid in client.done)
    assert client.out[p2.rid] == text_of(eng, p2, 4) and sched.c.get("walk_host_move", 0) > 0
    sched.cancel(long)
    _until(sched, lambda: long.rid in client.done)
    assert client.out[long.rid] == text_of(eng, long, len(client.out[long.rid]))
    assert eng.wd.c["mismatch"] == 0 and not eng.problems
    sched.rest()
    sched.store.check()


def test_a_freed_pool_breaks_the_walk():
    """One row decodes a long answer; a request waits for a victim's push of 6 frames: it is admitted within the
    push's frames + 2 decode passes (the end of the push is a change of the store: no pass is queued ahead past it)."""
    eng, sched, client = _walk_loop(8, 20)
    rng = np.random.default_rng(6)
    q = _send(eng, client, rng.integers(1000, 120000, 6 * FRAME - 300).astype(np.int32), 4)
    _until(sched, lambda: q.rid in client.done)
    long = _send(eng, client, rng.integers(1000, 120000, 1000).astype(np.int32), 3000)
    _until(sched, lambda: long.generated > 20)
    passes = sched.c["decode_passes"]
    r = _send(eng, client, rng.integers(1000, 120000, 6 * FRAME - 400).astype(np.int32), 4)
    _until(sched, lambda: r.state not in ("new", "kv"))
    assert sched.c["decode_passes"] - passes <= 6 + 2, sched.c["decode_passes"] - passes
    assert sched.store.state(q.key) == "host" and sched.store.stats.push_waits > 0
    _until(sched, lambda: r.rid in client.done)
    assert client.out[r.rid] == text_of(eng, r, 4)
    sched.cancel(long)
    _until(sched, lambda: long.rid in client.done)
    assert eng.wd.c["mismatch"] == 0 and not eng.problems
    sched.rest()
    sched.store.check()


def test_write_behind_never_holds_a_queued_pass():
    """Write-behind (pushes nobody waits for) beside the walk: one row decodes a long answer while conversations come
    and go through a pool that holds them all (nothing is evicted). The same script with a host tier (the idle
    conversations are pushed ahead of need) and without one: the same passes, as many queued ahead, none written by
    the host because of a move, and every text right."""
    runs = []
    for host_frames in (0, 40):
        eng, sched, client = _walk_loop(40, host_frames)
        rng = np.random.default_rng(12)
        long = _send(eng, client, rng.integers(1000, 120000, 1000).astype(np.int32), 600)
        _until(sched, lambda: long.generated > 20)
        done = []
        for i in range(6):
            r = _send(eng, client, rng.integers(1000, 120000, FRAME + 500 + 100 * i).astype(np.int32), 30)
            _until(sched, lambda: r.rid in client.done)
            done.append(r)
        _until(sched, lambda: long.rid in client.done)
        for r in done + [long]:
            assert client.done[r.rid] == "length" and client.out[r.rid] == text_of(eng, r, r.max_new)
        s = sched.store.stats
        assert s.evictions == 0 and s.host_parks == 0 and eng.wd.c["mismatch"] == 0 and not eng.problems
        if host_frames:
            assert s.host_writebacks >= 5 and eng.count["host_push"] >= 5, vars(s)
            assert sched.c.get("walk_host_move", 0) == 0
        names = ("decode_passes", "prefill_passes", "walk_ahead", "tokens")
        runs.append({k: sched.c.get(k, 0) for k in names} | {"device": eng.wd.c["device"], "host": eng.wd.c["host"]})
        sched.rest()
        sched.store.check()
    assert runs[0] == runs[1], runs


# THE WALK'S LIMIT AND THE ROWS' TABLES (walk.WalkDriver._layout with a device that says what its rows can hold:
# DecodeModel.walk_limit, the last position a row's frame table maps). The device walks a block up to its limit
# with no host in between; a host-written pass is refused by the model when a row lies beyond its table
# (DecodeModel._inputs), a pass queued ahead is checked by nobody on the device.


class TableDev:
    """WalkDriver's device with frame tables: row r's table maps positions [0, mapped[r]). The chips walk their own
    pages (walk.walk); every draft is right (the text's token at position q is 1000 + q); a row the chips run
    beyond its table is recorded (on the board: its appends are skipped and its reads go through an entry that
    names no frame). A host-written pass is refused as DecodeModel._inputs refuses it. limit=False: a device
    that does not say what its rows hold (the driver before the limit)."""

    def __init__(self, mapped, limit=True):
        self.mapped = list(mapped)
        self.page, self.forced = [0] * 8 + [W.IDLE] * 8 + [0] * 16, [0] * 16
        self.read = [[0] * 16 for _ in range(4)] + [[0] * 8 + [W.IDLE] * 8]
        self.beyond, self.host_writes, self.pages = [], 0, []
        if limit:
            self.walk_limit = lambda row: self.mapped[row] - 1

    def _run(self):
        tokens, positions = W.walk(self.page, *self.read[:4], self.forced)
        self.page[0:8], self.page[8:16] = tokens, positions
        self.forced = W.forced_after(self.forced)
        out = [[0] * 16 for _ in range(4)]
        for r, q in enumerate(positions):
            if q < W.IDLE_FROM:
                if q >= self.mapped[r]:
                    self.beyond.append((r, q))
                for i in range(4):
                    out[i][r] = 1000 + q + 1 + i
        self.read = out + [list(tokens) + list(positions)]
        return len(self.pages)

    def walk_write(self, blocks, tokens, positions, page, forced, rows):
        for r, p in enumerate(positions):
            assert p is None or p < self.mapped[r], f"row {r}: position {p} is beyond the frames its table maps"
        self.host_writes += 1
        self.page, self.forced = list(page), list(forced)
        self.pages.append(list(page))
        return self._run()

    def walk_queue(self):
        return self._run()

    def walk_fed(self, h, tokens, positions):
        pass

    def walk_collect(self, h):
        r = self.read
        return W.Read(r[0], r[1], r[2], r[3], list(r[4]), 2)

    def walk_step_live(self, row, position, i):
        return position + i < self.mapped[row]

    def walk_sync(self):
        pass


def _serve(dev, start, last, passes):
    """The loop's side of one request on rows 0 .. 3 (blocks of up to 4, every pass asks for the next one ahead):
    returns the driver, the committed tokens and what a pass raised (None: the request ran to its end)."""
    from models.experimental.hy4_preview.fused.serve.engine import Block

    wd = W.WalkDriver(dev, log=lambda text: None)
    token, position, drafts, out = 1000 + start, start, (), []
    for _ in range(passes):
        w = max(1, min(4, 1 + len(drafts), last - position + 1))
        block = Block(tuple(range(w)), token, position, tuple(drafts[: w - 1]), 3, start, last)
        try:
            ((a, tokens, drafts),) = wd.decode_blocks([block], ahead=True)
        except AssertionError as e:
            return wd, out, str(e)
        out += list(tokens)
        token, position = tokens[-1], position + a + 1
        if position > last:
            break
    return wd, out, None


def test_walk_limit_inside_the_tables_changes_nothing():
    """A request whose last position lies in the frames its rows map (the serving loop: reserved at admission): the
    pages the device is written and the passes are the same with and without the device's limit."""
    start, last = FRAME - 11, FRAME + 40  # (the answer crosses into the second frame; both are mapped)
    runs = []
    for limit in (False, True):
        dev = TableDev([2 * FRAME] * 8, limit=limit)
        wd, out, error = _serve(dev, start, last, 40)
        assert error is None and out == [1000 + q for q in range(start + 1, last + 2)] and not dev.beyond
        assert wd.c["mismatch"] == 0 and wd.c["host"] == 1 and wd.c["device"] >= 12, wd.c
        runs.append((dev.pages, out, dict(wd.c)))
    assert runs[0] == runs[1]
    assert runs[1][0][0][24:28] == [last] * 4


def test_walk_limit_is_the_rows_table():
    """A request whose ``last`` lies beyond the frames its rows map (a caller that did not reserve the next frame).
    Without the limit the device's own pass runs rows beyond the table, the driver explains the pass and the loop
    is given their tokens; the refusal comes a pass later, from the host-written pass. With the limit the device
    idles those rows, the pass is not the loop's, nothing of it is used, and the same refusal follows: no row ran
    beyond its table and no token came from one."""
    start, last = FRAME - 11, FRAME + 40  # (blocks at FRAME - 10, - 6, - 2: the third one's rows 2, 3 lie beyond)
    refusal = "beyond the frames its table maps"

    dev = TableDev([FRAME] * 8, limit=False)
    wd, out, error = _serve(dev, start, last, 40)
    assert dev.beyond[:2] == [(2, FRAME), (3, FRAME + 1)] and refusal in error
    assert max(out) == 1000 + FRAME + 2, "the form before: tokens of rows that ran beyond their table were committed"

    dev = TableDev([FRAME] * 8, limit=True)
    wd, out, error = _serve(dev, start, last, 40)
    assert not dev.beyond and refusal in error, (dev.beyond, error)
    assert wd.c["mismatch"] == wd.c["fallback"] == 1 and max(out) <= 1000 + FRAME - 2, (wd.c, max(out))
    assert dev.pages[0][24:28] == [FRAME - 1] * 4, "the block's limit is the table's last position"
    # (a block without ``last``: the same limit; rows no block has: nothing)
    block = type("B", (), dict(rows=(4, 5), token=1, position=3, drafts=(2,), want=1))()
    wiring, limits, rows = W.WalkDriver(dev)._layout([block])
    assert limits == [0] * 4 + [FRAME - 1] * 2 + [0] * 2 and rows == {4, 5}
