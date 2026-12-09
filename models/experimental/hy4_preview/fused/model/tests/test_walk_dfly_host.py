# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The walk in the DFly2 form (fused/model/walk.py ``dfly_walk``, ``dfly_host_page``, ``DflyWalkDriver``; spec
hy4_specs/dfly2_device_spec.md 3.6), host only: no ttnn, nothing on a device.

The counterpart of serve/tests/test_device_walk.py for the new form. It drives DflyWalkDriver from a small loop of
its own (the plugin's scheduler takes ``Block.src`` only with WP8) on EMULATED CHIPS: the pages in "DRAM", the walk
in "IN" (``dfly_walk`` on the chips' own pages; the host's mirror is not consulted), the draft rows' tokens from the
draft page (host-written by a drafter until WP7: an oracle, a wrong one, one right on the first m drafts), a text,
and a cache that knows which of its rows were written from the right token (serve/tests/test_device_walk.py
Chips). On top of that, the chips check every row's SOURCE row against the pass before: a row with a source must
draft from the row that ran its conversation's position just below the block's first position.

So a wrong walk, a wrong source, a draft fed where a host token belongs, a row run below a committed position or
beyond its request's last one shows as a failed check or a wrong token at the client.
"""

from collections import namedtuple

import pytest

from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.model import walk as W

WRONG = 3
Block = namedtuple("Block", "rows token position drafts want start last src forced", defaults=((),))


def text(start, position):
    return 1000 + (start * 7919 + position * 104729) % 100000


# ---------------------------------------------------------------------------------------------------------------
# the walk itself
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("width", range(1, P.MAX_WIDTH + 1))
def test_dfly_walk_every_accepted_count(width):
    """A block of ``width`` rows (widths 1 .. 7) at rows first .. first + width - 1, host-written with DRAFT rows,
    then every accepted count: the device's next pass is the block at P + a + 1, its first row the bonus id of row
    a, its other rows DRAFT rows, every row's source first + a; the rows beyond the request's last position idle."""
    for first in range(0, W.ROWS - width + 1):
        wiring = [0] * W.ROWS
        for k in range(width):
            wiring[first + k] = W.wiring_word(first, k, width)
        P0, last = 500, 500 + 3 * width
        tokens, positions = [None] * W.ROWS, [None] * W.ROWS
        kinds, src = [W.KIND_IDLE] * W.ROWS, [None] * W.ROWS
        for k in range(width):
            r = first + k
            positions[r], kinds[r], src[r] = P0 + k, W.KIND_DRAFT if k else W.KIND_TOKEN, 6
        tokens[first] = 77
        page, forced, source, (t, p, kd, s) = W.dfly_host_page(tokens, positions, kinds, src, wiring, [last] * 8)
        assert t[first] == 77 and kd[first] == W.KIND_TOKEN and all(x == 6 for x in s[first : first + width])
        assert [kd[first + k] for k in range(1, width)] == [W.KIND_DRAFT] * (width - 1)
        assert [forced[first + k] for k in range(1, width)] == [W.DRAFT] * (width - 1)
        drafts = [0] * 16
        for k in range(1, width):
            drafts[first + k] = 900 + k
        fed = W.dfly_fed(t, kd, drafts)
        page[0:8], page[8:16] = fed, p  # (the root writes back what the rows ran)
        cleared = W.dfly_forced_after(forced)
        assert not any(cleared)
        for a in range(width):
            ids = [0] * 16
            for j in range(width):  # rows 0 .. a - 1 chose the next draft; row a chose something else
                ids[first + j] = 900 + j + 1 if j < a else 4000 + j
            t2, p2, k2, s2 = W.dfly_walk(page, ids, cleared, [W.NONE] * 16)
            for k in range(width):
                r, q = first + k, P0 + a + 1 + k
                if q > last:
                    assert (p2[r], k2[r], s2[r]) == (W.IDLE, W.KIND_IDLE, W.NONE), (width, a, k)
                    continue
                assert (p2[r], s2[r]) == (q, first + a), (width, a, k, p2, s2)
                assert k2[r] == (W.KIND_TOKEN if k == 0 else W.KIND_DRAFT)
                assert t2[r] == (4000 + a if k == 0 else 0)
            assert all(p2[r] == W.IDLE for r in range(W.ROWS) if not first <= r < first + width)
        # the same page left forced: the host's pass again (with its sources), not the walk's
        assert W.dfly_walk(page, [0] * 16, forced, source)[1] == p


def test_dfly_host_page_invariants():
    """The writer's invariants (spec 3.6): a DRAFT row's block has a live TOKEN first row, consecutive positions and
    a source; a sticky page stays; an idle host row idles; the token bits stop below the DRAFT bit."""
    wiring = [W.wiring_word(0, k, 3) for k in range(3)] + [0] * 5
    ok = dict(wiring=wiring, last=[900] * 8)
    tok = [5, None, None] + [None] * 5
    pos = [100, 101, 102] + [None] * 5
    kinds = [W.KIND_TOKEN, W.KIND_DRAFT, W.KIND_DRAFT] + [W.KIND_IDLE] * 5
    page, forced, source, fed = W.dfly_host_page(tok, pos, kinds, [2, 2, 2] + [None] * 5, **ok)
    assert forced[:3] == [W.FORCED | 5, W.DRAFT, W.DRAFT] and forced[3:8] == [W.FORCED] * 5
    assert source[:4] == [2, 2, 2, W.NONE] and fed[1][3:] == [W.IDLE] * 5
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        W.dfly_host_page(tok, pos, kinds, [None] * 8, **ok)  # (no source)
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        W.dfly_host_page(tok, [100, 101, 103] + [None] * 5, kinds, [2, 2, 2] + [None] * 5, **ok)  # (a gap)
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        W.dfly_host_page([None] * 8, pos, [W.KIND_DRAFT] * 3 + [W.KIND_IDLE] * 5, [2, 2, 2] + [None] * 5, **ok)
    sticky = W.dfly_host_page(tok, pos, kinds, [2, 2, 2] + [None] * 5, sticky=True, **ok)[1]
    assert W.dfly_forced_after(sticky) == sticky
    # a forced word with both bits: the host's token wins (the kernel tests bit 31 first)
    page2 = [0] * 8 + [10] + [W.IDLE] * 7 + [0] * 16
    t, p, k, s = W.dfly_walk(page2, [0] * 8, [W.FORCED | W.DRAFT | 42] + [0] * 15, [7] + [W.NONE] * 15)
    assert (t[0], p[0], k[0], s[0]) == (42, 10, W.KIND_TOKEN, 7)
    assert W.dfly_fed([5, 0, 0], [W.KIND_TOKEN, W.KIND_DRAFT, W.KIND_IDLE], [0, 9, 9], vocab=8) == [5, 0, 0]


# ---------------------------------------------------------------------------------------------------------------
# the driver on emulated chips
# ---------------------------------------------------------------------------------------------------------------
class DflyChips:
    """DflyWalkDriver's device: the chips' pages, the walk in IN, the text, the cache's right rows, the sources."""

    def __init__(self):
        self.page, self.forced = [0] * 8 + [W.IDLE] * 8 + [0] * 16, [0] * 16
        self.source, self.drafts = [W.NONE] * 16, [0] * 16
        self.read = W.Read2([0] * 16, [0] * 8 + [W.IDLE] * 8, [W.NONE] * 16)
        self.owner = [None] * 8  # the tables: row -> conversation (its start)
        self.prev = [None] * 8  # row -> (conversation, position) it ran in the pass before
        self.good, self.late = {}, {}
        self.queued = None
        self.c = {"rows": 0, "draft rows": 0, "source checks": 0, "host passes with draft rows": 0}
        self.last = {}
        self.host_pass = False

    def _write(self, s, q, right):  # (test_device_walk.py Chips.write)
        g = self.good[s]
        if q < g:
            if not right:
                self.good[s] = q
        elif q == g:
            if right:
                g += 1
                while self.late[s].pop(g, False):
                    g += 1
                self.good[s] = g
        else:
            self.late[s][q] = right

    def _run(self):
        assert self.queued is None, "a pass queued behind a pass that was not read"
        tokens, positions, kinds, src = W.dfly_walk(self.page, self.read.ids, self.forced, self.source)
        fed = W.dfly_fed(tokens, kinds, self.drafts)
        self.page[0:8], self.page[8:16] = fed, positions
        self.forced = W.dfly_forced_after(self.forced)
        ids, now = [0] * 16, [None] * 8
        drafts_here = 0
        for r in sorted(range(8), key=lambda r: positions[r]):
            q = positions[r]
            if q >= W.IDLE_FROM:
                continue
            s = self.owner[r]
            assert s is not None, f"row {r} runs at {q} and the tables bind it to nobody"
            assert s <= q <= self.last[s], f"row {r}: position {q} outside the request's [{s}, {self.last[s]}]"
            if kinds[r] == W.KIND_DRAFT:
                assert src[r] != W.NONE, f"row {r}: a DRAFT row without a source"
                drafts_here += 1
            if src[r] != W.NONE:  # the source: the row that ran this conversation's position below the block's first
                first = self.page[16 + r] & 0xFF
                assert self.prev[src[r]] == (s, positions[first] - 1), (r, src[r], self.prev, s, positions[first])
                self.c["source checks"] += 1
            self.good.setdefault(s, s)
            self.late.setdefault(s, {})
            fed_right = fed[r] == text(s, q)
            right = fed_right and q <= self.good[s]
            self._write(s, q, fed_right)
            ids[r] = text(s, q + 1) if right else WRONG
            now[r] = (s, q)
            self.c["rows"] += 1
        self.c["draft rows"] += drafts_here
        self.c["host passes with draft rows"] += bool(drafts_here and self.host_pass)
        self.prev = now
        self.read = W.Read2(ids, list(fed) + list(positions), list(src) + [W.NONE] * 8)
        self.queued = object()
        return self.queued

    # ---- DflyWalkDriver's device
    def walk_write(self, blocks, tokens, positions, page, forced, rows, source=None):
        assert self.queued is None, "a host write beside a queued pass"
        self.page, self.forced, self.source = list(page), list(forced), list(source)
        self.owner = [None] * 8
        for b in blocks:
            for k in range(b.want + 1):
                self.owner[b.rows[0] + k] = b.start
        self.host_pass = True
        return self._run()

    def walk_drafts(self, words):
        self.drafts = list(words) + [0] * 8

    def walk_queue(self):
        self.host_pass = False
        return self._run()

    def walk_fed(self, h, tokens, positions):
        pass

    def walk_collect(self, h):
        assert self.queued is h
        self.queued = None
        return self.read

    def walk_sync(self):
        self.queued = None


class Drafter:
    """The draft page until WP7: the draft of a DRAFT row at position q of conversation s is the text's token there
    (``right(s, j)`` says whether draft j of a block is right), else WRONG + 1."""

    def __init__(self, right):
        self.right, self.owner = right, [None] * 8

    def __call__(self, tokens, positions, kinds, src):
        out = [0] * 8
        for r in range(8):
            if kinds[r] == W.KIND_DRAFT:
                s = self.owner[r]
                first = next(f for f in range(r, -1, -1) if kinds[f] == W.KIND_TOKEN)
                j = positions[r] - positions[first]
                out[r] = text(s, positions[r]) if self.right(s, j) else WRONG + 1
        return out


def serve(wants, schedule, right, prompt=None, faults=None, chips=None):
    """A loop over conversations c = 0 .. (start 100 + 40 c, ``wants[c]`` tokens each) on pass layouts from
    ``schedule`` (list of (passes, widths): the conversations still running take the groups in order). prompt: {c:
    tokens fed through decode after the first block} (a prompt-forced block: every row a host token). A conversation
    drafts when it ran in the pass before (its source row: that pass's first row + accepted), else runs one row
    wide. ahead: when the next pass has the same layout and binding and no prompt-forced block. faults: {pass:
    WalkDriver.fault}, ordered before that pass (taken by the next host-written one). chips: the emulated device
    (default DflyChips(); model/tests/test_dfly_in_host.py runs the forms of a pass with a draft section on it)."""
    chips, drafter = chips if chips is not None else DflyChips(), Drafter(right)
    wd = W.DflyWalkDriver(chips, log=lambda t: problems.append(t), drafter=drafter)
    problems = []
    convs = []
    for c, m in enumerate(wants):
        s = 100 + 40 * c
        chips.last[s] = s + m - 1
        forced = [text(s, s + 1 + k) for k in range((prompt or {}).get(c, 0))]
        convs.append(dict(s=s, P=s, token=text(s, s), out=[], src=-1, forced=forced, m=m))
    plan = [w for n, widths in schedule for w in [tuple(widths)] * n]
    n = 0
    while any(len(v["out"]) < v["m"] for v in convs):
        widths = plan[min(n, len(plan) - 1)]
        live = [v for v in convs if len(v["out"]) < v["m"]][: len(widths)]
        binding = tuple(v["s"] for v in live)
        blocks, first = [], 0
        for v, w in zip(live, widths):
            last = chips.last[v["s"]]
            room = last - v["P"] + 1
            if v["forced"]:  # (a prompt-forced block: Block.forced, spec 3.6.4)
                k = min(w, 1 + len(v["forced"]), room)
                forced = tuple(v["forced"])
            else:
                k = min(w, room) if v["src"] >= 0 else 1
                forced = ()
            blocks.append(
                Block(tuple(range(first, first + k)), v["token"], v["P"], (), w - 1, v["s"], last, v["src"], forced)
            )
            for j in range(w):
                drafter.owner[first + j] = v["s"]
            first += w
        nxt = plan[min(n + 1, len(plan) - 1)]
        ahead = nxt == widths and not any(v["forced"] for v in live)
        if faults and n in faults:
            wd.fault = faults[n]
        results = wd.decode_blocks(blocks, ahead=ahead and (lambda: True))
        n += 1
        ran = {v["s"] for v in live}
        for v, b, (a, tokens, nxt_drafts) in zip(live, blocks, results):
            assert nxt_drafts == ()
            take = tokens[: v["m"] - len(v["out"])]
            v["out"] += list(take)
            v["forced"] = v["forced"][a + 1 :] if v["forced"] else []
            v["P"], v["token"], v["src"] = v["P"] + a + 1, tokens[-1], b.rows[0] + a
        for v in convs:  # (a conversation that did not run in this pass has no draft state for the next)
            if v["s"] not in ran:
                v["src"] = -1
        assert n < 5000
    if wd.in_flight:
        wd.drop()
    for v in convs:
        assert v["out"] == [text(v["s"], v["s"] + k) for k in range(1, v["m"] + 1)], v["s"]
    assert len(problems) == wd.c["mismatch"] and (faults or wd.c["mismatch"] == 0), (problems, wd.c)
    return wd, chips


ORACLE = lambda s, j: True
NEVER = lambda s, j: False
MIXED = lambda s, j: j <= (s // 40 + j * 3) % 5


@pytest.mark.parametrize("width", range(1, P.MAX_WIDTH + 1))
@pytest.mark.parametrize("right", [ORACLE, NEVER, MIXED], ids=["oracle", "wrong", "mixed"])
def test_dfly_loop_one_conversation(width, right):
    """One conversation in a block of ``width`` rows, every pass on the same layout: after the first (host-written,
    one row: no draft state yet) the device walks every pass itself, its draft rows fed from the draft page; the
    committed tokens are the text whatever the drafts; the oracle commits ``width`` tokens a pass."""
    wd, chips = serve([60], [(1, (width,))], right)
    c = wd.c
    assert c["host"] == 1 and c["device"] >= 1 and c["fallback"] == 0, c
    assert (c["draft_rows"] > 0) == (width > 1) and chips.c["source checks"] > 0
    if right is ORACLE:
        assert c["host"] + c["device"] <= 1 + -(-59 // width) + 1, c
    if right is NEVER:
        assert c["host"] + c["device"] == 60, c


def test_dfly_loop_layout_changes():
    """Three conversations over layouts that change every few passes: each change is a host-written pass whose blocks
    draft at once from the source row the host names (the pass before's first row + accepted, on the OLD layout);
    every other pass is the device's. Rows beyond a request's last position idle (the short request)."""
    schedule = [(3, (3, 3, 2)), (2, (2, 2, 2)), (3, (1, 1, 1)), (4, (4, 3, 1)), (3, (6, 1, 1)), (5, (2, 5, 1))]
    schedule += [(40, (3, 3, 2))]
    for right in (ORACLE, MIXED, NEVER):
        wd, chips = serve([90, 70, 9], schedule, right)
        c = wd.c
        assert c["host"] >= 6 and c["device"] > 0 and c["fallback"] == 0, c
        assert chips.c["host passes with draft rows"] >= 3, chips.c  # (drafts behind a layout change)
        assert chips.c["source checks"] > chips.c["draft rows"] > 0, chips.c


def test_dfly_loop_prompt_forced_and_rows_beyond_last():
    """A prompt's tail fed through decode (prompt-forced blocks: every row a host token, no draft row, host-written
    passes), then drafted blocks; a request of 3 tokens in a block of 7 rows (the walk idles its rows beyond the
    request's last position); a block wider than what is left."""
    wd, chips = serve([50, 3, 20], [(1, (4, 2, 2)), (60, (5, 2, 1))], MIXED, prompt={0: 11})
    c = wd.c
    assert c["device"] > 0 and c["mismatch"] == 0, c
    wd, chips = serve([3], [(1, (7,))], ORACLE)
    assert wd.c["device"] <= 1 and chips.c["rows"] <= 1 + 2, (wd.c, chips.c)


def test_dfly_loop_a_wrong_device_walk_is_caught():
    """Chips whose DRAFT rows feed other tokens than the draft page the host wrote: the read pack's fed page is not
    that page, and on a host-written pass the driver stops (WalkMismatch) instead of committing anything of it."""

    class Bad(DflyChips):
        def walk_drafts(self, words):
            self.drafts = [WRONG + 7] * 16

    chips = Bad()
    chips.last[100] = 140
    wd = W.DflyWalkDriver(chips, log=lambda t: None, drafter=Drafter(ORACLE))
    wd.drafter.owner = [100] * 8
    b = Block((0,), text(100, 100), 100, (), 3, 100, 140, -1)
    ((a, tokens, _),) = wd.decode_blocks([b])
    b = Block((0, 1, 2, 3), tokens[-1], 101, (), 3, 100, 140, 0)
    with pytest.raises(W.WalkMismatch):  # allow-pytest.raises: the driver's own check, no device
        wd.decode_blocks([b])


def test_dfly_loop_falls_back_on_a_pass_it_cannot_explain():
    """The device holds a limit the host does not (a wrong page on a host-written pass, WalkDriver.fault "last"): the
    pass queued behind it idles the block where the host's walk runs it. The driver sees it, drops the pass and runs
    the blocks again host-written, each drafted block on its first row only with no source (the dropped pass
    rewrote the rows' draft state); the text does not change and the device's passes resume behind it."""
    schedule = [(6, (4, 4)), (6, (7, 1)), (60, (3, 5))]
    wd, chips = serve([120, 100], schedule, MIXED, faults={2: "last", 9: "last"})
    c = wd.c
    assert c["faults"] == 2 and c["mismatch"] == c["fallback"] >= 1 and c["device"] > 0, c


def test_dfly_prompt_forced_block_commits_the_prompt():
    """spec 3.6.4: a prompt-forced block (Block.forced) has no accept rule. With a prompt that is NOT the model's own
    text (the emulated model's ids are WRONG on every row fed off its text), the block commits the prompt's tokens,
    and the model's id only for the row behind the prompt's last token; nothing is queued ahead behind it; a block
    that carries host drafts is refused by the walk's driver; the fallback keeps a prompt-forced block whole."""
    chips = DflyChips()
    chips.last[100] = 160
    wd = W.DflyWalkDriver(chips, log=lambda t: None)
    prompt = tuple(50_000 + 11 * k for k in range(8))  # the tokens at 101 .. 108: none of them the text's
    assert not any(t == text(100, 101 + k) for k, t in enumerate(prompt))
    # rows 0 .. 3 at 100 .. 103, the prompt continues behind the block: every token the prompt's
    b = Block((0, 1, 2, 3), text(100, 100), 100, (), 3, 100, 160, -1, prompt)
    ((a, tokens, nxt),) = wd.decode_blocks([b], ahead=True)
    assert (a, tokens, nxt) == (3, prompt[:4], ()) and not wd.in_flight, (a, tokens, wd.c)
    assert chips.read.fed[:4] == [text(100, 100)] + list(prompt[:3])  # (the rows were fed the prompt's tokens)
    # the prompt ends inside the block (2 tokens left for 4 rows): its tokens, then the model's id of the last row
    b = Block((0, 1, 2), prompt[3], 104, (), 3, 100, 160, -1, prompt[4:6])
    ((a, tokens, _),) = wd.decode_blocks([b], ahead=True)
    assert a == 2 and tokens == (prompt[4], prompt[5], chips.read.ids[2]) and not wd.in_flight, (a, tokens)
    assert tokens[-1] == WRONG  # (the emulated model's id behind a prompt that is not its text)
    assert W.forced_result((7, 8), [1, 2, 3]) == (2, (7, 8, 3)) and W.forced_result((7, 8, 9), [1, 2]) == (1, (7, 8))
    # host drafts in a walked block: refused (they go in Block.forced)
    with pytest.raises(AssertionError, match="Block.forced"):  # allow-pytest.raises: the driver's own check, no device
        wd.decode_blocks([Block((0, 1), 5, 107, (6,), 3, 100, 160, 0)])
    # the fallback's cut: a prompt-forced block stays whole, a drafted one keeps its first row with no source
    cut = W.DflyWalkDriver._cut(
        [Block((0, 1), 5, 107, (), 1, 100, 160, 0, (6, 7)), Block((2, 3), 5, 9, (), 1, 0, 60, 2)]
    )
    assert cut[0].forced == (6, 7) and len(cut[0].rows) == 2 and cut[1].rows == (2,) and cut[1].src == -1
