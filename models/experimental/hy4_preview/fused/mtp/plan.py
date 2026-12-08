# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Block verification of drafted tokens: the host's bookkeeping. Plain Python, no torch, no ttnn.

A decode pass has R token rows (8 today, 16 planned). Without drafts every row is another conversation's next
token. With drafts a conversation gets a GROUP of 1 + k consecutive rows of the pass, a "verify block":

    row 0   the last committed token x_P, which no pass has run yet    position P       visible length P + 1
    row j   draft d_j of the token at P + j                            position P + j   visible length P + j + 1

All rows of a group are bound to the SAME conversation (one frame table in every row's table slot). Every layer
appends all rows' cache rows before any row reads (P1 before P2), so row j reads the rows of P .. P + j that rows
0 .. j of the same pass wrote; it must not read anything above its own position, which the visible length ensures.

The accept walk (greedy). g_j = row j's greedy token (the model's choice of the token at P + j + 1). Draft j is
right exactly when d_j == g_{j-1}; a = the number of leading right drafts. Then g_0 .. g_a are committed (a + 1
tokens, at positions P + 1 .. P + a + 1), and the next block starts at P' = P + a + 1 with token g_a.

Rows of rejected drafts (positions P + a + 1 .. P + k, on every layer) STAY in the store. Nothing reads them: every
reader is bounded by its row's visible length, the next block starts at P + a + 1, and its rows rewrite P + a + 1 ..
before any row of that pass reads them. What the host must keep is that a conversation's length is the COMMITTED
one, never the written one (``Conv.position`` against ``Conv.written``).

Forced tokens (a prompt fed through decode, teacher forcing). While a conversation has forced tokens, the rows
1 .. k of its block carry them in place of drafts: they are right by definition, so a prompt goes through decode
1 + k positions a pass. The same walk covers both: the token after row j is forced[j] if there is one, else g_j.

The MTP layer's side of a pass (reference/mtp.py; MTP.md section 1). After a verify at P that accepted a rows the
layer's first pass ("fill") runs the block's rows 0 .. a: row j takes the verify's final normed hidden of row j and
the embedding of the token committed after it, at position P + j, and writes the layer's own cache entry there.
The output of row a (the anchor, position P + a) is draft 1 of the NEXT block (the token at P' + 1); draft i + 1
comes from one more row of the same layer at position P + a + i on its own previous output and draft i. The
entries the draft rows write above P + a are stale like the backbone's rejected rows and are rewritten by the next
fill before they become visible. ``Ring`` is the addressing of a cache that keeps the last W positions only.

``tests/test_plan_host.py`` runs all of it on a small random model: speculative greedy == plain greedy for an
oracle drafter, a wrong one, scripted ones over every accepted count and the MTP layer itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

IDLE = 0xFFFFFFFF  # an idle row's position (fused/model/decode_model.py IDLE)
MAX_WIDTH = 7  # rows of a block: 1 + 6 drafts (Hy4's DFly2 drafter: dfly_block_size 7, bounded by the 8 rows)
MTP_WIDTH = 4  # the preview's MTP form: 1 + 3 drafts (the model card's num_speculative_tokens); spread's default
SBLOCKS = 8  # sparse_mla's S-blocks: rows u and u + 8 of a 16-row pass queue on the same one


# ---------------------------------------------------------------------------------------------------------------
# The rows of a pass: groups
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    """Which rows of a pass belong to which group. Group g has ``widths[g]`` consecutive rows, the groups one
    after the other from row 0; rows behind the last group are idle. Consecutive rows keep a block's rows on
    different S-blocks (a block is at most MAX_WIDTH = 7 rows wide, fewer than the 8 S-blocks) and, in a pass of
    16, fill rows 0 .. 7 first, which is the fewest S-blocks with two live rows any placement of that many rows can
    have."""

    rows: int
    widths: tuple

    def __post_init__(self):
        assert self.rows in (8, 16), self.rows
        assert all(1 <= w <= MAX_WIDTH for w in self.widths), self.widths
        assert sum(self.widths) <= self.rows, (self.widths, self.rows)

    @property
    def groups(self) -> int:
        return len(self.widths)

    def first_row(self, group: int) -> int:
        return sum(self.widths[:group])

    def rows_of(self, group: int) -> range:
        first = self.first_row(group)
        return range(first, first + self.widths[group])

    def group_of(self, row: int):
        """The group of a row, None for a row behind the last group."""
        for g in range(self.groups):
            if row in self.rows_of(g):
                return g
        return None

    def binding(self) -> list:
        """Per row its group (None: no group): what the rows' frame tables are written from."""
        return [self.group_of(r) for r in range(self.rows)]

    def shared_sblocks(self, live_rows) -> int:
        """S-blocks that carry two live rows (a pass of 16; each costs about 4 us in the attention's row stage)."""
        seen = [0] * SBLOCKS
        for r in live_rows:
            seen[r % SBLOCKS] += 1
        return sum(1 for n in seen if n > 1)

    @staticmethod
    def uniform(rows: int, width: int, groups: int | None = None) -> "Layout":
        """``groups`` groups (default: as many as fit) of ``width`` rows each."""
        n = rows // width if groups is None else groups
        return Layout(rows, (width,) * n)

    @staticmethod
    def spread(rows: int, conversations: int, max_width: int = MTP_WIDTH, first: int = 0) -> "Layout":
        """The rows of a pass dealt to ``conversations`` decoding conversations: every group gets rows // n rows
        (at most max_width) and the rows left over go, one each, to the groups from ``first`` on (rotate ``first``
        from pass to pass so that no conversation always has the wider block)."""
        n = conversations
        assert 1 <= n <= rows, (n, rows)
        base = min(max_width, rows // n)
        widths = [base] * n
        spare = rows - base * n
        for i in range(n):
            if spare == 0 or base == max_width:
                break
            widths[(first + i) % n] += 1
            spare -= 1
        return Layout(rows, tuple(widths))


# ---------------------------------------------------------------------------------------------------------------
# A conversation and its block
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Conv:
    """A conversation's state between passes (what the accept kernel and the relay will hold on the device)."""

    position: int = 0  # P: the position of ``token``
    token: int | None = None  # x_P: the last committed token; no pass has run it yet
    drafts: tuple = ()  # drafts of the tokens at P + 1, P + 2, ..: from the drafter, after the last pass
    forced: list = field(default_factory=list)  # tokens that come next whatever the model chooses (P + 1, ..)
    written: int = 0  # one above the highest position a pass has written cache rows for

    @property
    def committed(self) -> int:
        """Tokens of the conversation that are known: positions 0 .. P."""
        return self.position + 1

    @staticmethod
    def start(tokens) -> "Conv":
        """A conversation that begins with ``tokens`` (a prompt): the first one runs at position 0, the others
        are forced."""
        tokens = [int(t) for t in tokens]
        assert tokens
        return Conv(0, tokens[0], (), tokens[1:], 0)


@dataclass(frozen=True)
class Row:
    """A token row of a pass."""

    token: int | None  # None: idle
    position: int  # IDLE: no append writes
    visible: int  # the scan's context length; 0: nothing is selected
    group: int | None = None
    depth: int = 0  # 0: the committed token's row; j: the row of draft (or forced token) j


IDLE_ROW = Row(None, IDLE, 0)


def block_width(conv: Conv, width: int, max_positions: int | None = None) -> int:
    """Rows the conversation's block uses of a group of ``width`` rows: 1 + the forced tokens or drafts it has, cut
    where the store ends."""
    ahead = len(conv.forced) if conv.forced else len(conv.drafts)
    n = 1 + min(ahead, width - 1)
    if max_positions is not None:
        assert conv.position < max_positions, (conv.position, max_positions)
        n = min(n, max_positions - conv.position)
    return n


def block_rows(conv: Conv, width: int, group: int | None = None, max_positions: int | None = None) -> list:
    """The block's rows: row 0 the committed token at P, row j the j-th forced token or draft at P + j, each
    seeing the positions up to its own."""
    assert conv.token is not None
    assert not (conv.forced and conv.drafts), "drafts predict the token after the last committed one"
    n = block_width(conv, width, max_positions)
    ahead = conv.forced if conv.forced else conv.drafts
    tokens = [conv.token] + [int(t) for t in ahead[: n - 1]]
    P = conv.position
    return [Row(tokens[j], P + j, P + j + 1, group, j) for j in range(n)]


def frames_needed(conv: Conv, width: int, frame_tokens: int = 8192) -> int:
    """Frames the conversation must have mapped before a pass that gives it ``width`` rows (the append skips a row
    whose frame is not mapped, and the verify would then read a row that was never written)."""
    return -(-(conv.position + block_width(conv, width)) // frame_tokens)


@dataclass
class PassPlan:
    layout: Layout
    rows: list  # Row, one per row of the pass
    blocks: dict  # group -> (first row, rows used)

    def tokens(self) -> list:
        return [r.token for r in self.rows]

    def positions(self) -> list:
        return [r.position for r in self.rows]

    def contexts(self) -> list:
        return [r.visible for r in self.rows]

    def live(self) -> list:
        return [i for i, r in enumerate(self.rows) if r.token is not None]


def plan_pass(layout: Layout, convs, max_positions: int | None = None) -> PassPlan:
    """convs[g]: the conversation of group g (None: the group idles this pass)."""
    assert len(convs) <= layout.groups, (len(convs), layout.groups)
    rows, blocks = [IDLE_ROW] * layout.rows, {}
    for g, conv in enumerate(convs):
        if conv is None:
            continue
        block = block_rows(conv, layout.widths[g], g, max_positions)
        first = layout.first_row(g)
        rows[first : first + len(block)] = block
        blocks[g] = (first, len(block))
    return PassPlan(layout, rows, blocks)


# ---------------------------------------------------------------------------------------------------------------
# The accept walk
# ---------------------------------------------------------------------------------------------------------------
def accepted_count(ahead, greedy) -> int:
    """Leading tokens of ``ahead`` (rows 1 .. k of a block) that equal the model's choice one row before."""
    a = 0
    while a < len(ahead) and a < len(greedy) and int(ahead[a]) == int(greedy[a]):
        a += 1
    return a


@dataclass(frozen=True)
class Verdict:
    """What a pass did for one conversation."""

    position: int  # P of the block that ran
    rows: int  # rows the block had (1 + k)
    accepted: int  # a: rows 1 .. a of the block were right
    tokens: tuple  # the tokens committed, in order: positions P + 1 .. P + len(tokens)
    generated: tuple  # those of them the model chose (the others were forced): what the user gets
    stale: range  # positions whose cache rows this pass wrote and no committed token stands behind
    fill: tuple  # the MTP layer's first pass: (block row, position, the token committed after it), ..
    stopped: bool  # a stop token or the token limit ended the conversation's generation in this pass

    @property
    def anchor(self) -> int:
        """The position whose fill output is the first draft of the next block."""
        return self.fill[-1][1]


def verify(conv: Conv, rows: int, greedy, limit: int | None = None, stop=()) -> Verdict:
    """Walk a block's result and move the conversation on. ``rows``: the rows the block had (block_width);
    ``greedy[j]``: row j's greedy token. limit: generated tokens the conversation may still take (None: no limit);
    stop: token ids that end it (the stop token itself is committed). Returns the Verdict; ``conv`` then stands at
    P' = P + len(tokens) with the last committed token, no drafts."""
    P, k = conv.position, rows - 1
    assert len(greedy) >= rows and rows >= 1
    forced = len(conv.forced)
    ahead = conv.forced[:k] if forced else list(conv.drafts[:k])
    assert len(ahead) == k, (len(ahead), k)
    truth = [conv.forced[j] if j < forced else int(greedy[j]) for j in range(rows)]  # the token after row j
    a = k if forced else accepted_count(ahead, truth)
    tokens, generated, stopped = [], [], False
    for j in range(a + 1):
        if j >= forced:  # the model's own token
            if limit is not None and len(generated) >= limit:
                stopped = True
                break
            generated.append(truth[j])
        tokens.append(truth[j])
        if j >= forced and truth[j] in stop:
            stopped = True
            break
    n = len(tokens)  # tokens committed: positions P + 1 .. P + n
    conv.written = max(conv.written, P + rows)
    if n:
        conv.position, conv.token = P + n, tokens[-1]
    conv.forced = conv.forced[n:]
    conv.drafts = ()
    return Verdict(
        position=P,
        rows=rows,
        accepted=a,
        tokens=tuple(tokens),
        generated=tuple(generated),
        stale=range(P + max(n, 1), P + rows),
        fill=tuple((j, P + j, tokens[j]) for j in range(n)),
        stopped=stopped,
    )


def verify_pass(plan: PassPlan, convs, greedy, limits=None, stop=()) -> dict:
    """group -> Verdict of every group that ran. ``greedy``: the pass's token ids, one per row."""
    out = {}
    for g, (first, n) in plan.blocks.items():
        limit = None if limits is None else limits[g]
        out[g] = verify(convs[g], n, greedy[first : first + n], limit, stop)
    return out


def rewritten_by(conv: Conv, width: int) -> range:
    """The positions the conversation's next block (of a group of ``width`` rows) writes."""
    return range(conv.position, conv.position + block_width(conv, width))


def check_visibility(conv: Conv, plan_rows) -> None:
    """The store's rule for a block about to run: every row sees only positions below the committed length or
    written by a lower row of this block."""
    for r in plan_rows:
        assert r.position == conv.position + r.depth and r.visible == r.position + 1, r
    assert plan_rows[0].position == conv.position and plan_rows[0].token == conv.token


# ---------------------------------------------------------------------------------------------------------------
# The draft chain (the MTP layer's rows after a verify)
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DraftStep:
    """Row of the MTP layer that makes draft ``index`` + 1: it takes the layer's output that made draft ``index``
    and that draft's embedding, runs at ``position`` and sees the layer's entries up to its own."""

    index: int  # 1, 2, ..
    position: int
    visible: int


def draft_steps(anchor: int, depth: int) -> list:
    """The rows behind the fill for ``depth`` drafts: draft 1 is the fill's output at ``anchor``; draft i + 1 is
    made at position anchor + i."""
    return [DraftStep(i, anchor + i, anchor + i + 1) for i in range(1, depth)]


@dataclass(frozen=True)
class Ring:
    """A cache of the MTP layer that keeps the last positions only: position q lives in slot q % size. An entry
    exists for every position from ``start`` on (the first position a pass of the conversation filled).

    ``ahead``: the draft rows a chain may write above its anchor (depth - 1). They take the slots of the OLDEST
    ``ahead`` positions, which a fill row of the next pass would otherwise still count as visible, so a row sees
    the newest ``size - ahead`` positions only: a ring of W + depth - 1 slots for a history of W."""

    size: int
    start: int = 0
    ahead: int = 0

    def __post_init__(self):
        assert 0 <= self.ahead < self.size, (self.ahead, self.size)

    def slot(self, position: int) -> int:
        return position % self.size

    def count(self, top: int) -> int:
        """Entries a row at position ``top`` sees, its own included."""
        return max(0, min(self.size - self.ahead, top - self.start + 1))

    def visible(self, top: int) -> list:
        """The positions a row at ``top`` sees, ascending."""
        return list(range(top - self.count(top) + 1, top + 1))

    def slots(self, top: int) -> list:
        """Their slots, in position order: the row's selection table."""
        return [self.slot(q) for q in self.visible(top)]
