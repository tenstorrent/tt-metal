# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a decode pass costs on the device by what is in it, for the row rule of the serving loop.

    from models.experimental.hy4_preview.fused.serve import pass_shape as PS
    PS.DEFAULT.pass_ms(rows=4, conversations=2)             # ms of the device for 2 conversations on 4 token rows
    cost = PS.DEFAULT.cost(conversations=3)                 # live rows -> seconds: policy.deal_rows_rate's ``cost``
    PS.best_widths(3)                                       # block widths of 3 conversations by tokens per ms

The pass is measured, not modelled: ``MEASURED`` holds one job's table (fused/model/tests/test_shape_cost.py: the
serving form's decode model at 78 layers, every layout's trace 20 times back to back behind one synchronize), and a
``PassShape`` is the least-squares plane through it (``shape_of(form)``; ``from_env()`` picks the form by the
switches of the process),

    ms = base + row x rows in use + conversation x conversations decoding (+ steps when the draft steps run)

because a row costs by two things: its share of the transports that follow the rows in use (X4 of the attention
half, fused/layer_attn AttnLayer(live=True)) and the experts it adds to the pass's union, and rows of ONE
conversation (a draft block: consecutive positions) pick nearly the same experts. ``residual_ms`` says how far the
plane is from the table; ``table_ms`` gives a measured layout itself.

What is NOT in it: the host's part of a pass in the loop (the writes before it and the reads behind it: ``host_ms``,
0 unless given), the prefill stack, and the contexts: the table is measured at the AgentX contexts (median 94K, one
conversation at 536K in the layouts of 8), and a full-indexer layer's scan follows its longest row's context by a
few microseconds a layer (``context_ms``; goal50/shape/NOTES.md, the scan by context).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

# Accepted drafts by depth behind long contexts (the lead's figures of 2026-11-27 from the serving runs of record,
# g50e_r8_b1 / g50e_r8_a): the 2nd, 3rd and 4th row of a block commit with these probabilities.
ACCEPT = (0.65, 0.37, 0.18)


def layout_key(widths) -> str:
    """ "4+2+2": the layout's name in a measured table (widest block first)."""
    return "+".join(str(w) for w in sorted((int(w) for w in widths), reverse=True))


def expected_tokens(width: int, accept=ACCEPT) -> float:
    """Tokens a block of ``width`` rows commits in a pass: 1 + the acceptance of each further row."""
    assert 1 <= width <= 1 + len(accept), width
    return 1.0 + sum(accept[: width - 1])


@dataclass(frozen=True)
class PassShape:
    base_ms: float
    row_ms: float
    conv_ms: float
    steps_ms: float = 0.0  # the draft steps, when a pass runs them (DecodeModel.set_draft_level(2))
    host_ms: float = 0.0  # the loop's own part of a pass, when the caller wants the pass as the loop sees it
    residual_ms: float = 0.0  # the largest distance of the plane from the table it was fitted to
    source: str = ""

    def pass_ms(self, rows: int, conversations: int | None = None, steps: bool | None = None) -> float:
        """ms of a pass with ``rows`` token rows in use by ``conversations`` conversations (None: a row each).
        steps: the pass runs the draft steps (None: when a block can have more than two rows: rows > 2 x
        conversations)."""
        rows = int(rows)
        conversations = rows if conversations is None else int(conversations)
        assert 0 <= conversations <= rows or rows == 0, (rows, conversations)
        if steps is None:
            steps = rows > 2 * conversations
        return (
            self.host_ms
            + self.base_ms
            + self.row_ms * rows
            + self.conv_ms * conversations
            + (self.steps_ms if steps else 0.0)
        )

    def cost(self, conversations: int, steps: bool | None = None):
        """live rows -> SECONDS of the pass with ``conversations`` conversations decoding: the ``cost`` argument of
        serve/policy.py deal_rows_rate (a row's price is cost(live + 1) - cost(live))."""
        return lambda live: 1e-3 * self.pass_ms(live, min(conversations, live), steps)

    def tokens_per_ms(self, widths, accept=ACCEPT) -> float:
        widths = [int(w) for w in widths]
        if not widths:
            return 0.0
        tokens = sum(expected_tokens(w, accept) for w in widths)
        return tokens / self.pass_ms(sum(widths), len(widths), steps=max(widths) > 2)

    def per_user(self, widths, accept=ACCEPT) -> float:
        """Mean tokens per second of a conversation of the layout (the client's per-user figure if every pass were
        this one and nothing else ran)."""
        widths = [int(w) for w in widths]
        return 1e3 * self.tokens_per_ms(widths, accept) / len(widths)


# A full-indexer layer's scan follows its LONGEST row's context (the rows' scan cores are parallel): 0.0015 us a
# stripe row a layer (goal50/shape/NOTES.md step 3: one row at 16K / 94K / 215K / 536K: 24.6 / 28.5 / 33.1 / 50.1 us
# a scan on one chip), 32 positions a stripe row, 21 full-indexer layers.
SCAN_MS_PER_POSITION = 21 * 0.0015e-3 / 32
TABLE_CONTEXT = 93_654  # the median context: where the table's small layouts were measured


def context_ms(longest_context: int) -> float:
    """What a pass costs more (or less) than the table's when the longest context of its rows is ``longest_context``
    positions instead of the median one: + 0.44 ms at 536K, - 0.08 at 16K. Add it to pass_ms when the scheduler knows
    the contexts; the layouts of 8 conversations in the table already hold the 536K conversation."""
    return SCAN_MS_PER_POSITION * (int(longest_context) - TABLE_CONTEXT)


def fit(table, steps_ms: float = 0.0, source: str = "") -> PassShape:
    """The plane through a measured table: rows of (rows in use, conversations, ms[, steps ran]) -> PassShape.
    ``steps_ms`` is taken off the rows whose pass ran the draft steps before the fit (it is measured apart: the
    steps' trace alone)."""
    rows = [(int(r[0]), int(r[1]), float(r[2]) - (steps_ms if (len(r) > 3 and r[3]) else 0.0)) for r in table]
    assert len({(r, c) for r, c, _ in rows}) >= 3, "at least three different layouts"
    # normal equations of ms = a + b rows + c conversations (three unknowns: solved by Cramer's rule, no numpy here)
    n = float(len(rows))
    sr = sum(r for r, _, _ in rows)
    sc = sum(c for _, c, _ in rows)
    sm = sum(m for _, _, m in rows)
    srr = sum(r * r for r, _, _ in rows)
    scc = sum(c * c for _, c, _ in rows)
    src = sum(r * c for r, c, _ in rows)
    srm = sum(r * m for r, _, m in rows)
    scm = sum(c * m for _, c, m in rows)

    def det(m):
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    lhs = [[n, sr, sc], [sr, srr, src], [sc, src, scc]]
    rhs = [sm, srm, scm]
    d = det(lhs)
    assert abs(d) > 1e-9, "the layouts do not span rows and conversations"
    sol = []
    for k in range(3):
        m = [row[:] for row in lhs]
        for i in range(3):
            m[i][k] = rhs[i]
        sol.append(det(m) / d)
    a, b, c = sol
    residual = max(abs(a + b * r + c * k - m) for r, k, m in rows)
    return PassShape(round(a, 4), round(b, 4), round(c, 4), float(steps_ms), 0.0, round(residual, 4), source)


def best_widths(conversations: int, rows: int = 8, block_max: int = 4, accept=ACCEPT, shape: PassShape | None = None):
    """The block widths (widest first) of ``conversations`` conversations on at most ``rows`` token rows that commit
    the most tokens per millisecond of the pass, every conversation at least one row. Exhaustive: at most 35 layouts
    for 4 conversations of up to 4 rows. Returns (widths, tokens per ms)."""
    shape = DEFAULT if shape is None else shape
    assert 1 <= conversations <= rows, (conversations, rows)
    best = None
    for widths in combinations_with_replacement(range(block_max, 0, -1), conversations):
        if sum(widths) > rows:
            continue
        rate = shape.tokens_per_ms(widths, accept)
        if best is None or rate > best[1] + 1e-12:
            best = (tuple(widths), rate)
    return best


# ---- the measured table: the job of record g50w_sh_cost_L78 (2026-11-27 20:34 UTC, goal50/shape/NOTES.md) ----------
# 78 layers + the MTP layer, experts tp8g4, the serving form's decode model (frame tables, block input on the device,
# 2 draft steps, range form, chain "rows", inputs on the device), the DEFAULT kernel config ring, the conversations
# bound at the AgentX contexts (92,682 / 115,666 / 71,284 / 144,011 / 45,609 / 175,480 / 215,110 / 535,958; the layouts
# take them in that order, so only the layouts of 8 conversations hold the longest) over host-written random keys and
# zero rows (the pass's time, not its values); every layout's trace 20 times back to back behind one synchronize, the
# least of three. "before": the trunk 1452287f24f as it is (every pass runs the draft steps). "after": HY4_ATTN_LIVE=1
# (X4 by the rows in use) and HY4_DM_TAIL_SPLIT=1 (the draft steps only in a pass with a block of more than two rows).
# layout -> (rows in use, conversations, ms of the pass on the device, the pass ran the draft steps)
MEASURED: dict = {
    "before": {
        "1": (1, 1, 28.5, True),
        "1+1": (2, 2, 29.494, True),
        "1+1+1": (3, 3, 30.263, True),
        "1+1+1+1": (4, 4, 30.729, True),
        "1+1+1+1+1+1": (6, 6, 32.519, True),
        "1+1+1+1+1+1+1+1": (8, 8, 34.591, True),
        "2": (2, 1, 29.476, True),
        "3": (3, 1, 30.329, True),
        "4": (4, 1, 31.242, True),
        "2+2": (4, 2, 31.116, True),
        "3+3": (6, 2, 32.959, True),
        "4+4": (8, 2, 34.388, True),
        "2+2+2": (6, 3, 32.923, True),
        "2+2+2+2": (8, 4, 34.172, True),
        "4+2": (6, 2, 32.982, True),
        "4+2+2": (8, 3, 34.182, True),
        "4+1+1": (6, 3, 32.745, True),
        "2+1": (3, 2, 30.287, True),
        "2+1+1": (4, 3, 31.11, True),
        "3+1": (4, 2, 31.203, True),
    },
    "after": {
        "1": (1, 1, 25.154, False),
        "1+1": (2, 2, 26.364, False),
        "1+1+1": (3, 3, 27.448, False),
        "1+1+1+1": (4, 4, 28.132, False),
        "1+1+1+1+1+1": (6, 6, 30.674, False),
        "1+1+1+1+1+1+1+1": (8, 8, 33.477, False),
        "2": (2, 1, 26.418, False),
        "3": (3, 1, 28.725, True),
        "4": (4, 1, 29.872, True),
        "2+2": (4, 2, 28.57, False),
        "3+3": (6, 2, 32.361, True),
        "4+4": (8, 2, 34.518, True),
        "2+2+2": (6, 3, 31.087, False),
        "2+2+2+2": (8, 4, 33.048, False),
        "4+2": (6, 2, 32.384, True),
        "4+2+2": (8, 3, 34.316, True),
        "4+1+1": (6, 3, 32.124, True),
        "2+1": (3, 2, 27.493, False),
        "2+1+1": (4, 3, 28.574, False),
        "3+1": (4, 2, 29.821, True),
    },
}
MEASURED_SOURCE = "g50w_sh_cost_L78"
# the two draft steps alone (the tail's trace less the fill's, the mean of five layouts): what a pass of blocks of at
# most two rows does not pay in the "after" form
STEPS_MS = 1.188
STEPS_MS_BEFORE = 1.234

# ---- the second job of record: g50k_cost_L78 (the composed form; goal50/shape/NOTES.md "COMPOSE") --------------------
# The same model, ring, contexts, layouts and method on the trunk fbb7bda1236 merged with the shape branch (bc8a8e91bc1),
# 2026-11-28 01:58 to 02:30 UTC, three builds in ONE job: "off": every switch off; "link": HY4_LINK2=2 alone (X4's column and row stage over the fabric's two links,
# fused/layer_attn AttnLayer(link2=2); every pass runs the draft steps); "all3": HY4_ATTN_LIVE=1 + HY4_DM_TAIL_SPLIT=1 +
# HY4_LINK2=2 (X4 by the rows in use on two links, the draft steps on demand): what a serving life with the three
# switches runs. The planes (ms of the device; residual at most 0.34 / 0.34 / 0.35):
#     off    27.82 + 0.836 x rows in use
#     link   26.08 + 0.833 x rows in use
#     all3   23.73 + 0.988 x rows in use (+ 1.176 when a block has more than two rows: the draft steps)
MEASURED.update(
    {
        "off": {
            "1": (1, 1, 28.502, True),
            "1+1": (2, 2, 29.494, True),
            "1+1+1": (3, 3, 30.264, True),
            "1+1+1+1": (4, 4, 30.727, True),
            "1+1+1+1+1+1": (6, 6, 32.519, True),
            "1+1+1+1+1+1+1+1": (8, 8, 34.586, True),
            "2": (2, 1, 29.478, True),
            "3": (3, 1, 30.327, True),
            "4": (4, 1, 31.245, True),
            "2+2": (4, 2, 31.113, True),
            "3+3": (6, 2, 32.958, True),
            "4+4": (8, 2, 34.39, True),
            "2+2+2": (6, 3, 32.925, True),
            "2+2+2+2": (8, 4, 34.177, True),
            "4+2": (6, 2, 32.988, True),
            "4+2+2": (8, 3, 34.188, True),
            "4+1+1": (6, 3, 32.746, True),
            "2+1": (3, 2, 30.283, True),
            "2+1+1": (4, 3, 31.114, True),
            "3+1": (4, 2, 31.202, True),
        },
        "link": {
            "1": (1, 1, 26.714, True),
            "1+1": (2, 2, 27.704, True),
            "1+1+1": (3, 3, 28.48, True),
            "1+1+1+1": (4, 4, 28.944, True),
            "1+1+1+1+1+1": (6, 6, 30.716, True),
            "1+1+1+1+1+1+1+1": (8, 8, 32.808, True),
            "2": (2, 1, 27.74, True),
            "3": (3, 1, 28.588, True),
            "4": (4, 1, 29.494, True),
            "2+2": (4, 2, 29.374, True),
            "3+3": (6, 2, 31.199, True),
            "4+4": (8, 2, 32.605, True),
            "2+2+2": (6, 3, 31.118, True),
            "2+2+2+2": (8, 4, 32.342, True),
            "4+2": (6, 2, 31.245, True),
            "4+2+2": (8, 3, 32.365, True),
            "4+1+1": (6, 3, 31.016, True),
            "2+1": (3, 2, 28.542, True),
            "2+1+1": (4, 3, 29.356, True),
            "3+1": (4, 2, 29.45, True),
        },
        "all3": {
            "1": (1, 1, 24.543, False),
            "1+1": (2, 2, 25.66, False),
            "1+1+1": (3, 3, 26.595, False),
            "1+1+1+1": (4, 4, 27.197, False),
            "1+1+1+1+1+1": (6, 6, 29.271, False),
            "1+1+1+1+1+1+1+1": (8, 8, 31.696, False),
            "2": (2, 1, 25.72, False),
            "3": (3, 1, 27.861, True),
            "4": (4, 1, 28.93, True),
            "2+2": (4, 2, 27.618, False),
            "3+3": (6, 2, 30.932, True),
            "4+4": (8, 2, 32.686, True),
            "2+2+2": (6, 3, 29.682, False),
            "2+2+2+2": (8, 4, 31.2, False),
            "4+2": (6, 2, 30.994, True),
            "4+2+2": (8, 3, 32.452, True),
            "4+1+1": (6, 3, 30.779, True),
            "2+1": (3, 2, 26.639, False),
            "2+1+1": (4, 3, 27.615, False),
            "3+1": (4, 2, 28.855, True),
        },
    }
)
MEASURED_SOURCE_ALL3 = "g50k_cost_L78"
STEPS_MS_ALL3 = 1.176  # (the two draft steps alone in the "all3" build)
# form -> (HY4_ATTN_LIVE, HY4_DM_TAIL_SPLIT, HY4_LINK2): the switches a form was measured with
FORM_SWITCHES = {"before": (0, 0, 0), "after": (1, 1, 0), "off": (0, 0, 0), "link": (0, 0, 2), "all3": (1, 1, 2)}


def table_ms(widths, form: str | None = None):
    """The measured ms of a layout of the table of ``form`` (None: the default form's; None when not measured)."""
    row = MEASURED.get(DEFAULT_FORM if form is None else form, {}).get(layout_key(widths))
    return None if row is None else row[2]


def shape_of(form: str) -> PassShape:
    """The plane through the table of a measured form. In the forms with HY4_DM_TAIL_SPLIT the draft steps are a term
    of their own (a pass pays them only when a block has more than two rows); in the others every pass runs them and
    they are in the plane's base."""
    table = MEASURED[form]
    assert table, f"no measured table for {form}"
    source = (MEASURED_SOURCE_ALL3 if form in ("off", "link", "all3") else MEASURED_SOURCE) + f" ({form})"
    if FORM_SWITCHES[form][1]:
        return fit(list(table.values()), STEPS_MS_ALL3 if form == "all3" else STEPS_MS, source)
    return fit([row[:3] for row in table.values()], 0.0, source)


def form_for(live: bool, tail_split: bool, link2: int) -> str | None:
    """The measured form of a set of switches (None: that combination has no table). Of two tables with the same
    switches the later job's."""
    key = (int(bool(live)), int(bool(tail_split)), 2 if int(link2) >= 2 else 0)
    found = [form for form, switches in FORM_SWITCHES.items() if switches == key and MEASURED.get(form)]
    return found[-1] if found else None


def from_env(env=None) -> PassShape:
    """The plane of the form the environment's switches build (HY4_ATTN_LIVE, HY4_DM_TAIL_SPLIT, HY4_LINK2: what the
    process that builds the decode model has); DEFAULT when that combination was not measured."""
    import os

    env = os.environ if env is None else env
    form = form_for(
        env.get("HY4_ATTN_LIVE", "0") == "1", env.get("HY4_DM_TAIL_SPLIT", "0") == "1", int(env.get("HY4_LINK2", "0"))
    )
    return DEFAULT if form is None else shape_of(form)


# the default: the three-switch form once it is measured, the shape line's two switches until then
DEFAULT_FORM = "all3" if MEASURED["all3"] else "after"
DEFAULT = shape_of(DEFAULT_FORM)
# the earlier planes, selectable: the trunk as it was (1452287f24f; the steps run in every pass: they are in the
# plane's base) and the shape line's two switches without the second link
BEFORE = shape_of("before")
AFTER = shape_of("after")
