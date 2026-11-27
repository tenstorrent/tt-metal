# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a decode pass costs on the device by what is in it, for the row rule of the serving loop.

    from models.experimental.hy4_preview.fused.serve import pass_shape as PS
    PS.DEFAULT.pass_ms(rows=4, conversations=2)             # ms of the device for 2 conversations on 4 token rows
    cost = PS.DEFAULT.cost(conversations=3)                 # live rows -> seconds: policy.deal_rows_rate's ``cost``
    PS.best_widths(3)                                       # block widths of 3 conversations by tokens per ms

The pass is measured, not modelled: ``MEASURED`` holds one job's table (fused/model/tests/test_shape_cost.py: the
serving form's decode model at 78 layers, every layout's trace 20 times back to back behind one synchronize), and a
``PassShape`` is the least-squares plane through it,

    ms = base + row x rows in use + conversation x conversations decoding (+ steps when the draft steps run)

because a row costs by two things: its share of the transports that follow the rows in use (X4 of the attention
half, fused/layer_attn AttnLayer(live=True)) and the experts it adds to the pass's union, and rows of ONE
conversation (a draft block: consecutive positions) pick nearly the same experts. ``residual_ms`` says how far the
plane is from the table; ``table_ms`` gives a measured layout itself.

What is NOT in it: the host's part of a pass in the loop (the writes before it and the reads behind it: ``host_ms``,
0 unless given), the prefill stack, and the contexts: the table is measured at the AgentX contexts (median 94K, one
conversation at 536K in the layouts of 8), and a full-indexer layer's scan follows its longest row's context by a
few microseconds a layer (goal50/shape/NOTES.md, the scan by context).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

# Accepted drafts by depth behind long contexts (the lead's figures of 2026-11-27 from the serving runs of record,
# g50e_r8_b1 / g50e_r8_a): the 2nd, 3rd and 4th row of a block commit with these probabilities.
ACCEPT = (0.65, 0.37, 0.18)


def layout_key(widths) -> str:
    """"4+2+2": the layout's name in a measured table (widest block first)."""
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


# ---- the measured table (filled from the job of record; goal50/shape/NOTES.md names the log) -----------------------
# (rows in use, conversations, ms of the pass's trace, the pass ran the draft steps)
MEASURED: dict = {}
MEASURED_SOURCE = ""
STEPS_MS = 0.0


def table_ms(widths, form: str = "after"):
    """The measured ms of a layout of the table (None: not measured)."""
    row = MEASURED.get(form, {}).get(layout_key(widths))
    return None if row is None else row[2]


def _default() -> PassShape:
    after = MEASURED.get("after")
    if not after:
        # (before the job of record: the one data point of the 16-row model, 9.7 ms + 2.7 ms a row, NOT a measurement)
        return PassShape(9.7, 2.7, 0.0, source="the lead's linear guess of 2026-11-27, not measured")
    return fit(list(after.values()), STEPS_MS, MEASURED_SOURCE)


DEFAULT = _default()
