# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP0b (SP4 prefill on an ``MtpV2Model`` build): the host-side gate pieces of ``sp4_users.py --mode equal --v2`` (no ttnn: CPU-tested).

The oracle state = the model's own forced-round prompt feed (``MtpV2Model.feed_prompts``), the SP4 state = B serial ``prefill_forward``s.  From EACH state ONE V2 round runs with the SAME
inputs (x = the oracle's first tokens, d = the oracle's drafts, positions n): the verify tokens y0 (the token after x) and, where the draft is accepted, y1 (the token after d) must agree in
every lane (a disagreement is 'near_tie' when the ORACLE's logit of the other state's token is within the near-tie margin of the oracle's top-1: ``sp4_users.classify_rows``).  The drafts
(d0 / d1) are REPORTED, not gated: the draft layer's own KV rows of the prompt slots are empty after SP4 (the MTP-SP4 package, WP1-WP3, fills them), so equal drafts are expected only
from the oracle's own state.
"""

from __future__ import annotations

from typing import Sequence

PASS = ("same", "near_tie")
QSA_RING_LIVE = (
    4  # the QSA index ring slot of a user keeps tokens in rows pos % 4 (of [32, 128]); the other rows stay 0
)


def mask_odd_tail_ring(snap: dict, n: int) -> dict:
    """Copy of ``snap`` with row ``n % 4`` of every ``qsa_index_ring`` item zeroed when ``n`` is odd (HARNESS-ONLY, the product path is untouched).  The oracle's forced prompt feed of an odd-length
    prompt ends with a forced-reject round that leaves a (draft) key row in ring slot ``n % 4``; the SP4 hand-off leaves that slot empty, the next round's commit writes it before any read, so
    the difference is benign and not part of the contract.  Every other row is still compared."""
    if n % 2 == 0:
        return snap
    out = dict(snap)
    for k, v in snap.items():
        if k.startswith("qsa_index_ring"):
            v = v.clone()
            v[n % QSA_RING_LIVE] = 0
            out[k] = v
    return out


def first_class(own: int, ref: int, own_gap: float | None, near_tie: float) -> str:
    """Label of the SP4 first token against the oracle's: same | near_tie (SP4's own top-1 / top-2 gap <= ``near_tie``) | REAL."""
    if own == ref:
        return "same"
    return "near_tie" if own_gap is not None and own_gap <= near_tie else "REAL"


def round_gate(
    x: Sequence[int],
    d: Sequence[int],
    orc: dict,
    got: dict,
    cls0: Sequence[str] | None = None,
    cls1: Sequence[str] | None = None,
) -> dict:
    """``orc`` / ``got`` = dict(y0, y1, d0, d1: per-lane lists) of the round from the oracle state / the SP4 state (same x, d, positions).  ``cls0`` / ``cls1`` (optional): the per-lane
    label of a y0 / y1 disagreement (same | near_tie | REAL; default: same / REAL by equality).  Returns the per-lane flags and classes and ``ok`` = no REAL y0 in any lane and no REAL y1
    in a lane whose draft is accepted (by the oracle state's y0); ``drafts_equal`` is informational."""
    B = len(x)
    y0 = [int(orc["y0"][u]) == int(got["y0"][u]) for u in range(B)]
    acc = [int(orc["y0"][u]) == int(d[u]) for u in range(B)]
    y1 = [int(orc["y1"][u]) == int(got["y1"][u]) for u in range(B)]
    d0 = [int(orc["d0"][u]) == int(got["d0"][u]) for u in range(B)]
    d1 = [int(orc["d1"][u]) == int(got["d1"][u]) for u in range(B)]
    c0 = [("same" if y0[u] else "REAL") if cls0 is None else cls0[u] for u in range(B)]
    c1 = [("same" if y1[u] else "REAL") if cls1 is None else cls1[u] for u in range(B)]
    c1 = [c1[u] if acc[u] else "n/a" for u in range(B)]
    return dict(
        y0_equal=y0,
        accepted=acc,
        y1_equal=y1,
        d0_equal=d0,
        d1_equal=d1,
        y0_class=c0,
        y1_class=c1,
        ok=all(c in PASS for c in c0) and all(c in PASS + ("n/a",) for c in c1),
        drafts_equal=all(d0) and all(d1),
    )


def lane_classes(gate: dict, u: int) -> list[str]:
    """The ``follow_class`` list of lane ``u`` in the harness' event format (window4.sh ``summ`` counts the labels): [y0 label, y1 label ('n/a' when the draft was rejected)]."""
    return [gate["y0_class"][u], gate["y1_class"][u]]
