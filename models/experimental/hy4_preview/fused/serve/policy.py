# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which pass the device runs next: a prefill pass (one conversation, about 0.45 to 0.55 s, every decode row
waits) or a decode pass (one token for every bound row). Pure functions of a small view of the scheduler's
state, so the same objects drive the serving loop (``scheduler.py``) and the trace simulator (``sim_policy.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

PREFILL, DECODE, IDLE = "prefill", "decode", "idle"


@dataclass
class View:
    prefill_waiting: int  # requests that need a prefill pass
    oldest_wait_s: float  # how long the oldest of them has waited since it was admitted
    rows_active: int  # rows that will produce a token in a decode pass now (bound + what can be bound)
    rows_free: int  # rows nobody would use in a decode pass now
    ready: int  # prefilled requests that wait for a row (all rows taken)
    decode_since_prefill: int  # decode passes since the last prefill pass
    next_prefill_passes: int = 0  # passes the request that would get the next prefill pass still needs
    prefill_since_decode: int = 0  # prefill passes since the last decode pass
    unbound: int = 0  # prefilled requests a row is free for and that are not bound yet (a decode pass binds them)
    decoding: tuple = ()  # per bound request (its output limit, the tokens it has so far)

    @property
    def can_decode(self) -> bool:
        return self.rows_active > 0


class Policy:
    name = "policy"

    def choose(self, v: View) -> str:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class PrefillFirst(Policy):
    """A prefill pass whenever a request waits for one (the simulator's baseline, ``decode_share = 0``)."""

    name = "prefill_first"

    def choose(self, v: View) -> str:
        if v.prefill_waiting:
            return PREFILL
        return DECODE if v.can_decode else IDLE


class DecodeFirst(Policy):
    """Decode passes while a row is active; a prefill pass when no row is active, or when the oldest request has
    waited ``max_wait_s`` for its prefill (then prefill passes run until no request is that old)."""

    name = "decode_first"

    def __init__(self, max_wait_s: float = 2.0):
        self.max_wait_s = max_wait_s

    def choose(self, v: View) -> str:
        if v.prefill_waiting and (not v.can_decode or v.oldest_wait_s >= self.max_wait_s):
            return PREFILL
        return DECODE if v.can_decode else IDLE

    def describe(self) -> str:
        return f"decode_first(max_wait {self.max_wait_s:g} s)"


class Ratio(Policy):
    """At most one prefill pass per ``k`` decode passes while rows are active (k = 0 is prefill-first)."""

    name = "ratio"

    def __init__(self, k: int = 12):
        self.k = k

    def choose(self, v: View) -> str:
        if v.prefill_waiting and (not v.can_decode or v.decode_since_prefill >= self.k):
            return PREFILL
        return DECODE if v.can_decode else IDLE

    def describe(self) -> str:
        return f"ratio(1 prefill : {self.k} decode)"


class FillRows(Policy):
    """Fill the rows, without letting a long prefill hold up what is ready: while a decode row is free and the
    next prefill is short (``short`` passes or fewer left), prefill first: a pass or two more and another row
    produces tokens in every pass. Otherwise (the rows are full, so a prefill only produces a request that
    waits for a row; or the next prefill is a long one) at most one prefill pass per ``k`` decode passes."""

    name = "fill_rows"

    def __init__(self, k: int = 12, short: int = 2):
        self.k, self.short = k, short

    def choose(self, v: View) -> str:
        if v.prefill_waiting:
            fill = v.rows_free > 0 and v.next_prefill_passes <= self.short
            if not v.can_decode or fill or v.decode_since_prefill >= self.k:
                return PREFILL
        return DECODE if v.can_decode else IDLE

    def describe(self) -> str:
        return f"fill_rows(prefill first while a row is free and the prefill has <= {self.short} passes; else 1 prefill : {self.k} decode)"


class FewRows(Policy):
    """Prefill passes gathered into the moments when few conversations are live: a prefill pass only while at most
    ``rows`` conversations decode (0: none, which is decode first), or when the oldest request has waited
    ``max_wait_s`` for its prefill (then prefill passes run until no request is that old)."""

    name = "few_rows"

    def __init__(self, rows: int = 2, max_wait_s: float = 5.0):
        self.rows, self.max_wait_s = rows, max_wait_s

    def choose(self, v: View) -> str:
        if v.prefill_waiting and (v.rows_active <= self.rows or v.oldest_wait_s >= self.max_wait_s):
            return PREFILL
        return DECODE if v.can_decode else IDLE

    def describe(self) -> str:
        return f"few_rows(prefill while <= {self.rows} rows decode, or after {self.max_wait_s:g} s)"


class Guard(Policy):
    """Prefill passes kept out of the SHORT answers: a prefill pass stalls every decoding row for its whole length,
    which a request of 100 tokens (3 s of decode) feels as a third of its rate and one of 4,000 tokens hardly at
    all. So: a prefill pass whenever one is wanted, unless a request whose output limit is at most ``short`` tokens
    is decoding (it ends within seconds: the limit is the length where the client asks for exact lengths); a
    request never waits longer than ``max_wait_s`` for its prefill because of that."""

    name = "guard"

    def __init__(self, short: int = 256, max_wait_s: float = 2.0):
        self.short, self.max_wait_s = int(short), max_wait_s

    def choose(self, v: View) -> str:
        if v.prefill_waiting:
            held = any(limit <= self.short for limit, _ in v.decoding)
            if not v.can_decode or not held or v.oldest_wait_s >= self.max_wait_s:
                return PREFILL
        return DECODE if v.can_decode else IDLE

    def describe(self) -> str:
        return f"guard(no prefill while an answer of <= {self.short} tokens decodes, or after {self.max_wait_s:g} s)"


class Capped(Policy):
    """Two rules over any policy. (1) A prefilled request that a row is free for gets its row before anything else
    (a decode pass binds it): no policy leaves a prefilled request waiting beside free rows. (2) At most ``cap``
    prefill passes in a row while anything can decode (0: no cap): no policy runs prefill-only through a phase in
    which prefill demand never ends (the client's warm-up; a policy's "or after W seconds" clause is true all the
    time there)."""

    def __init__(self, inner: Policy, cap: int = 0):
        self.inner, self.cap, self.name = inner, int(cap), inner.name

    def choose(self, v: View) -> str:
        if v.unbound > 0:
            return DECODE
        what = self.inner.choose(v)
        if what == PREFILL and self.cap > 0 and v.can_decode and v.prefill_since_decode >= self.cap:
            return DECODE
        return what

    def describe(self) -> str:
        return self.inner.describe() + (f", at most {self.cap} prefill passes in a row" if self.cap > 0 else "")


def make(name: str, k: int = 12, max_wait_s: float = 2.0, cap: int = 0) -> Policy:
    if name == "prefill_first":
        inner = PrefillFirst()
    elif name == "few_rows":  # (k: the rows)
        inner = FewRows(k, max_wait_s)
    elif name == "decode_first":
        inner = DecodeFirst(max_wait_s)
    elif name == "ratio":
        inner = Ratio(k)
    elif name == "fill_rows":
        inner = FillRows(k)
    elif name == "guard":  # (k: the output limit of a short answer, tokens)
        inner = Guard(k, max_wait_s)
    else:
        raise ValueError(f"unknown policy {name!r}")
    return Capped(inner, cap)


JOB_PASS_TOKENS = 37  # a prefill pass in output tokens of a request's time (0.96 s over 26 ms a token)


def pick_prefill(queue, order: str):
    """The request of the prefill queue that gets the next pass. ``queue``: objects with ``passes_left`` and
    ``admit_seq`` (``sjf``: and ``max_new``); ``fifo``: the oldest; ``srpt``: the fewest passes left (the oldest
    among equals); ``sjf``: the least work left to its last token, prefill passes and answer together (the client's
    E2E figure is tokens over the whole latency: a short answer gains most from an early first token)."""
    if order == "fifo":
        return min(queue, key=lambda q: q.admit_seq)
    if order == "srpt":
        return min(queue, key=lambda q: (q.passes_left, q.admit_seq))
    if order == "sjf":  # the shortest JOB first: its passes left and its answer (a pass is worth JOB_PASS_TOKENS)
        return min(queue, key=lambda q: (q.passes_left * JOB_PASS_TOKENS + q.max_new, q.admit_seq))
    raise ValueError(f"unknown queue order {order!r}")


def rows_wanted(
    bound,
    ready,
    rows: int,
    burst: int,
    generated=lambda r: r.generated,
    short: int = 0,
    remaining=lambda r: r.max_new - r.generated,
):
    """Burst mode: which requests should hold the ``rows`` decode rows now, in three classes:
      0  requests that have not had their first ``burst`` tokens yet (the stream starts at once);
      1  with ``short`` > 0, requests with at most ``short`` tokens left, fewest first: they end soon whatever
         their age, and a long request that is nearly done is in this class too;
      2  the others, oldest admission first, which keep their rows until they end.
    Long requests do not take turns with each other, so at any moment as few of them as possible are part-way
    through (the client counts only requests that complete); short ones do not wait behind them."""

    def key(r):
        if generated(r) < burst:
            return (0, r.admit_seq, 0)
        left = remaining(r)
        if short > 0 and left <= short:
            return (1, left, r.admit_seq)
        return (2, r.admit_seq, 0)

    return sorted(list(bound) + list(ready), key=key)[:rows], key


def park_rows(users, k: int, short: int = 256, cap_s: float = 0.0, now: float = 0.0) -> list:
    """Which of the requests in decode get NO row in the next pass ("parked"), so that a short answer keeps block
    rows when the pass is crowded: every request in decode holds one of the pass's rows, so with 6 or more others an
    answer of 100 tokens is on a single row (1.0 .. 1.5 tokens a pass in place of 2.7 .. 2.9 with block rows), and the
    client's per-user figure is a mean over REQUESTS.

    ``users``: the requests in decode in the order of their binding, each (limit, started, since, hold):
        limit    its output limit (the answer's length where the client asks for exact lengths)
        started  it has had its first token
        since    when its stretch without a row began (None: it has a row)
        hold     until when it keeps its row behind a stretch that ``cap_s`` ended (None: free)
    Returns, per request, (parked, since, hold): the state to hand to the next call. Nothing else is kept: the same
    function is the serving loop's (Scheduler._park) and the simulator's (sim_blocks.BlockSim._park).

    The rule. While an answer of at most ``short`` tokens is in decode, at most ``k`` requests have a row: the
    len(users) - k requests with the LONGEST limits among those that may be parked wait (equal limits: the one bound
    first). May be parked: limit > short (a short answer is never parked) and it has had its first token (a request
    is never held before its first token: that moves its first token, not a short answer's rate). When no short
    answer is in decode, or at most k requests are, nobody is parked: everyone returns at once.
    ``cap_s`` > 0: a request is without a row for at most cap_s at a time: at the first call cap_s after ``since``
    it has its row again and keeps it until cap_s later (``hold``), whoever decodes; the next longest takes its
    place. k <= 0: off."""
    out, held = [], set()
    for i, (limit, started, since, hold) in enumerate(users):
        if cap_s > 0 and since is not None and now - since >= cap_s:  # its stretch without a row ends here
            hold = now + cap_s
        elif cap_s <= 0 or (hold is not None and now >= hold):
            hold = None
        if hold is not None:
            held.add(i)
        out.append([False, None, hold])
    if k <= 0 or len(users) <= k or not any(u[0] <= short for u in users):
        return [tuple(o) for o in out]
    free = [i for i, u in enumerate(users) if u[0] > short and u[1] and i not in held]
    for i in sorted(free, key=lambda i: (-users[i][0], i))[: len(users) - k]:
        out[i][0], out[i][1] = True, users[i][2] if users[i][2] is not None else now
    return [tuple(o) for o in out]


def deal_rows(
    users: int,
    rows: int,
    block_max: int,
    gains,
    cost,
    draft_s: float = 0.0,
    rotate: int = 0,
    weights=None,
    floor: bool = False,
) -> list:
    """Rows of a pass for ``users`` decoding requests (verify blocks): every request one row; a further row goes
    where it adds most (weight x the row's expected commit; ties from ``rotate`` on) as long as it raises the
    weighted tokens a second of the pass: (value + the row's) / (the pass with one more live row) > value / (the
    pass as it is). ``gains[d]``: the expected commit of a block's row d + 2 (P(at least d + 1 drafts accepted));
    ``cost(live)``: seconds of a pass with that many live rows; ``draft_s``: what a pass with any draft row costs
    more; ``weights``: one a request (None: all equal).
    Equal weights: a row's gain falls with the block's depth, so the request with the fewest rows is next (equal
    blocks first): the sum of the requests' rates in the pass is the largest there is, every request gets the same.
    Weights 1 / (the request's output length): the client's per-user figure is the mean over REQUESTS of
    tokens / decode time, a second saved is worth rate / decode time to it, so a row is worth most on the request
    with the fewest tokens; the long requests keep one row while rows are short."""
    width, live = [1] * users, users
    w = [1.0] * users if weights is None else [float(x) for x in weights]
    value = sum(w)
    total = lambda n: cost(n) + (draft_s if n > users else 0.0)
    while users and live < rows:
        free = [j for j in range(users) if width[j] < block_max]
        if not free:
            break
        i = max(free, key=lambda j: (w[j] * gains[width[j] - 1], -((j - rotate) % users)))
        gain = w[i] * gains[width[i] - 1]
        if (value + gain) / total(live + 1) <= value / total(live):
            break
        width[i] += 1
        live += 1
        value += gain
    if floor and block_max > 1:  # (rows the rule left free: a second row for the requests it gave one, first come)
        for j in sorted(range(users), key=lambda j: (j - rotate) % users):
            if live >= rows:
                break
            if width[j] == 1:
                width[j], live = 2, live + 1
    return width


def deal_rows_rate(users: int, rows: int, block_max: int, gains, cost, rotate: int = 0, whole: bool = False) -> list:
    """Rows of a pass when the pass's time follows its rows in use: every request one row; a further row goes to the
    block where it adds most (the row's expected commit ``gains[depth]``; ties from ``rotate`` on) and only while the
    row's expected tokens per second it adds to the pass, gain / (cost(live + 1) - cost(live)), beat the tokens per
    second the block has without it, (1 + the gains of its rows) / cost(live). ``whole``: against the tokens per
    second of the WHOLE pass (every block's), the test for the sum of the rates instead of the block's own.
    A pass that costs the same whatever its rows: every row is taken (equal blocks first)."""
    width, live = [1] * users, users
    commit = [1.0] * users
    while users and live < rows:
        added = cost(live + 1) - cost(live)
        now = cost(live)

        def pays(j):
            have = sum(commit) if whole else commit[j]
            return added <= 0 or gains[width[j] - 1] / added > have / now

        free = [j for j in range(users) if width[j] < block_max and pays(j)]
        if not free:
            break
        i = max(free, key=lambda j: (gains[width[j] - 1], -((j - rotate) % users)))
        commit[i] += gains[width[i] - 1]
        width[i] += 1
        live += 1
    return width


def block_weights(rule: str, limits, generated, young: int = 128):
    """deal_rows' weights for the decoding requests by rule: "equal" None; "short" 1 / output limit; "young"
    1 / (young + tokens so far)."""
    if rule in ("short", "short_floor"):  # (short_floor: deal_rows(floor=True) with the same weights)
        return [1.0 / max(1, m) for m in limits]
    if rule == "young":
        return [1.0 / (young + g) for g in generated]
    assert rule == "equal", rule
    return None
