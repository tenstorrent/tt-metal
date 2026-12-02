# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The acceptance walk of a decode pass with verify blocks as the ROOT does it in the IN program (HY4_DM_WALK;
kernels/embed_hub.cpp HY4_IN_WALK is ``walk`` word for word), and the host's side of passes that run on it
(``WalkDriver``: the host's copy of the walk as the check of the device's every pass, the pass queued ahead, the
fallback). No ttnn: plain ints.

The WALK PAGE (128 B of the root's DRAM, 32 uint32):
    0 ..  7   the tokens the rows were fed in the pass before
    8 .. 15   their positions (IDLE_FROM and above: the row idled)
   16 .. 23   the wiring, written by the host with the tables: row r = first row of its block | its index in the
              block << 8 | the block's rows << 16  (rows of a block are consecutive; 0 rows: the row is not bound)
   24 .. 31   the LAST position the row's request may run (its first decode position + max_new - 1)
The READ PACK's four id pages (16 words each; words 0 .. 7 the rows): HEAD's ids, the fill's, the two draft steps';
its FIFTH page: what the pass fed (the root writes it: tokens | positions, the walk page's first 64 B).
The FORCED page (16 words): bit 31 set = the host wrote this row's token (and its position into the walk page's
word 8 + r): a host-written row is today's row. The root CLEARS the page behind a pass that took a forced row (the
next pass is then the walk's without a host write), unless its word 8 (STICKY) is set: the same host-written pass
again at every replay (DecodeModel.time_pass).

``walk`` returns the tokens and positions the NEXT pass feeds (and the page's words 0 .. 15 after it)."""

from collections import namedtuple

IDLE = 0xFFFFFFFF
IDLE_FROM = 1 << 27
FORCED = 1 << 31
ROWS = 8
STICKY = 8  # the forced page's word that keeps the page behind the pass


def wiring_word(first: int, index: int, rows: int) -> int:
    return int(first) | int(index) << 8 | int(rows) << 16


def walk(page, ids, fill, step1, step2, forced):
    """page: the walk page's 32 words; ids / fill / step1 / step2: the read pack's pages (>= 8 words each); forced:
    the forced page (>= 8 words). Returns (tokens[8], positions[8])."""
    fed, pos, wiring, last = page[0:8], page[8:16], page[16:24], page[24:32]
    tokens, positions = [0] * ROWS, [IDLE] * ROWS
    for r in range(ROWS):
        if forced[r] & FORCED:  # the host's row: its token, and the position it wrote
            tokens[r], positions[r] = forced[r] & 0x7FFFFFFF, pos[r]
            if positions[r] >= IDLE_FROM:
                tokens[r], positions[r] = 0, IDLE
            continue
        first, index, rows = wiring[r] & 0xFF, (wiring[r] >> 8) & 0xFF, (wiring[r] >> 16) & 0xFF
        if rows == 0 or pos[first] >= IDLE_FROM:  # not bound, or its block idled
            continue
        a = 0
        while a + 1 < rows and pos[first + a + 1] < IDLE_FROM and fed[first + a + 1] == ids[first + a]:
            a += 1
        q = pos[first] + a + 1 + index
        if q > last[first]:
            continue
        positions[r] = q
        tokens[r] = ids[first + a] if index == 0 else (fill, step1, step2)[index - 1][first + a]
    return tokens, positions


def forced_after(forced):
    """The forced page behind a pass: cleared by the root when a row was forced, unless the page is sticky."""
    if forced[STICKY] or not any(v & FORCED for v in forced[:ROWS]):
        return list(forced)
    return [0] * len(forced)


def host_page(tokens, positions, wiring, last, sticky=False):
    """A pass the HOST writes: every row forced. tokens[r] / positions[r] None: the row idles. Returns (the walk
    page's 32 words, the forced page's 16 words, (tokens, positions) the pass feeds: ``walk`` on them)."""
    assert len(tokens) == len(positions) == len(wiring) == len(last) == ROWS
    page, forced = [0] * 32, [0] * 16
    for r in range(ROWS):
        live = tokens[r] is not None and positions[r] is not None
        assert not live or (0 <= int(tokens[r]) < FORCED and 0 <= int(positions[r]) < IDLE_FROM), (
            r,
            tokens[r],
            positions[r],
        )
        page[r] = int(tokens[r]) if live else 0
        page[8 + r] = int(positions[r]) if live else IDLE
        page[16 + r], page[24 + r] = int(wiring[r]), int(last[r])
        forced[r] = FORCED | page[r]
    forced[STICKY] = int(bool(sticky))
    return page, forced, walk(page, [0] * ROWS, [0] * ROWS, [0] * ROWS, [0] * ROWS, forced)


# What one read of the read pack brings (WalkDriver's ``dev.walk_collect``): the four id pages, ``fed``: the fifth
# page's 16 words (None: no device behind the read, the mock), ``steps``: the draft steps the pass ran (0 .. 2).
Read = namedtuple("Read", "ids fill step1 step2 fed steps")


class WalkMismatch(RuntimeError):
    """A pass the host cannot explain ran a row below its conversation's committed position (cache rows the answer
    needs may be overwritten), or the device did not feed what the host wrote. Nothing is served from that state:
    it goes up through the device loop (Scheduler._run: ``fatal``; the server answers errors and /health 503 until
    it is stopped; the device is at rest and is closed the normal way). Nothing is queued when it is raised.
    The text ENDS with MARK: /health shows the last 400 characters of the loop's traceback, and a driver that sees the
    word there knows the server is stopped, not hung. What closes it depends on who runs the loop: the standalone
    server (server.py) waits for a SIGTERM, which closes the device; under ``vllm serve`` the plugin's loop has the
    engine release the model and close the mesh itself, and the engine process then ends without a signal."""

    MARK = (
        "[WalkMismatch: the device loop stopped itself; the device is at rest; the standalone server: SIGTERM "
        "closes it; vllm serve: the engine closes the mesh itself and ends]"
    )

    def __init__(self, text):
        super().__init__(f"{text} {self.MARK}")


class WalkDriver:
    """The host's side of decode passes whose rows the device walks itself (form (a): read pass N's ids, queue
    pass N + 1 at once, then the host's own walk and bookkeeping while N + 1 runs).

    ``decode_blocks(blocks, ahead)`` is ONE pass in the serving loop's terms (fused/serve/engine.py Block /
    BlockResult; DecodeModel.decode_blocks's contract). The pass is either
      a HOST-WRITTEN pass (nothing was queued ahead: the first block of a request, a new layout, behind a prefill
          pass, a probe or a fallback): every row forced, the walk page whole, one flush, the pass queued; or
      the DEVICE's pass: the one this driver queued ahead in the call before, behind that pass's read and with no
          host write: its rows are what ``walk`` makes of the pages (``flight["fed"]``, the host's mirror).
    A device pass exists in no other way: whatever is not queued ahead is host-written.
    Two checks every pass, both loud: the mirror against the scheduler's blocks (the walk's rule is the loop's
    rule), and the read pack's fifth page against the mirror (the kernel did the walk). A pass that fails either
    is used for nothing: counted (``c["mismatch"]``), the same blocks run again as a host-written pass
    (``c["fallback"]``); if it ran a row below the committed position of the row's conversation, or a host-written
    pass itself was not fed what the host wrote, WalkMismatch is raised instead.
    Rows the device ran for a request the loop has ended meanwhile (its stop token, a cancel: seen one pass late)
    are counted in ``c["stale_rows"]``; they lie at or above the request's committed position by the same mirror.

    ``dev`` (DecodeModel; an emulated device in serve/tests/test_device_walk.py):
      walk_write(blocks, tokens, positions, page, forced, rows) -> h   the host-written pass: bookkeeping, the
                                              flush, the pass queued (rows: the layout's rows, live or cut)
      walk_queue() -> h                       the next pass queued as it is (no host write)
      walk_fed(h, tokens, positions)          what the pass h runs, by the host's mirror (None: idle rows)
      walk_collect(h) -> Read                 the wait for pass h and its ONE read
      walk_step_live(row, position, i) -> bool   the row ran draft step i (1 ..) in a pass at ``position``
      walk_limit(row) -> int                  (optional) the last position the device can hold for the row: the
                                              walk's limit of a block is never beyond it (_layout)
      walk_sync()                             wait for everything queued (a dropped pass)
    """

    def __init__(self, dev, log=None):
        self.dev, self.log = dev, log or (lambda text: print(text, flush=True))
        self.page = [0] * 8 + [IDLE] * 8 + [0] * 16  # the root's walk page as the last queued pass leaves it
        self.flight = None  # the pass queued and not read: {"h", "fed": (tokens, positions), "host": bool}
        self.floor = [IDLE_FROM] * ROWS  # per row: no explained pass runs it below this position
        # a test's order for the next host-written pass: "last": the device gets a limit the host does not hold (a
        # real disagreement one pass later, recoverable); "below": the device gets a position below the host's
        # (WalkMismatch on the board); "stop": WalkMismatch raised by the driver itself (the stop path on the mock)
        self.fault = None
        self.fault_at = (
            None  # (kind, n): ``fault`` = kind at the n-th host-written pass (HY4_WALK_FAULT=kind:n, a test's)
        )
        self.c = {"host": 0, "device": 0, "ahead": 0, "mismatch": 0, "fallback": 0, "stale_rows": 0, "stale_passes": 0,
                  "dropped": 0, "faults": 0}  # fmt: skip

    @property
    def in_flight(self) -> bool:
        return self.flight is not None

    def drop(self) -> int:
        """The pass queued ahead is nobody's (every request it ran for has ended): wait for it, read nothing.
        Returns the rows it ran."""
        flight, self.flight = self.flight, None
        if flight is None:
            return 0
        self.dev.walk_sync()
        rows = sum(p < IDLE_FROM for p in flight["fed"][1])
        self.c["dropped"] += 1
        self.c["stale_rows"] += rows
        self.c["stale_passes"] += bool(rows)
        return rows

    # ---- one pass ------------------------------------------------------------------------------------------------
    def decode_blocks(self, blocks, ahead=False) -> list:
        flight, self.flight = self.flight, None
        if flight is not None:
            why = self._explain(flight["fed"], blocks)
            if why:  # (the walk made another pass than the loop asked for: it runs, nothing of it is used)
                got = self.dev.walk_collect(flight["h"])
                self._unexplained(why, flight, got)
                flight = None
        if self.fault == "stop":
            self.fault = None
            if flight is not None:
                self.dev.walk_collect(flight["h"])
            raise WalkMismatch("HY4_WALK a test's order: the stop path (nothing is queued)")
        if flight is None:
            flight = self._host_pass(blocks)
        got = self.dev.walk_collect(flight["h"])
        if not self._fed_is(got, flight):
            if flight["host"]:
                raise WalkMismatch(f"HY4_WALK a host-written pass fed {got.fed}, the host wrote {flight['fed']}")
            self._unexplained("the device fed another pass than the host's walk gives", flight, got)
            flight = self._host_pass(blocks)
            got = self.dev.walk_collect(flight["h"])
            if not self._fed_is(got, flight):
                raise WalkMismatch(f"HY4_WALK a host-written pass fed {got.fed}, the host wrote {flight['fed']}")
        self.c["host" if flight["host"] else "device"] += 1
        # pass N is the host's: the next one at once, then the bookkeeping while it runs (ahead: True, or a function
        # asked HERE, behind the read: what arrived while the pass ran can still say no)
        if ahead and (ahead is True or ahead()):
            h = self.dev.walk_queue()
            nxt = walk(self.page, got.ids, got.fill, got.step1, got.step2, [0] * 16)
            self.dev.walk_fed(h, *self._rows(nxt))
            self.page[0:8], self.page[8:16] = nxt
            self.flight = {"h": h, "fed": nxt, "host": False}
            self.c["ahead"] += 1
        return self._results(blocks, got)

    @staticmethod
    def _rows(fed):
        tokens, positions = fed
        live = [p < IDLE_FROM for p in positions]
        return [t if ok else None for t, ok in zip(tokens, live)], [p if ok else None for p, ok in zip(positions, live)]

    @staticmethod
    def _fed_is(got, flight) -> bool:
        return got.fed is None or (list(got.fed[0:8]), list(got.fed[8:16])) == (
            list(flight["fed"][0]),
            list(flight["fed"][1]),
        )

    def _layout(self, blocks):
        """The blocks' rows as the device holds them: wiring[8], last[8], the layout's rows (a block's rows in the
        layout: rows[0] .. rows[0] + want, consecutive; ``rows`` itself may be cut to the drafts and tokens left).
        A block's limit is the request's ``last``, and never beyond the last position the device can hold for any
        row of the block (``dev.walk_limit(row)``, when the device has one: DecodeModel's is the last position the
        row's frame table maps). The device walks a block up to its limit with no host in between: a row it ran
        beyond its table would append nothing (the append kernels skip a frame that is not mapped) and read through
        a table entry that names no frame. With the limit at the table's end the device idles that row instead, the
        pass is not the one the loop asks for (_explain), and the blocks run again host-written, where the model
        refuses the position by name (DecodeModel._inputs). A caller that reserves a request's frames before its
        first pass (the serving loop: at admission, prompt + output limit) never meets this limit."""
        wiring, last, rows = [0] * ROWS, [0] * ROWS, set()
        held = getattr(self.dev, "walk_limit", None)
        for b in blocks:
            first, width = int(b.rows[0]), int(b.want) + 1
            assert tuple(b.rows) == tuple(range(first, first + len(b.rows))) and len(b.rows) <= width, (b.rows, b.want)
            assert first + width <= ROWS and len(b.rows) == 1 + len(b.drafts), (b.rows, b.want, b.drafts)
            limit = int(getattr(b, "last", -1))
            limit = limit if limit >= 0 else IDLE_FROM - 1
            if held is not None:  # (the walk limits a block by its FIRST row's word: one limit for all its rows)
                limit = max(0, min([limit] + [int(held(first + k)) for k in range(width)]))
            for k in range(width):
                assert first + k not in rows, f"row {first + k} is in two blocks"
                rows.add(first + k)
                wiring[first + k] = wiring_word(first, k, width)
                last[first + k] = limit
        return wiring, last, rows

    def _explain(self, fed, blocks) -> str:
        """'' when the pass the device's walk made (``fed``) is the pass ``blocks`` ask for: every block's rows at
        their tokens and positions, its cut rows idle, on the wiring and limits the device holds. Rows that run
        for no block (an ended request's) are counted as stale."""
        tokens, positions = fed
        wiring, last, rows = self._layout(blocks)
        for b in blocks:
            want = (int(b.token),) + tuple(int(v) for v in b.drafts)
            first, width = int(b.rows[0]), int(b.want) + 1
            for k in range(width):
                r = first + k
                if (self.page[16 + r], self.page[24 + r]) != (wiring[r], last[r]):
                    return f"row {r}: the device's wiring / limit {self.page[16 + r]:#x} / {self.page[24 + r]} are not the block's {wiring[r]:#x} / {last[r]}"
                if k < len(b.rows):
                    if (tokens[r], positions[r]) != (want[k], int(b.position) + k):
                        return f"row {r}: the walk feeds token {tokens[r]} at {positions[r]}, the loop asks {want[k]} at {int(b.position) + k}"
                elif positions[r] < IDLE_FROM:
                    return f"row {r}: the walk runs it at {positions[r]}, the loop cut the block to {len(b.rows)} rows"
        stale = sum(1 for r in range(ROWS) if positions[r] < IDLE_FROM and r not in rows)
        self.c["stale_rows"] += stale
        self.c["stale_passes"] += bool(stale)
        return ""

    def _unexplained(self, why, flight, got) -> None:
        self.c["mismatch"] += 1
        ran = [flight["fed"][1]] + ([list(got.fed[8:16])] if got.fed is not None else [])
        below = [
            (r, p[r], self.floor[r]) for p in ran for r in range(ROWS) if p[r] < IDLE_FROM and p[r] < self.floor[r]
        ]
        self.log(
            f"HY4_WALK MISMATCH {self.c['mismatch']}: {why}. The host's walk: {flight['fed']}; the device fed: "
            f"{None if got.fed is None else (list(got.fed[0:8]), list(got.fed[8:16]))}; the page {self.page}. The pass is "
            f"used for nothing; the blocks run again as a host-written pass."
        )
        if below:
            raise WalkMismatch(
                f"HY4_WALK the unexplained pass ran rows below their committed position (row, position, floor): {below}"
            )
        self.c["fallback"] += 1

    def _host_pass(self, blocks) -> dict:
        if self.fault_at is not None and self.c["host"] + 1 >= self.fault_at[1]:
            self.fault, self.fault_at = self.fault_at[0], None
        wiring, last, rows = self._layout(blocks)
        tokens, positions = [None] * ROWS, [None] * ROWS
        self.floor = [IDLE_FROM] * ROWS
        for b in blocks:
            want = (int(b.token),) + tuple(int(v) for v in b.drafts)
            for k in range(int(b.want) + 1):
                self.floor[int(b.rows[0]) + k] = int(b.position)
            for j, r in enumerate(b.rows):
                tokens[r], positions[r] = want[j], int(b.position) + j
        page, forced, fed = host_page(tokens, positions, wiring, last)
        device = page
        if self.fault in ("last", "below") and blocks:
            first, device = int(blocks[0].rows[0]), list(page)
            if self.fault == "last":  # (the block idles in the pass after this one, where the host expects it)
                for k in range(int(blocks[0].want) + 1):
                    device[24 + first + k] = int(blocks[0].position)
            else:
                device[8 + first] = max(0, int(blocks[0].position) - 1)
            self.fault = None
            self.c["faults"] += 1
        h = self.dev.walk_write(blocks, tokens, positions, device, forced, rows)
        self.page = list(page)
        self.page[0:8], self.page[8:16] = fed
        return {"h": h, "fed": fed, "host": True}

    def _results(self, blocks, got) -> list:
        """The host's walk (DecodeModel.decode_blocks's): per block (accepted, the a + 1 committed tokens, the next
        block's drafts: the fill's id of the anchor row and the draft steps' behind it, at most ``want``)."""
        out = []
        chain = (got.step1, got.step2)[: got.steps]
        for b in blocks:
            a = 0
            while a < len(b.drafts) and int(b.drafts[a]) == got.ids[b.rows[a]]:
                a += 1
            anchor, nxt = b.rows[a], ()
            if b.want:
                nxt = (int(got.fill[anchor]),)
                for i, c in enumerate(chain, start=1):
                    if not self.dev.walk_step_live(anchor, int(b.position) + a, i):
                        break
                    nxt += (int(c[anchor]),)
                nxt = nxt[: int(b.want)]
            for k in range(int(b.want) + 1):  # (the conversation's committed position from here on)
                self.floor[int(b.rows[0]) + k] = int(b.position) + a + 1
            out.append((a, tuple(int(got.ids[r]) for r in b.rows[: a + 1]), nxt))
        return out
