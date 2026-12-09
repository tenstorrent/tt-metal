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


# ================================================================================================================
# THE DFLY2 FORM (Hy4: no MTP layer; the drafter at the head of the verify pass, DecodeModel(dfly=True); spec
# hy4_specs/dfly2_device_spec.md section 3.6). kernels/embed_hub.cpp HY4_IN_WALK == 2 is ``dfly_walk`` word for word.
#
# The split stays: the device walks only a pass whose layout is the pass before's, queued ahead; every other pass is
# host-written, after the host has read the pass before. What changes: a block's later rows are DRAFT rows whose
# token the PASS makes (the mask id in the draft section; the draft id page in the verify's IN: host-written until
# the drafter's steps write it, WP7), in a device pass and in a host-written pass alike; each row carries the SOURCE
# ROW of its block (the row of the preceding decode pass whose final hidden and selection snapshots the block drafts
# from: first + accepted there). No fill or step pages.
#
#   WALK page   as above (32 words); words 0 .. 7: the tokens the rows RAN (a DRAFT row: the draft the verify fed)
#   FORCED page (16 words), word r:  FORCED | token: the host's token at the position in the walk page's word 8 + r
#                                    (the first row of a drafted block, or a prompt-forced row);
#                                    DRAFT (bit 30, no token): the host placed this row (its position in word 8 + r),
#                                    its token is the pass's own draft;
#                                    0: the walk's row (a device pass).   Word 8: STICKY, as above.
#   SOURCE page (16 words): the host's source row of each host-written row (NONE: no source); the walk's own in a
#               device pass is first + accepted.
#   DRAFT page  (16 words): the draft id of each DRAFT row, by the row (row first + j: draft j of its block)
#   READ pack   slot 0 HEAD's ids | slot 1 the fed page (tokens | positions as the rows ran) | slot 2 the source
#               page as the walk resolved it (16 words, NONE beyond the 8 rows and for an idle device row)
#   BLOCK page  (16 words, every chip, WP6) src | start of the 8 rows (dfly_in_walk below): the draft layers' source
#               and starts page (sparse_mla SM_SOURCE), written by the chip's own IN hub in a pass with a draft section

DRAFT = 1 << 30
NONE = 0xFFFFFFFF  # a source word: no source row
TOKEN_BITS = DRAFT - 1  # a forced word's token (the token ids are far below 2**30)
KIND_IDLE, KIND_TOKEN, KIND_DRAFT = 0, 1, 2
MASK_ID = 120009  # Hy4's mask token: the token of a DRAFT row in the draft section (spec 1.1)


def dfly_walk(page, ids, forced, source):
    """page: the walk page's 32 words; ids: HEAD's ids of the pass before (>= 8 words); forced: the forced page
    (>= 8 words); source: the host's source page (>= 8 words). Returns (tokens[8], positions[8], kinds[8], src[8]):
    a DRAFT row's token is 0 here (the pass's own draft takes its place: ``dfly_fed``)."""
    fed, pos, wiring, last = page[0:8], page[8:16], page[16:24], page[24:32]
    tokens, positions, kinds, src = [0] * ROWS, [IDLE] * ROWS, [KIND_IDLE] * ROWS, [NONE] * ROWS
    for r in range(ROWS):
        if forced[r] & (FORCED | DRAFT):  # the host's row: its position, its token or the pass's draft
            src[r] = int(source[r])
            if pos[r] >= IDLE_FROM:
                continue
            positions[r] = pos[r]
            if forced[r] & FORCED:
                tokens[r], kinds[r] = forced[r] & TOKEN_BITS, KIND_TOKEN
            else:
                kinds[r] = KIND_DRAFT
            continue
        first, index, rows = wiring[r] & 0xFF, (wiring[r] >> 8) & 0xFF, (wiring[r] >> 16) & 0xFF
        if rows == 0 or first + rows > ROWS or pos[first] >= IDLE_FROM:  # not bound, or its block idled
            continue
        a = 0
        while a + 1 < rows and pos[first + a + 1] < IDLE_FROM and fed[first + a + 1] == ids[first + a]:
            a += 1
        q = pos[first] + a + 1 + index
        if q > last[first]:
            continue
        positions[r], src[r] = q, first + a
        if index == 0:
            tokens[r], kinds[r] = ids[first + a], KIND_TOKEN
        else:
            kinds[r] = KIND_DRAFT
    return tokens, positions, kinds, src


def dfly_fed(tokens, kinds, drafts, vocab=None):
    """The tokens the verify's IN feeds (and writes into the fed page and the walk page's words 0 .. 7): a TOKEN row
    its token, a DRAFT row its word of the draft page, an idle row 0; an id outside the table (vocab) reads 0, as
    the kernel's clamp does."""
    out = []
    for t, k, d in zip(tokens, kinds, drafts):
        v = int(t) if k == KIND_TOKEN else int(d) if k == KIND_DRAFT else 0
        out.append(0 if vocab is not None and v >= vocab else v)
    return out


def dfly_forced_after(forced):
    """The forced page behind a pass: cleared by the root when a row was the host's (FORCED or DRAFT), unless the
    page is sticky."""
    if forced[STICKY] or not any(v & (FORCED | DRAFT) for v in forced[:ROWS]):
        return list(forced)
    return [0] * len(forced)


# ----------------------------------------------------------------------------------------------------------------
# The two IN programs of a pass WITH a draft section (spec 3.6, "Kinds on the root, between the two IN programs";
# WP6). kernels/dfly_in.hpp is these two functions word for word (embed_hub.cpp HY4_IN_WALK == 3 / 4; host-compiled
# and compared in model/tests/test_dfly_in_host.py).
#
#   form 3 (D-in, the pass's FIRST IN program: the drafter's fusion table T'):  dfly_in_walk = dfly_walk, and
#       the broadcast of 128 B to every chip: words 0 .. 7 the table ids (a TOKEN row its token, a DRAFT row the mask
#       id 120009, an idle row 0), 8 .. 15 the positions, 16 .. 23 src, 24 .. 31 start (dfly_starts). The FED page
#       and the walk page's words 0 .. 15: a TOKEN row's token, the word DRAFT (bit 30) on a DRAFT row, the
#       positions. SOURCES as form 2. FORCED cleared as form 2. Every chip's hub: its step page's positions (the
#       step kernel runs in THIS program) and its BLOCK page (words 0 .. 7 src, 8 .. 15 start: block_page).
#   form 4 (the verify's IN behind the draft section, on the embedding table): dfly_in_feed: a FED word with bit
#       30 becomes the DRAFT page's word (clamped to the table), the others stay; the completed 16 words go to FED
#       and to the walk page's words 0 .. 15; the broadcast is tokens | positions (64 B). No walk, no FORCED, no
#       SOURCES, no step kernel and no page write on the chips (the pass's positions, RoPE tiles and contexts are
#       the ones form 3's step kernel made: the step page's pass counter advances once a pass, in form 3).
# So form 4 after form 3 feeds what form 2 feeds (dfly_fed(dfly_walk(..))); the host never sees the FED page between
# the two (it reads once, behind the pass).
def dfly_starts(page, positions):
    """start[r] = position[r] - index(wiring[r]) of every live row (the block's first position: by construction in
    a device pass, by the host's wiring of its layout in a host-written one); IDLE for an idle row. A first row has
    start == position (D-in's restore takes the kept row there)."""
    return [
        IDLE if positions[r] >= IDLE_FROM else (int(positions[r]) - ((int(page[16 + r]) >> 8) & 0xFF)) & 0xFFFFFFFF
        for r in range(ROWS)
    ]


def dfly_in_walk(page, ids, forced, source, vocab, mask=MASK_ID):
    """Form 3 (D-in) on the root's pages, as the kernel: (broadcast[32], fed[16], sources[16], clear) where ``fed``
    is the FED page and the walk page's first 16 words as form 3 leaves them and ``clear`` says whether the root
    clears the forced page behind the pass."""
    assert 0 <= int(mask) < int(vocab), (mask, vocab)
    tokens, positions, kinds, src = dfly_walk(page, ids, forced, source)
    starts = dfly_starts(page, positions)
    clamp = lambda t: 0 if int(t) >= vocab else int(t)
    table = [int(mask) if k == KIND_DRAFT else clamp(t) if k == KIND_TOKEN else 0 for t, k in zip(tokens, kinds)]
    fed = [DRAFT if k == KIND_DRAFT else clamp(t) if k == KIND_TOKEN else 0 for t, k in zip(tokens, kinds)]
    broadcast = table + list(positions) + [int(v) for v in src] + starts
    clear = not forced[STICKY] and any(v & (FORCED | DRAFT) for v in forced[:ROWS])
    return broadcast, fed + list(positions), [int(v) for v in src] + [NONE] * ROWS, clear


def dfly_in_feed(fed, drafts, vocab):
    """Form 4 (the verify's IN behind a draft section): the FED page's 16 words as form 3 left them -> as the rows
    run (a DRAFT word: the draft page's word r, an id outside the table 0)."""
    out = []
    for r in range(ROWS):
        w = int(fed[r])
        t = int(drafts[r]) if w & DRAFT else w
        out.append(0 if t >= vocab else t)
    return out + [int(v) for v in fed[ROWS : 2 * ROWS]]


def dfly_prev(fed, drafts, vocab):
    """Form 5 (the two table gathers of a correction step of the draft section, WP7; kernels/dfly_in.hpp prev5): the
    PREV wiring of spec 3.4 on the FED page as form 3 left it and the DRAFT page as the step before left it: row r's
    prev is the token row r - 1 runs (dfly_in_feed's word r - 1: a TOKEN row's token, a DRAFT row's draft), row 0's 0
    (its draft is never fed). 16 words: the 8 table ids, then 0 (the broadcast carries table ids only).
    Row first + j of a block (j >= 1) thus takes t_a for j = 1 and draft j - 1 of the step before otherwise, and holds
    its final draft from step j on (steps counted from 1): S = (the widest block) - 1 steps make every row final."""
    done = dfly_in_feed(fed, drafts, vocab)
    return [0] + [int(v) for v in done[: ROWS - 1]] + [0] * ROWS


def block_page(broadcast):
    """A chip's BLOCK page (16 words) as its hub writes it from form 3's broadcast: src | start."""
    return [int(v) for v in broadcast[16:24]] + [int(v) for v in broadcast[24:32]]


def dfly_host_page(tokens, positions, kinds, src, wiring, last, sticky=False):
    """A pass the HOST writes in the DFly2 form: row r is a TOKEN row (kinds[r] KIND_TOKEN, tokens[r] its token), a
    DRAFT row (KIND_DRAFT: its token is the pass's draft) or idle (KIND_IDLE, or a position None). src[r]: the row's
    source row (None: NONE). The writer's invariants (spec 3.6): a DRAFT row's block has a live TOKEN first row in
    the same pass, its positions are consecutive, and its source is not NONE. Returns (the walk page's 32 words, the
    forced page's 16 words, the source page's 16 words, (tokens, positions, kinds, src) of ``dfly_walk`` on them)."""
    assert len(tokens) == len(positions) == len(kinds) == len(src) == len(wiring) == len(last) == ROWS
    page, forced, source = [0] * 32, [0] * 16, [NONE] * 16
    live = [positions[r] is not None and kinds[r] != KIND_IDLE for r in range(ROWS)]
    for r in range(ROWS):
        page[16 + r], page[24 + r] = int(wiring[r]), int(last[r])
        source[r] = NONE if src[r] is None else int(src[r])
        if not live[r]:
            page[8 + r], forced[r] = IDLE, FORCED  # (an idle host row, as host_page writes one)
            continue
        assert 0 <= int(positions[r]) < IDLE_FROM, (r, positions[r])
        page[8 + r] = int(positions[r])
        if kinds[r] == KIND_TOKEN:
            assert 0 <= int(tokens[r]) < DRAFT, (r, tokens[r])
            page[r], forced[r] = int(tokens[r]), FORCED | int(tokens[r])
        else:
            assert kinds[r] == KIND_DRAFT, (r, kinds[r])
            first = int(wiring[r]) & 0xFF
            assert source[r] != NONE, f"row {r}: a DRAFT row without a source row"
            assert first < r and all(
                live[k] and int(positions[k]) == int(positions[first]) + (k - first) for k in range(first, r + 1)
            ), f"row {r}: a DRAFT row whose block has no live rows {first} .. {r} on consecutive positions"
            assert kinds[first] == KIND_TOKEN and source[first] == source[r], (r, first, kinds[first], src)
            forced[r] = DRAFT
    forced[STICKY] = int(bool(sticky))
    return page, forced, source, dfly_walk(page, [0] * ROWS, forced, source)


def dfly_probe_page(mirror, fed, wiring, last):
    """The page of a PROBE's replays (DecodeModel.time_pass behind a pass of the DFly2 form): the pass again with
    EVERY live row forced to the token it ran. ``mirror``: (tokens, positions, kinds, src) of the pass as the host
    knows it; ``fed``: the read pack's fed page of that pass (16 words: the tokens | positions the rows ran, a DRAFT
    row's token the draft it fed). A replay runs the pass's traces again (the section, S steps, the verify): with the
    drafter on the device the section drafts from the state the pass's own keep has rewritten, so a DRAFT row left a
    DRAFT row would feed another draft and the verify would rewrite the KV rows of positions P + 1 .. with the latent
    of another token. Forced, every row feeds what it fed (the section's drafts are read by nobody), the KV rows,
    the kept rows and the snapshots are written again with what they hold. The wiring, the limits and the sources
    stay the pass's (the section's starts and source rows as in the pass). Returns dfly_host_page's four values
    (sticky: every replay takes the same page)."""
    tokens, positions, kinds, src = (list(v) for v in mirror)
    ran, ran_pos = [int(v) for v in fed[0:ROWS]], [int(v) for v in fed[ROWS : 2 * ROWS]]
    live = [int(p) < IDLE_FROM and k != KIND_IDLE for p, k in zip(positions, kinds)]
    for r in range(ROWS):
        if not live[r]:
            continue
        assert ran_pos[r] == int(
            positions[r]
        ), f"row {r}: the fed page's position {ran_pos[r]} is not the pass's {positions[r]}"
        assert kinds[r] != KIND_TOKEN or ran[r] == int(
            tokens[r]
        ), f"row {r}: fed {ran[r]}, the pass's token {tokens[r]}"
    return dfly_host_page(
        [ran[r] if live[r] else 0 for r in range(ROWS)],
        [int(positions[r]) if live[r] else None for r in range(ROWS)],
        [KIND_TOKEN if live[r] else KIND_IDLE for r in range(ROWS)],
        [None if int(v) == NONE else int(v) for v in src],
        wiring, last, sticky=True,
    )  # fmt: skip


# What one read of the read pack brings in the DFly2 form: HEAD's ids, ``fed``: the fed page's 16 words (tokens |
# positions as the rows ran; None: no device behind the read, the mock), ``source``: the source page as the walk
# resolved it (None alike).
Read2 = namedtuple("Read2", "ids fed source")


class DflyWalkDriver(WalkDriver):
    """WalkDriver in the DFly2 form (spec 3.6, "The walk in the DFly2 form"). ``decode_blocks(blocks, ahead)`` is
    one pass; a block is (rows, token, position, drafts, want, last, src):
      rows     its live rows (consecutive); the layout's rows of the block are rows[0] .. rows[0] + want;
      token    the token at ``position`` (the bonus token: the last the backbone chose, or a prompt's token);
      drafts   EMPTY (a drafted block's rows 1 .. are DRAFT rows whose tokens the pass makes; ``drafts`` keeps a
               meaning only in DecodeModel._decode_blocks_dfly, the no-walk test form);
      forced   (optional, default ()) a PROMPT-FORCED block (spec 3.6.4; the prompt's tail fed by decode passes):
               the prompt's tokens at position + 1 .., at least len(rows) - 1 of them; row j >= 1 feeds forced[j - 1].
               Such a block has no DRAFT row and no accept rule: accepted = len(rows) - 1, its tokens are plan.py's
               forced result (forced[j] while there is one, else the model's id of row j); it is never walked by the
               device, so no pass is queued ahead behind a pass that holds one. (A block is either all host tokens
               or a first row + DRAFT rows, never a mix.)
      src      the block's source row (the row of the preceding decode pass its drafts start from: that pass's first
               row of the conversation + the drafts accepted there), or -1 / None: no valid state; such a block
               must be one row wide (or prompt-forced).
    The device (DecodeModel in the DFly2 form; an emulated one in serve/tests/test_device_walk.py):
      walk_write(blocks, tokens, positions, page, forced, rows, source=) -> h   the host-written pass
      walk_drafts(words)                      (optional) the draft page's 8 words, written before the next pass is
                                              queued (host-written until the drafter's steps make the page, WP7)
      walk_queue(), walk_fed(h, tokens, positions), walk_collect(h) -> Read2, walk_limit(row), walk_sync()  as above
      walk_mirror(fed)                        (optional) the host's mirror of a pass queued ahead: (tokens,
                                              positions, kinds, src)
      walk_steps(steps)                       (optional, WP8) S of the pass about to be written or queued: the
                                              largest index of a DRAFT row in its block (0: no DRAFT row: the
                                              device then runs no draft section, spec 3.4 R4)
    ``drafter`` (optional; until WP7): drafter(tokens, positions, kinds, src) -> 8 draft ids by row, asked before
    every pass for the rows the host's mirror gives (a DRAFT row's id is the draft the verify feeds it); its page is
    written with the pass (walk_drafts). Without it the draft page is left as the device holds it.
    The two checks of every pass: the mirror against the blocks (positions, first rows' tokens, the sources), and
    the read pack against the mirror (positions of every row, tokens of TOKEN rows, the sources; the DRAFT rows'
    tokens against the draft page when the host wrote it). The DRAFT rows' tokens are then TAKEN FROM THE FED PAGE:
    a block's ``accepted`` is plan.py's rule on the fed tokens and HEAD's ids. Results per block: (accepted, the
    accepted + 1 committed tokens, ()): the pass makes the next block's drafts itself; the next block's source row
    is rows[0] + accepted. A pass that fails a check is used for nothing and the blocks run again host-written, as
    in WalkDriver, but a drafted block then runs its first row only (``_cut``: the dropped pass rewrote the rows'
    draft state)."""

    def __init__(self, dev, log=None, drafter=None):
        super().__init__(dev, log)
        self.drafter = drafter
        self.source = [NONE] * 16  # the source page as the last queued pass leaves it (the walk's)
        self.drafts = None  # the draft page the host wrote for the pass in flight (None: the device's own)
        self.c["draft_rows"] = 0  # DRAFT rows the passes ran (their tokens from the fed page)
        # (WP8: host-written passes with DRAFT rows; passes with a draft section, S > 0: spec 3.4 R4)
        self.c["host_draft"] = self.c["section"] = 0

    # ---- one pass ------------------------------------------------------------------------------------------------
    def decode_blocks(self, blocks, ahead=False) -> list:
        flight, self.flight = self.flight, None
        if flight is not None:
            why = self._explain(flight["fed"], blocks)
            if why:
                got = self.dev.walk_collect(flight["h"])
                self._unexplained(why, flight, got)
                flight = None
                blocks = self._cut(blocks)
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
                raise WalkMismatch(
                    f"HY4_WALK a host-written pass fed {got.fed} / sources {got.source}, the host wrote {flight['fed']}"
                )
            self._unexplained("the device fed another pass than the host's walk gives", flight, got)
            blocks = self._cut(blocks)
            flight = self._host_pass(blocks)
            got = self.dev.walk_collect(flight["h"])
            if not self._fed_is(got, flight):
                raise WalkMismatch(
                    f"HY4_WALK a host-written pass fed {got.fed} / sources {got.source}, the host wrote {flight['fed']}"
                )
        self.c["host" if flight["host"] else "device"] += 1
        fed = self._took(got, flight)
        # (no pass queued ahead behind a prompt-forced block: the device's walk would take its tokens for drafts)
        if ahead and not any(_forced(b) for b in blocks) and (ahead is True or ahead()):
            nxt = dfly_walk(self.page, got.ids, [0] * 16, [NONE] * 16)
            self._ask_drafts(nxt)
            self._steps(self.page, nxt[2])
            h = self.dev.walk_queue()
            self.dev.walk_fed(h, *self._rows(nxt[:2]))
            if hasattr(self.dev, "walk_mirror"):  # (the model's time_pass replays the pass as the host knows it)
                self.dev.walk_mirror(nxt)
            self.page[8:16] = nxt[1]  # (words 0 .. 7: what the rows ran, from the pass's read: _took)
            self.source[0:8] = nxt[3]
            self.flight = {"h": h, "fed": nxt, "host": False, "drafts": self.drafts}
            self.c["ahead"] += 1
        return self._results(blocks, got, fed)

    @staticmethod
    def _cut(blocks) -> list:
        """The blocks of a fallback pass (the same blocks again, host-written, behind a pass that ran and is used for
        nothing): a drafted block runs its first row only, with no source. The pass that was dropped rewrote every
        row's draft state, so the source row the loop named is no longer what it was (R3: drafts only from the
        immediately preceding decode pass); a prompt-forced block stays as it is (its rows are host tokens). The
        loop gets (0, (the first row's id,), ()) for a cut block, and its next source row is its first row."""
        return [b if _forced(b) else _FirstRow(b) for b in blocks]

    def _steps(self, page, kinds) -> int:
        """S of the pass the host is about to write or queue (spec 3.4 R4): the largest index of a DRAFT row in its
        block (the wiring words of ``page``; a DRAFT row j of a block holds its final draft after step j), 0 when the
        pass has no DRAFT row; handed to the device (``walk_steps``, optional) before the pass."""
        steps = max([(int(page[16 + r]) >> 8) & 0xFF for r in range(ROWS) if kinds[r] == KIND_DRAFT], default=0)
        self.c["section"] += steps > 0
        if hasattr(self.dev, "walk_steps"):
            self.dev.walk_steps(steps)
        return steps

    def _ask_drafts(self, mirror) -> None:
        self.drafts = None
        if self.drafter is not None:
            words = [int(v) for v in self.drafter(*mirror)]
            assert len(words) == ROWS, words
            self.drafts = words
            self.dev.walk_drafts(words)

    def _took(self, got, flight) -> list:
        """The tokens the pass ran: the host's mirror for TOKEN rows, the fed page for DRAFT rows (the mock, which has
        no fed page: the draft page the host wrote, else 0). The walk page's words 0 .. 7 as the root left them."""
        tokens, positions, kinds, src = flight["fed"]
        if got.fed is not None:
            ran = [int(v) for v in got.fed[0:8]]
        else:
            drafts = flight.get("drafts") or [0] * ROWS
            ran = dfly_fed(tokens, kinds, drafts)
        self.page[0:8] = ran
        self.c["draft_rows"] += sum(k == KIND_DRAFT for k in kinds)
        return ran

    @staticmethod
    def _rows(fed):
        tokens, positions = fed[0], fed[1]
        live = [p < IDLE_FROM for p in positions]
        return [t if ok else None for t, ok in zip(tokens, live)], [p if ok else None for p, ok in zip(positions, live)]

    @staticmethod
    def _fed_is(got, flight) -> bool:
        """The read pack against the mirror: every row's position, the TOKEN rows' tokens, every live row's source;
        the DRAFT rows' tokens against the draft page when the host wrote one."""
        if got.fed is None:
            return True
        tokens, positions, kinds, src = flight["fed"]
        if [int(v) for v in got.fed[8:16]] != list(positions):
            return False
        drafts = flight.get("drafts")
        for r in range(ROWS):
            if kinds[r] == KIND_TOKEN and int(got.fed[r]) != tokens[r]:
                return False
            if kinds[r] == KIND_DRAFT and drafts is not None and int(got.fed[r]) != drafts[r]:
                return False
            if positions[r] < IDLE_FROM and got.source is not None and int(got.source[r]) != src[r]:
                return False
        return True

    @staticmethod
    def _src(b) -> int:
        v = getattr(b, "src", None)
        return NONE if v is None or int(v) < 0 else int(v)

    def _block_rows(self, b):
        """[(row, token or None, position, kind)] of a block's live rows, as the host asks for them."""
        assert not tuple(
            getattr(b, "drafts", ()) or ()
        ), f"rows {b.rows}: the walk's blocks carry no host drafts (a prompt's tokens go in Block.forced, spec 3.6.4)"
        forced = _forced(b)
        host = (int(b.token),) + forced[: len(b.rows) - 1]
        if forced:
            assert len(forced) >= len(b.rows) - 1, f"a prompt-forced block gives every row's token: {b.rows}, {forced}"
        else:
            assert (
                len(b.rows) == 1 or self._src(b) != NONE
            ), f"rows {b.rows}: a block with no source row is one row wide"
        out = []
        for j, r in enumerate(b.rows):
            if j < len(host):
                out.append((r, host[j], int(b.position) + j, KIND_TOKEN))
            else:
                out.append((r, None, int(b.position) + j, KIND_DRAFT))
        return out

    def _explain(self, fed, blocks) -> str:
        tokens, positions, kinds, src = fed
        wiring, last, rows = self._layout(blocks)
        for b in blocks:
            first, width = int(b.rows[0]), int(b.want) + 1
            want = {r: (t, p, k) for r, t, p, k in self._block_rows(b)}
            for k in range(width):
                r = first + k
                if (self.page[16 + r], self.page[24 + r]) != (wiring[r], last[r]):
                    return f"row {r}: the device's wiring / limit {self.page[16 + r]:#x} / {self.page[24 + r]} are not the block's {wiring[r]:#x} / {last[r]}"
                if r in want:
                    t, p, kind = want[r]
                    if (positions[r], kinds[r]) != (p, kind) or (kind == KIND_TOKEN and tokens[r] != t):
                        return f"row {r}: the walk feeds {tokens[r]} ({kinds[r]}) at {positions[r]}, the loop asks {t} ({kind}) at {p}"
                    if self._src(b) != NONE and src[r] != self._src(b):
                        return f"row {r}: the walk's source row {src[r]}, the loop's {self._src(b)}"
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
            f"{None if got.fed is None else (list(got.fed[0:8]), list(got.fed[8:16]))}, sources "
            f"{None if got.source is None else list(got.source[0:8])}; the page {self.page}. The pass is used for "
            f"nothing; the blocks run again as a host-written pass."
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
        tokens, positions, kinds, src = [None] * ROWS, [None] * ROWS, [KIND_IDLE] * ROWS, [None] * ROWS
        self.floor = [IDLE_FROM] * ROWS
        for b in blocks:
            for k in range(int(b.want) + 1):
                self.floor[int(b.rows[0]) + k] = int(b.position)
            for r, t, p, kind in self._block_rows(b):
                tokens[r], positions[r], kinds[r] = t, p, kind
                src[r] = None if self._src(b) == NONE else self._src(b)
        page, forced, source, fed = dfly_host_page(tokens, positions, kinds, src, wiring, last)
        device = page
        if self.fault in ("last", "below") and blocks:
            first, device = int(blocks[0].rows[0]), list(page)
            if self.fault == "last":
                for k in range(int(blocks[0].want) + 1):
                    device[24 + first + k] = int(blocks[0].position)
            else:
                device[8 + first] = max(0, int(blocks[0].position) - 1)
            self.fault = None
            self.c["faults"] += 1
        self._ask_drafts(fed)
        self.c["host_draft"] += any(k == KIND_DRAFT for k in fed[2])
        self._steps(page, fed[2])
        h = self.dev.walk_write(
            blocks, self._rows(fed[:2])[0], self._rows(fed[:2])[1], device, forced, rows, source=source
        )
        self.page = list(page)
        self.page[8:16] = fed[1]
        self.source = list(source)
        return {"h": h, "fed": fed, "host": True, "drafts": self.drafts}

    def _layout(self, blocks):
        """WalkDriver._layout on the DFly2 form's blocks (a block's live rows: its first row and DRAFT rows, or a
        prompt-forced block's rows; the layout's: rows[0] .. rows[0] + want)."""
        return WalkDriver._layout(self, [_AsMtp(b) for b in blocks])

    def _results(self, blocks, got, ran) -> list:
        """Per block (accepted, the accepted + 1 committed tokens, ()): a drafted block's a = the leading rows j >= 1
        whose fed token equals HEAD's id of row j - 1, its tokens HEAD's ids of rows 0 .. a; a prompt-forced block
        (spec 3.6.4) has no accept rule: a = len(rows) - 1 and its tokens are plan.py's forced result."""
        out = []
        for b in blocks:
            forced = _forced(b)
            if forced:
                a, tokens = forced_result(forced, [int(got.ids[r]) for r in b.rows])
            else:
                a = 0
                while a + 1 < len(b.rows) and ran[b.rows[a + 1]] == int(got.ids[b.rows[a]]):
                    a += 1
                tokens = tuple(int(got.ids[r]) for r in b.rows[: a + 1])
            for k in range(int(b.want) + 1):  # (the conversation's committed position from here on)
                self.floor[int(b.rows[0]) + k] = int(b.position) + a + 1
            out.append((a, tokens, ()))
        return out


class _AsMtp:
    """A DFly2 block as WalkDriver._layout reads one (rows, want, last; ``drafts`` sized to the rows)."""

    def __init__(self, b):
        self.rows, self.want, self.last = tuple(b.rows), int(b.want), getattr(b, "last", -1)
        self.drafts = (0,) * (len(self.rows) - 1)


def _forced(b) -> tuple:
    """A block's prompt-forced tokens (Block.forced; () for a drafted block)."""
    return tuple(int(v) for v in (getattr(b, "forced", ()) or ()))


def forced_result(forced, ids) -> tuple:
    """(accepted, tokens) of a prompt-forced block of len(ids) rows (spec 3.6.4; mtp/plan.py verify with forced
    tokens): every row is right, accepted = rows - 1; the token after row j is forced[j] while the block has one,
    else ``ids[j]`` (the model's id: only for the last row, when the prompt ended inside the block)."""
    rows = len(ids)
    return rows - 1, tuple(int(forced[j]) if j < len(forced) else int(ids[j]) for j in range(rows))


class _FirstRow:
    """A drafted block cut to its first row, with no source (DflyWalkDriver._cut)."""

    def __init__(self, b):
        self.rows, self.token, self.position, self.drafts = (b.rows[0],), b.token, b.position, ()
        self.forced = ()
        self.want, self.last, self.src, self.start = b.want, getattr(b, "last", -1), -1, getattr(b, "start", 0)
