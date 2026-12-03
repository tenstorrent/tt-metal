# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Decode serving loop (PLAN.md 7): every prompt token costs one pass, unless the model has a prefill entry
(``supports_prefill``, PLAN.md 18), which writes a long prompt in passes of up to ``prefill_chunk`` tokens.

The model behind it (``DecodeModel``): ``rows`` conversations side by side, one token per row and pass.

    reset_row(row)             the row's conversation starts empty; its next position is 0
    step(tokens, positions)    len == rows, None = idle row; an active row runs its token at its position (0 after
                               reset_row, then +1 each call) and gets the greedy next-token id back

The loop (one device-owner thread; it alone calls the model, the factory that builds it included):

    admit     waiting requests in arrival order onto free rows. A free row whose kept context (the tokens it was
              fed, in position order) is a proper prefix of the request's prompt is continued from there
              (``prefix_reuse``); otherwise the row that was released longest ago is reset.
    pass      every bound row gives one token: the next token of its prompt, or its last output
    hand out  a row whose token was the last of its prompt, or an output, gets the pass's output: it is the
              request's next generated token. EOS / a stop id ends the request (the id is not emitted), so does
              ``max_new`` (emitted). The row is released; its context is kept until the row is reset.

A request that arrives during a pass waits for the next one; a cancelled request gives its row back before the
next pass. Outputs of prompt tokens before the last are ignored. Sampling is the model's: greedy.

With a prefilling model (``supports_prefill`` and ``supports_rewind``; ``prefill(row, ids, start, end)`` writes
``ids[start:end]`` of ONE row in one call during which no row decodes, and gives no output):

    plan      for a row that shares K leading tokens with the prompt of N (K at most N - 1): ``start`` = K rounded
              down to ``prefill_grid``, ``passes`` = the prefill passes over [start, N - 1). Prefill when there is
              at least one pass and they replace at least ``prefill_min_tokens`` steps each,
              (N - 1 - K) / passes >= prefill_min_tokens; otherwise steps from K, as above.
    admit     the free row that keeps the most tokens under its plan (``start`` with prefill, K with steps; a K
              below ``prefill_min_tokens`` counts as nothing), on a tie the row released longest ago. The row is
              cut back to what it keeps; with prefill the request queues for prefill passes.
    prefill   one pass per loop iteration, for the request that queued first (it keeps the head until its prompt
              is in): ``ids[p:min(N - 1, p + chunk)]``. After the pass that reaches N - 1 the request joins the
              decode passes with its last prompt token at position N - 1, whose output is its first token.
    order     after a prefill pass, while any row has decode work (generating or feeding prompt tokens by steps),
              ``decode_between`` decode passes run before the next prefill pass; with no decode work, prefill
              passes run back to back. A row in its prefill phase is idle (None) in decode passes.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque
from typing import Callable, Optional, Protocol, Sequence

log = logging.getLogger("hy4.serve.decode_loop")


class DecodeModel(Protocol):
    rows: int  # rows per pass
    max_positions: int  # tokens one row can hold

    def reset_row(self, row: int) -> None:
        """The row's conversation starts empty; its next position is 0."""

    def step(self, tokens: Sequence[Optional[int]], positions: Sequence[Optional[int]]) -> list:
        """One pass for all rows. len == rows; None = idle row. Returns the greedy next-token id per row
        (anything on an idle row)."""

    # Optional: ``close()``. When the model has one, the loop calls it on the device-owner thread after the last
    # pass (a stop, or a failed pass), so that the process itself gives the device back.
    # Optional, the extended interface (PLAN.md 13): ``supports_rewind`` + ``reset_row(row, keep=k)`` (the row keeps
    # its first k positions; the loop then reuses the common beginning of a row and a new prompt), and
    # ``supports_logits`` + ``step(tokens, positions, want_logits=True) -> (ids, logits [rows, vocab])`` (not used
    # by this loop; the vLLM plugin class needs it for host sampling).
    # Optional, the prefill entry (PLAN.md 18): ``supports_prefill`` (needs ``supports_rewind``: a reused row is cut
    # back to the grid) + ``prefill_chunk``
    # (most tokens one pass writes) + ``prefill_grid`` (a pass starts at a multiple of it) +
    # ``prefill(row, ids, start, end)``: one pass, synchronous, on the device-owner thread; writes ``ids[start:end]``
    # at positions [start, end) of a row whose next position is ``start`` and that holds ``ids[:start]``; no output;
    # afterwards the row's next position is ``end``.


class PromptTooLong(ValueError):
    pass


def _common_prefix(a: Sequence[int], b: Sequence[int], limit: int) -> int:
    """How many leading tokens two sequences share, at most ``limit``."""
    n = min(len(a), len(b), limit)
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class DecodeRequest:
    """One completion. ``emit(token_id, finish)`` is called on the device thread: (id, None) per generated token,
    then (None, reason) once: "stop", "length", "cancelled" or "error: ...". It must not block."""

    _next_id = 0
    _id_lock = threading.Lock()

    def __init__(
        self,
        ids: Sequence[int],
        max_new: int,
        emit: Callable[[Optional[int], Optional[str]], None],
        stop_ids: Sequence[int] = (),
        ignore_eos: bool = False,
        meta: Optional[dict] = None,
    ):
        with DecodeRequest._id_lock:
            DecodeRequest._next_id += 1
            self.rid = DecodeRequest._next_id
        self.ids = [int(t) for t in ids]
        self.n = len(self.ids)
        self.max_new = int(max_new)
        self.emit = emit
        self.stop_ids = frozenset(int(t) for t in stop_ids)
        self.ignore_eos = ignore_eos
        self.meta = meta or {}
        self.cancelled = False
        # set by the loop
        self.row: Optional[int] = None
        self.reused = 0  # prompt tokens the row already held
        self.fed = 0  # prompt tokens the row holds (reused ones included)
        self.generated = 0
        self.last: Optional[int] = None  # the output that is fed next
        self.finish: Optional[str] = None
        self.passes = 0  # decode passes its row took part in
        # the prefill phase (a prefilling model, a long prompt): ``pf_pos`` is where its next prefill pass starts,
        # None when the request is not (or no longer) in that phase
        self.pf_pos: Optional[int] = None
        self.prefill_passes = 0
        self.prefill_tokens = 0  # prompt tokens written by prefill passes
        self.step_tokens = 0  # prompt tokens fed through step (after a prefill: the last one)
        self.t_submit = time.perf_counter()
        self.t_bound = self.t_first = self.t_done = None

    def record(self) -> dict:
        r = {
            "rid": self.rid, "prompt_tokens": self.n, "reused_tokens": self.reused, "generated": self.generated,
            "max_new": self.max_new, "finish": self.finish, "row": self.row, "passes": self.passes,
            "prefill_tokens": self.prefill_tokens, "prefill_passes": self.prefill_passes,
            "step_tokens": self.step_tokens,
            "admit_to_first_s": None if self.t_first is None or self.t_bound is None else self.t_first - self.t_bound,
            "wait_row_s": None if self.t_bound is None else self.t_bound - self.t_submit,
            "ttft_s": None if self.t_first is None else self.t_first - self.t_submit,
            "total_s": None if self.t_done is None else self.t_done - self.t_submit,
        }  # fmt: skip
        r.update(self.meta)
        return r


class _Row:
    __slots__ = ("req", "kept", "position", "released")

    def __init__(self):
        self.req: Optional[DecodeRequest] = None
        self.kept: list = []  # the tokens the row holds, kept[p] at position p
        self.position = 0  # the row's next position (== len(kept))
        self.released = 0  # order of release: the row released longest ago is reset first


class DecodeLoop:
    """The loop and its device-owner thread. ``model_factory()`` is called on that thread."""

    def __init__(
        self,
        model_factory: Callable[[], DecodeModel],
        eos_ids: Sequence[int] = (),
        prefix_reuse: bool = True,
        on_done: Optional[Callable[[dict], None]] = None,
        prefill_min_tokens: int = 64,
        decode_between: int = 4,
    ):
        assert prefill_min_tokens >= 0 and decode_between >= 0, (prefill_min_tokens, decode_between)
        # with a prefilling model: a request is prefilled when every prefill pass it needs replaces at least this
        # many steps, (prompt - 1 - common prefix) / passes; and this many decode passes run between two prefill
        # passes while any row has decode work
        self.prefill_min_tokens, self.decode_between = int(prefill_min_tokens), int(decode_between)
        self._factory = model_factory
        self.eos_ids = frozenset(int(t) for t in eos_ids)
        self.prefix_reuse = prefix_reuse
        self.on_done = on_done
        self.model: Optional[DecodeModel] = None
        self.rows = self.max_positions = None
        self.error: Optional[str] = None  # why the thread ended, when it did by itself
        self.closed = False  # model.close() has returned
        self.ready = threading.Event()  # the model is built (or building it failed: ``error``)
        self._cv = threading.Condition()
        self._waiting: deque = deque()
        self._running = False
        self._stop_asked = False  # request_stop() / stop() was called (also before the loop began)
        self._thread: Optional[threading.Thread] = None
        self._rows: list = []
        self._rewind = False  # the model has ``reset_row(row, keep=k)`` (``supports_rewind``)
        self._prefill = False  # the model has ``prefill`` (``supports_prefill``) and can rewind
        self._pf_grid = self._pf_stride = None  # a prefill pass starts on the grid and takes ``stride`` tokens
        self._prefill_q: deque = deque()  # requests in their prefill phase, in admission order (device thread)
        self._since_prefill = self.decode_between  # decode passes since the last prefill pass
        self._recent: deque = deque(maxlen=32)  # the last requests that ended: how their prompts came in
        self._release_clock = 0
        # ``passes`` / ``step_s``: decode passes and the seconds in them; ``prompt_tokens_fed``: prompt tokens that
        # went through step; ``prefill_passes`` / ``prefill_tokens`` / ``prefill_s``: the same for prefill passes;
        # ``first_tokens`` / ``admit_to_first_s_sum`` / ``_max``: requests that got a first token, and their time
        # from admission (row bound) to it; ``reset_s``: seconds in ``reset_row`` (resets and rewinds; they are
        # part of ``loop_s`` too, as before)
        self._stats = {
            "passes": 0, "rows_served": 0, "prompt_tokens_fed": 0, "generated": 0, "reused_tokens": 0, "resets": 0,
            "submitted": 0, "done": 0, "cancelled": 0, "refused": 0, "step_s": 0.0, "loop_s": 0.0, "rewinds": 0,
            "prefill_passes": 0, "prefill_tokens": 0, "prefill_s": 0.0, "prefilled_requests": 0, "reset_s": 0.0,
            "first_tokens": 0, "admit_to_first_s_sum": 0.0, "admit_to_first_s_max": 0.0,
        }  # fmt: skip

    # ---- any thread --------------------------------------------------------------------------------------------
    def start(self) -> "DecodeLoop":
        assert self._thread is None
        self._running = True
        self._thread = threading.Thread(target=self._run, name="device-owner", daemon=True)
        self._thread.start()
        return self

    def run_here(self) -> None:
        """The loop in the CALLING thread instead of a thread of its own (``start``): build the model, serve, close
        the model; returns after ``request_stop()`` (or when the model failed: ``error``). For a process that owns
        a device: the thread that opens the device must be the one in which the process later exits, because the
        runtime releases the chips' locks at exit in the exiting thread (a device opened by a side thread aborts
        there: "pthread_mutex_unlock failed() for mutex CHIP_IN_USE_n_PCIe errno: 1", serve_dev_L6 2026-11-23)."""
        assert self._thread is None
        self._thread = threading.current_thread()
        with self._cv:
            if self._stop_asked:  # asked to stop before anything was built: build nothing
                self.error = "stopped before the model was built"
                self.ready.set()
                return
            self._running = True
        self._run()

    def request_stop(self) -> None:
        """Ask the loop to end, without waiting for it (any thread but a signal handler: it takes a lock)."""
        with self._cv:
            self._stop_asked = True
            self._running = False
            self._cv.notify_all()

    def stop(self, timeout: Optional[float] = None) -> bool:
        """Ask the device thread to end and wait for it: it finishes the pass it is in (or the factory, when the
        model is still being built), ends the requests, closes the model (``model.close()`` when it has one) and
        returns. ``timeout`` None waits as long as that takes: a process must not exit while the thread is inside
        the device. Returns True when the thread has ended."""
        self.request_stop()
        if self._thread is None:
            return True
        if self._thread is threading.current_thread():  # run_here's own thread: it has returned from the loop
            return True
        t0 = time.perf_counter()
        while self._thread.is_alive():
            left = None if timeout is None else timeout - (time.perf_counter() - t0)
            if left is not None and left <= 0:
                return False
            self._thread.join(30.0 if left is None else min(30.0, left))
            if self._thread.is_alive():
                log.warning("decode loop: waiting for the device thread to end (%.0f s)", time.perf_counter() - t0)
        return True

    def check(self, n_prompt: int, max_new: int) -> None:
        """Raise PromptTooLong for a request the rows cannot hold. Needs the model (``ready``)."""
        assert self.max_positions is not None, "the model is not built yet"
        if n_prompt < 1:
            raise PromptTooLong("the prompt is empty")
        if max_new < 1:
            raise PromptTooLong(f"max_tokens must be at least 1, got {max_new}")
        if n_prompt + max_new > self.max_positions:
            raise PromptTooLong(
                f"prompt ({n_prompt} tokens) + max_tokens ({max_new}) = {n_prompt + max_new} exceeds the "
                f"{self.max_positions} positions a row holds"
            )

    def submit(self, req: DecodeRequest) -> None:
        """Queue a request. A request the rows cannot hold is refused here (PromptTooLong); nothing is emitted."""
        try:
            self.check(req.n, req.max_new)
        except PromptTooLong:
            with self._cv:
                self._stats["refused"] += 1
            raise
        with self._cv:
            if not self._running or self.error:
                raise RuntimeError(f"the decode loop is not running ({self.error or 'stopped'})")
            self._stats["submitted"] += 1
            self._waiting.append(req)
            self._cv.notify_all()

    def cancel(self, req: DecodeRequest) -> None:
        """The request ends before the next pass (its row is released; nothing more is emitted but the finish)."""
        with self._cv:
            req.cancelled = True
            self._cv.notify_all()

    def stats(self) -> dict:
        with self._cv:
            s = dict(self._stats)
            s["waiting"] = len(self._waiting)
            s["rows_bound"] = sum(1 for r in self._rows if r.req is not None)
            s["recent_requests"] = list(self._recent)
        s["rows_prefilling"] = len(self._prefill_q)
        s["rows"], s["max_positions"], s["error"] = self.rows, self.max_positions, self.error
        s["prefill"] = (
            {"chunk": self._pf_stride, "grid": self._pf_grid, "min_tokens": self.prefill_min_tokens,
             "decode_between": self.decode_between}
            if self._prefill else None
        )  # fmt: skip
        return s

    # ---- device thread -----------------------------------------------------------------------------------------
    def _finish(self, req: DecodeRequest, reason: str) -> None:
        req.finish = reason
        req.t_done = time.perf_counter()
        if req.pf_pos is not None:  # ended in its prefill phase: the row holds what the completed passes wrote
            self._prefill_q.remove(req)
            req.pf_pos = None
        if req.row is not None:
            row = self._rows[req.row]
            row.req = None
            self._release_clock += 1
            row.released = self._release_clock
        self._stats["cancelled" if reason == "cancelled" else "done"] += 1
        if req.row is not None:
            recent = {
                "rid": req.rid, "prompt_tokens": req.n, "reused_tokens": req.reused,
                "prefill_tokens": req.prefill_tokens, "prefill_passes": req.prefill_passes,
                "step_tokens": req.step_tokens, "generated": req.generated, "finish": reason,
                "admit_to_first_s": None if req.t_first is None else req.t_first - req.t_bound,
            }  # fmt: skip
            with self._cv:
                self._recent.append(recent)
        self._emit(req, None, reason)
        if self.on_done is not None:
            try:
                self.on_done(req.record())
            except Exception:  # a broken log must not stop the device thread
                pass

    @staticmethod
    def _emit(req: DecodeRequest, token, finish) -> None:
        try:
            req.emit(token, finish)
        except Exception:  # the receiver is gone (its event loop closed): the request ends at the next pass
            req.cancelled = True

    def _pick_row(self, req: DecodeRequest):
        """(row index, tokens of the prompt it already holds) among the free rows, or (None, 0)."""
        free = [i for i, r in enumerate(self._rows) if r.req is None]
        if not free:
            return None, 0
        if self.prefix_reuse and self._prefill:
            # by the tokens the row would keep under the plan the request gets on it (after the rounding to the
            # grid when it would be prefilled); fewer than prefill_min_tokens kept tokens do not decide the row;
            # on a tie the row released longest ago (a row that never held anything is the oldest)
            best, best_key, best_len = None, None, 0
            for i in free:
                row = self._rows[i]
                k = _common_prefix(row.kept, req.ids, req.n - 1)
                prefill, keep = self._plan(req.n, k)
                if not prefill and keep < self.prefill_min_tokens:
                    keep = 0
                key = (-keep, row.released)
                if best_key is None or key < best_key:
                    best, best_key, best_len = i, key, k
            return best, best_len
        if self.prefix_reuse:
            best, best_len = None, 0
            for i in free:
                kept = self._rows[i].kept
                k = len(kept)
                if self._rewind:
                    # the model can cut a row back: what counts is the common beginning, whatever follows it in
                    # the row (at most n - 1: the last prompt token must run, its output is the first new token)
                    k = _common_prefix(kept, req.ids, req.n - 1)
                    if k > best_len:
                        best, best_len = i, k
                # without a rewind the row's tokens must all be a beginning of the prompt, and a proper one
                elif best_len < k < req.n and req.ids[:k] == kept:
                    best, best_len = i, k
            if best is not None:
                return best, best_len
        return min(free, key=lambda i: self._rows[i].released), 0

    def _admit(self) -> None:
        while True:
            with self._cv:
                if not self._waiting:
                    return
                req = self._waiting[0]
                if req.cancelled:
                    self._waiting.popleft()
                else:
                    index, reuse = self._pick_row(req)
                    if index is None:
                        return
                    self._waiting.popleft()
            if req.cancelled:
                self._finish(req, "cancelled")
                continue
            row = self._rows[index]
            # with prefill the row keeps the common prefix up to the grid (what it holds beyond is written again)
            prefill, reuse = self._plan(req.n, reuse)
            self._cut(index, reuse)
            row.req = req
            req.row, req.reused, req.fed = index, reuse, reuse
            req.t_bound = time.perf_counter()
            self._stats["reused_tokens"] += reuse
            if prefill:
                req.pf_pos = reuse
                self._prefill_q.append(req)
                self._stats["prefilled_requests"] += 1

    def _plan(self, n: int, k: int):
        """How a prompt of ``n`` tokens comes in on a row that shares its first ``k`` (at most n - 1) with it:
        (True, start) = prefill passes over [start, n - 1) with start = k rounded down to the grid, when there is
        at least one pass and each replaces at least ``prefill_min_tokens`` steps; else (False, k) = steps from k.
        The second value is what the row keeps."""
        if not self._prefill:
            return False, k
        start = k // self._pf_grid * self._pf_grid
        passes = -(-(n - 1 - start) // self._pf_stride)
        if passes >= 1 and n - 1 - k >= self.prefill_min_tokens * passes:
            return True, start
        return False, k

    def _cut(self, index: int, keep: int) -> None:
        """The row keeps its first ``keep`` tokens (it holds at least that many): 0 is a reset, also of a row that
        is empty; a row that holds exactly ``keep`` > 0 tokens is left alone."""
        row = self._rows[index]
        t0 = time.perf_counter()
        if keep == 0:
            self.model.reset_row(index)
            row.kept, row.position = [], 0
            self._stats["resets"] += 1
        elif keep < len(row.kept):
            self.model.reset_row(index, keep=keep)
            del row.kept[keep:]
            row.position = keep
            self._stats["rewinds"] += 1
        self._stats["reset_s"] += time.perf_counter() - t0

    def _prefill_pass(self, req: DecodeRequest) -> float:
        """One prefill pass of the request at the head of the prefill queue. The passes stop at the prompt's last
        token, which runs as a step (its output is the first generated token). Returns the seconds the model's
        ``prefill`` took."""
        row = self._rows[req.row]
        start = req.pf_pos
        end = min(req.n - 1, start + self._pf_stride)
        assert row.position == start and len(row.kept) == start, (row.position, len(row.kept), start)
        t0 = time.perf_counter()
        self.model.prefill(req.row, req.ids, start, end)
        spent = time.perf_counter() - t0
        row.kept.extend(req.ids[start:end])
        row.position = end
        req.pf_pos = req.fed = end
        req.prefill_passes += 1
        req.prefill_tokens += end - start
        self._stats["prefill_passes"] += 1
        self._stats["prefill_tokens"] += end - start
        self._stats["prefill_s"] += spent
        self._since_prefill = 0
        if end == req.n - 1:  # all but the last token is in: the request leaves the prefill phase
            self._prefill_q.popleft()
            req.pf_pos = None
        return spent

    def _run(self) -> None:
        try:
            self.model = self._factory()
            self.rows, self.max_positions = int(self.model.rows), int(self.model.max_positions)
            self._rewind = bool(getattr(self.model, "supports_rewind", False))
            if getattr(self.model, "supports_prefill", False):
                if not self._rewind:
                    log.warning("decode loop: the model has a prefill but no rewind: prompts are fed by steps")
                else:
                    grid, chunk = int(self.model.prefill_grid), int(self.model.prefill_chunk)
                    # every pass but the last takes ``stride`` tokens, so that the next one starts on the grid
                    assert 1 <= grid <= chunk, f"prefill_grid {grid} / prefill_chunk {chunk}: a pass cannot reach the next grid point"  # fmt: skip
                    self._prefill, self._pf_grid, self._pf_stride = True, grid, chunk // grid * grid
            self._rows = [_Row() for _ in range(self.rows)]
        except BaseException as e:  # the factory failed: nothing can be served
            self.error = f"model factory: {type(e).__name__}: {e}"
            log.error("decode loop: %s\n%s", self.error, traceback.format_exc())
            if self.model is not None:  # built, then refused (its prefill sizes): it is still this thread's to close
                self._close()
            self.ready.set()
            return
        self.ready.set()
        try:
            self._serve()
            self._abandon("error: the server stopped")
        except BaseException as e:  # the model failed in a pass: no further pass is tried
            self.error = f"{type(e).__name__}: {e}"
            log.error("decode loop: the device thread ends: %s\n%s", self.error, traceback.format_exc())
            self._abandon(f"error: {self.error}")
        finally:
            self._close()

    def _close(self) -> None:
        """The model is closed by the thread that built it, once, whatever ended the loop."""
        close = getattr(self.model, "close", None)
        if callable(close):
            try:
                close()
                self.closed = True
                log.info("decode loop: the model is closed")
            except BaseException as e:
                log.error("decode loop: model.close() failed: %s: %s\n%s", type(e).__name__, e, traceback.format_exc())

    def _abandon(self, reason: str) -> None:
        """End every request in flight or waiting (the thread is about to end)."""
        with self._cv:
            self._running = False
            waiting, self._waiting = list(self._waiting), deque()
        for req in [r.req for r in self._rows if r.req is not None] + waiting:
            self._finish(req, reason)

    def _serve(self) -> None:
        rows = self._rows
        while True:
            t_loop = time.perf_counter()
            for row in rows:  # cancelled requests give their rows back first
                if row.req is not None and row.req.cancelled:
                    self._finish(row.req, "cancelled")
            self._admit()
            tokens, positions = [None] * self.rows, [None] * self.rows
            active = []  # the rows with decode work: bound, and not in a prefill phase
            for i, row in enumerate(rows):
                req = row.req
                if req is None or req.pf_pos is not None:
                    continue
                tokens[i] = req.ids[req.fed] if req.fed < req.n else req.last
                positions[i] = row.position
                active.append(i)
            if self._prefill_q and (not active or self._since_prefill >= self.decode_between):
                # a prefill pass: the request that queued first; no row decodes meanwhile
                spent = self._prefill_pass(self._prefill_q[0])
                self._stats["loop_s"] += time.perf_counter() - t_loop - spent
                with self._cv:
                    if not self._running:
                        return
                continue
            if not active:
                with self._cv:
                    if not self._running:
                        return
                    if not self._waiting:
                        self._cv.wait(timeout=1.0)
                    if not self._running:
                        return
                continue
            t0 = time.perf_counter()
            out = self.model.step(tokens, positions)
            t1 = time.perf_counter()
            assert len(out) == self.rows, f"step returned {len(out)} entries for {self.rows} rows"
            self._since_prefill += 1
            self._stats["passes"] += 1
            self._stats["rows_served"] += len(active)
            self._stats["step_s"] += t1 - t0
            for i in active:
                row = rows[i]
                req = row.req
                row.kept.append(tokens[i])
                row.position += 1
                req.passes += 1
                if req.fed < req.n:
                    req.fed += 1
                    req.step_tokens += 1
                    self._stats["prompt_tokens_fed"] += 1
                    if req.fed < req.n:
                        continue  # the output of a prompt token before the last one is not a generated token
                token = int(out[i])
                req.generated += 1
                self._stats["generated"] += 1
                if req.t_first is None:
                    req.t_first = t1
                    self._stats["first_tokens"] += 1
                    self._stats["admit_to_first_s_sum"] += t1 - req.t_bound
                    self._stats["admit_to_first_s_max"] = max(self._stats["admit_to_first_s_max"], t1 - req.t_bound)
                if not req.ignore_eos and (token in self.eos_ids or token in req.stop_ids):
                    self._finish(req, "stop")
                    continue
                self._emit(req, token, None)
                if req.generated >= req.max_new:
                    self._finish(req, "length")
                else:
                    req.last = token
            self._stats["loop_s"] += time.perf_counter() - t_loop - (t1 - t0)
            with self._cv:
                if not self._running:
                    return
