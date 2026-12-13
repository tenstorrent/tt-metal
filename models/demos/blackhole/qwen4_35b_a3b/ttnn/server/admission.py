# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Evict-then-WAIT admission of the paged server (ADM-2; pure Python, no ttnn / vllm import): the model-side gate of ``b5-model/p3/ADMISSION_HOOK_DESIGN.md`` section 6.

The plugin scheduler asks ``admit`` for every waiting request on every pass; the answer is ADMIT (a HOLD exists) or WAIT (nothing exists, nothing was evicted).  A hold is a lane of one DP pair + the pages the request needs
(prompt + min(max_tokens, room) + the MTP rows) + its resident prefix chain kept alive.  It is ACCOUNTING plus pins, not mapped pages: the lane / slot is only known when ``prefill_forward`` arrives, so

    lane   : counted per pair (free lanes = lanes without a live request - holds); the adapter relabels the request's slot onto a lane of ``hold.pair`` at bind (``Qwen4MTPForCausalLM._route``)
    pages  : ``hold.pages`` fresh pages are PROMISED out of (free + evictable) of the pair; the bind's ``reserve_shared`` evicts leaf-first as it needs them, so a promise can always be kept (nobody else allocates:
             decode never grows a lane, and every prefill goes through a hold)
    prefix : the resident hit chain gets an extra reference (``SharedPairPool.pin``) and its record is pinned, so what the scheduler was told it would skip is still there at the bind

WAIT evicts nothing (eviction is all-or-nothing: only a request that is admitted evicts, at its bind).  Per-pair FIFO: inside one scheduler pass a request that waits blocks its candidate pairs for the requests behind it
(a request with a resident prefix is a candidate of its holder pair only: running it cold elsewhere would lose the hit the scheduler counted, so it waits unless ``wait_budget`` seconds have passed).
``admit`` is idempotent per request id (a request can be asked many times and never scheduled); ``release`` is idempotent (finish, abort, preempt, a failed prefill); an unbound hold expires after ``ttl`` seconds (leak guard).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import NamedTuple

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import pages_needed
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.routing import pick_pair

log = logging.getLogger("vllm.qwen4.admission")
ADMIT, WAIT = "ADMIT", "WAIT"
ENV = "QWEN4_ADMISSION"  # 1: the model gates admission (capability ``gates_admission``; needs QWEN4_PREFIX_CACHE=1); default 0 = the PoolFull refusal as before, bit for bit
WAIT_ENV = "QWEN4_ADMISSION_WAIT_S"  # seconds a request with a resident prefix waits for its holder pair before it may run cold on the other one; unset = for ever
WAIT_TOK_ENV = "QWEN4_ADMISSION_WAIT_S_PER_TOKEN"  # per-request wait budget = this x the resident hit's tokens (ski rental: never wait longer than re-prefilling the hit would take; ~0.00028 s/token measured); unset = off
BALANCE_ENV = "QWEN4_ADMISSION_BALANCE"  # 1: requests with no resident hit rotate over the pairs that tie on idle lanes (default: always the first = pair 0, so idle-time arrivals pile their prefix chains on one pair)
TTL_ENV = "QWEN4_ADMISSION_TTL_S"  # seconds an unbound hold lives (leak guard)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def from_env() -> dict:
    return dict(
        wait_budget=float(os.environ[WAIT_ENV]) if os.environ.get(WAIT_ENV) else None,
        ttl=float(os.environ.get(TTL_ENV, "600")),
        wait_per_token=float(os.environ[WAIT_TOK_ENV]) if os.environ.get(WAIT_TOK_ENV) else None,
        balance=os.environ.get(BALANCE_ENV, "0") == "1",
    )


def check_pool_holds_a_request(kv, context: int) -> None:
    """Boot check (gate on): a pair's pool must hold ONE request of max_model_len, else a valid request could never be admitted and would wait for ever (``admit`` raises for it)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import EXTRA

    need = pages_needed(min(int(context) + EXTRA, kv.ctx))
    have = min(p.n_pages - p.reserved for p in kv.pools)
    if need > have:
        raise ValueError(
            f"{ENV}=1: a pair's pool has {have} data pages, one request of max_model_len {context} needs {need} (raise QWEN4_PAGED_KV_PAGES)"
        )


class Admission(NamedTuple):
    verdict: str
    pair: int | None
    hit_tokens: int
    reason: str


@dataclass
class Hold:
    rid: str
    pair: int
    tokens: int  # prompt + decode budget: what ``PagedKV.reserve`` is asked for (it adds the MTP rows)
    pages: int  # fresh pages promised (the pinned hit chain is not among them)
    pin: object  # ``prefix_cache.Pin`` of the resident chain (None: nothing resident)
    t_hold: float
    ids: object = None  # D-628: the request's full prompt (``admit``'s ``tokens``, a reference): a chunked prefill is given one chunk of it per call
    taken: bool = False  # ``take``: the bind is under way (counted until ``release``, never expired)


class AdmissionGate:
    def __init__(
        self,
        cache,
        context: int,
        bound_lanes,
        clock=time.monotonic,
        wait_budget: float | None = None,
        ttl: float = 600.0,
        wait_per_token: float | None = None,
        balance: bool = False,
    ):
        """``cache`` = ``PrefixCache`` (its ``kv`` is the model's ``PagedKV``); ``bound_lanes()`` -> the lanes with a live request or a prefill under way (the adapter: lanes with pages mapped); ``wait_budget`` None = a request with a resident prefix waits for its holder pair."""
        self.cache, self.kv, self.context = cache, cache.kv, int(context)
        self.bound_lanes, self.clock, self.wait_budget, self.ttl = bound_lanes, clock, wait_budget, float(ttl)
        self.wait_per_token, self.balance, self._rr = wait_per_token, balance, 0
        self.holds: dict[str, Hold] = {}
        self.first_ask: dict[str, float] = {}
        self.blocked: set[int] = set()
        self.S = dict(admitted=0, waited=0, would_refuse=0, released=0, expired=0, bound=0)
        self._asked_wait: set[str] = set()
        self._why: dict[
            str, dict
        ] = (
            {}
        )  # rid -> {"last": (t, reason), reason: seconds}: where a waiting request's time went (logged at the admit)
        self._lock = (
            threading.RLock()
        )  # the scheduler and the model's prefill share a process: one call at a time (lock order: this, ``PagedKV._lock``, the pool's)

    # ------------------------------------------------------------------------------------------------------------------ accounting
    def _holds_in(self, pair: int) -> list:
        return [x for x in self.holds.values() if x.pair == pair]

    def _promised(self) -> list[int]:
        return [sum(x.pages for x in self._holds_in(p)) for p in range(self.kv.pairs)]

    def _lanes_free(self) -> list[int]:
        h, bound = self.kv.h, set(self.bound_lanes())
        return [h - sum(1 for l in bound if l // h == p) - len(self._holds_in(p)) for p in range(self.kv.pairs)]

    def _need(self, n: int, max_tokens) -> tuple[int, int, str | None]:
        """(rows the lane reserves, pages it needs, why it can never run or None)"""
        room = self.context - n
        if n < 1 or room < 1:
            return 0, 0, f"a prompt of {n} tokens cannot be admitted (max_model_len {self.context})"
        tok = n + min(room, room if max_tokens is None else int(max_tokens))
        need = pages_needed(min(tok + self._extra(), self.kv.ctx))
        if need > min(p.n_pages - p.reserved for p in self.kv.pools):
            return tok, need, f"{need} pages can never fit a pair's pool (waiting would be for ever)"
        return tok, need, None

    def inadmissible(self, n: int, max_tokens) -> str | None:
        """Static impossibility (pure; the plugin's ``validate_request`` refuses it at the API): why a request of ``n`` prompt tokens can never be admitted, else None."""
        return self._need(n, max_tokens)[2]

    # ------------------------------------------------------------------------------------------------------------------ the scheduler's calls
    def begin_pass(self) -> None:
        """Once per ``TTScheduler.schedule()``, before any ``admit`` of that pass: the per-pair FIFO state starts over; unbound holds past their ttl are given back."""
        with self._lock:
            self.blocked = set()
            now = self.clock()
            for rid in [r for r, x in self.holds.items() if not x.taken and now - x.t_hold > self.ttl]:
                log.error(
                    "admission hold %s expired after %.0f s without a prefill (leak guard)",
                    rid,
                    now - self.holds[rid].t_hold,
                )
                self.S["expired"] += 1
                self.release(rid)

    def admit(self, rid: str, tokens, max_tokens, mm_items=()) -> Admission:
        with self._lock:
            if rid in self.holds:
                x = self.holds[rid]
                return Admission(ADMIT, x.pair, 0 if x.pin is None else x.pin.resume, "held")
            tok, need, why = self._need(len(tokens), max_tokens)
            if why:
                raise ValueError(f"request {rid}: {why}: validate before the gate")
            now = self.clock()
            self.first_ask.setdefault(rid, now)
            info = self.cache.route_info(tokens, None, tok, self._promised())
            resume = [0 if mm_items else r for r, _ in info]
            free_lanes = self._lanes_free()
            best = max(resume)
            waited = now - self.first_ask[rid]
            starved = (self.wait_budget is not None and waited > self.wait_budget) or (
                self.wait_per_token is not None and best > 0 and waited > self.wait_per_token * best
            )
            cands = [p for p in range(len(info)) if best == 0 or resume[p] == best or starved]
            if all(p in self.blocked for p in cands):
                return self._wait(rid, cands, "order")
            usable = [
                p in cands and p not in self.blocked and info[p][1] and free_lanes[p] > 0 for p in range(len(info))
            ]
            mx = max(free_lanes)
            tied = [p for p in range(len(info)) if free_lanes[p] == mx]
            prefer = tied[self._rr % len(tied)] if self.balance else tied[0]
            pair = pick_pair(resume, usable, prefer)
            if pair is None:
                return self._wait(rid, cands, "lanes" if all(free_lanes[p] <= 0 for p in cands) else "pages")
            pin = self.cache.pin(pair, tokens) if resume[pair] else None
            if pin is None:
                self._rr += 1  # a cold placement: the next tie goes to the other pair
            fresh = need - (0 if pin is None else len(pin.pages))
            self.holds[rid] = Hold(rid, pair, tok, fresh, pin, now, ids=tokens)
            self.S["admitted"] += 1
            log.info(
                "[qwen4] admit rid=%s pair=%d hit=%d fresh_pages=%d wait_s=%.2f%s",
                rid,
                pair,
                resume[pair],
                fresh,
                now - self.first_ask.pop(rid),
                self._why_str(rid, now),
            )
            self._asked_wait.discard(rid)
            return Admission(ADMIT, pair, resume[pair], "ok")

    def release(self, rid: str) -> None:
        """Finish, abort, preemption, reset, a failed prefill, the end of a bind: the hold (if any) gives back its pin and its promise.  Unknown id: nothing."""
        with self._lock:
            self.first_ask.pop(rid, None)
            self._asked_wait.discard(rid)
            self._why.pop(rid, None)
            x = self.holds.pop(rid, None)
            if x is not None:
                if x.pin is not None:
                    # idempotent: ``begin(pin=)`` gave it back already when the bind got that far
                    self.cache.unpin(x.pin)
                self.S["released"] += 1

    def take(self, rid: str) -> Hold | None:
        """The bind: ``prefill_forward`` consumes the hold.  It stays counted (lane, pages, pin) until the caller's ``release``, which comes once the lane's own pages are mapped (``PrefixCache.begin(..., pin=hold.pin)``
        has then given the pin back): the books are never short by the request, and double only for the length of the bind (the safe side).
        """
        with self._lock:
            x = self.holds.get(rid)
            if x is not None and not x.taken:
                x.taken = True
                self.S["bound"] += 1
            return x

    # ------------------------------------------------------------------------------------------------------------------ helpers
    @staticmethod
    def _extra() -> int:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import EXTRA

        return EXTRA

    def _why_str(self, rid: str, now: float) -> str:
        """`` why=lanes:8.2,order:2.1`` (seconds the request's WAITs were answered with each reason; the first-to-last-ask span only), or ''."""
        w = self._why.pop(rid, None)
        if not w:
            return ""
        t0, r0 = w.pop("last")
        w[r0] = w.get(r0, 0.0) + now - t0
        return " why=" + ",".join(f"{r}:{v:.1f}" for r, v in sorted(w.items(), key=lambda kv: -kv[1]))

    def _wait(self, rid: str, cands, reason: str) -> Admission:
        self.blocked.update(cands)  # nobody behind this request overtakes it on its pairs within this pass
        now = self.clock()
        w = self._why.setdefault(rid, {})
        if "last" in w:
            t0, r0 = w["last"]
            w[r0] = w.get(r0, 0.0) + now - t0
        w["last"] = (now, reason)
        if rid not in self._asked_wait:
            self._asked_wait.add(rid)
            self.S["would_refuse"] += 1  # b7's class: requests whose FIRST answer was WAIT
        self.S["waited"] += 1
        return Admission(WAIT, None, 0, reason)

    def check(self) -> None:
        """Books from scratch (tests): every hold has its lane and pages counted, its pin is live, promises never exceed what the pair can give."""
        with self._lock:
            h = self.kv.h
            for p in range(self.kv.pairs):
                held = [
                    x for x in self._holds_in(p) if not x.taken
                ]  # a taken hold is mid-bind: counted twice on purpose
                assert (
                    len(held) + sum(1 for l in self.bound_lanes() if l // h == p) <= h
                ), "more lanes held than the pair has"
                pool = self.kv.pools[p]
                assert (
                    sum(x.pages for x in held) <= len(pool.free) + pool.evictable()
                ), "promised pages exceed free + evictable"
            for x in self.holds.values():
                if x.pin is not None and x.pin.live:
                    assert all(self.kv.pools[x.pair].pins[pg] > 0 for pg in x.pin.pages), "a held chain lost its pin"
