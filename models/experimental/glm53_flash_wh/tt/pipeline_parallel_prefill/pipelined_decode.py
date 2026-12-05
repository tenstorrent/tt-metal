# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pipelined multi-user traced decode: N sequences in flight through the eight pipeline stages at once.

With one sequence the pipeline is idle 7/8 of the time: a step crosses stage 0, then 1, ... 7, and the next step
cannot start before the host has the logits. Here every user gets its own caches and its own captured trace per
stage, and the users share everything else of ``traced_decode.TracedDecoder`` (the stage-to-stage D2D sockets, the
stages' receive buffers, ``DecodeInfo`` and the last stage's D2H socket). Each stage's command queue is in order and
the sockets are FIFOs, so user ``u``'s step reaches stage ``s`` right after user ``u - 1``'s, and while stage ``s``
runs user ``u`` stage ``s - 1`` already runs user ``u + 1``. The host keeps the pipe full round-robin: it reads the
oldest user's logits off the D2H socket, picks its next token and immediately enqueues that user's next step.

The one host-written buffer (stage 0's step packet) is per user: a later user's packet copy may be dispatched
while an earlier user's stage-0 trace still reads (and finally forwards) its own packet.

Dense form only (every user below ``sparse_from``, position 2,051): crossing into the sparse DSA form would need
every user's traces re-captured at the same step.

Only stock ttnn calls: the per-stage step is ``TracedDecoder``'s; this file adds trace bookkeeping and the host
schedule.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Callable, Optional

import torch

import ttnn

from .common import PACKET_WIDTH, DecodeInfo, sparse_from
from . import model as _pp
from .model import SEQ_ALIGN, pad_rows
from .traced_decode import TracedDecoder, _l1_zeros


class PipelinedDecoder:
    """``generate(n_steps, first_tokens)`` for ``len(sessions)`` prefilled sessions decoding concurrently."""

    def __init__(self, model, sessions: list, max_seq: int):
        assert len(sessions) >= 1
        self.model = model
        self.n = len(sessions)
        self.kpool = model.cfg.index_kpool
        self.sparse_from = sparse_from(model.cfg)
        max_seq = pad_rows(max_seq, SEQ_ALIGN)  # the MLA pool columns must stay tile-aligned
        assert max_seq <= self.sparse_from + SEQ_ALIGN, "pipelined decode is dense-form only"
        # user 0's TracedDecoder owns the sockets, receive buffers and DecodeInfo of every stage
        self.base = TracedDecoder(model, sessions[0], max_seq, host_input="copy")
        self.max_seq = self.base.max_seq
        self.stages = self.base.stages
        self.sessions = sessions
        # per-user caches (user 0's are the base decoder's) -- all allocated before any trace is captured
        self.caches = [[st.caches for st in self.stages]]
        for sess in sessions[1:]:
            assert sess.pos < self.max_seq, f"session holds {sess.pos} >= max_seq {self.max_seq}"
            self.caches.append(
                [
                    [layer.decode_cache(state, self.max_seq) for layer, state in zip(st.stage.layers, states)]
                    for st, states in zip(self.stages, sess.states)
                ]
            )
            sess.states = None
        # stage 0's packet buffer, one per user (host-written, see the module docstring)
        first = self.stages[0]
        self.pkts = [first.pkt] + [_l1_zeros(first.ctx, (1, 1, 1, PACKET_WIDTH), ttnn.int32) for _ in range(1, self.n)]
        self.trace_ids: list[list[Optional[int]]] = [[None] * len(self.stages) for _ in range(self.n)]
        self.captured = False
        self.last_tokens: list = []

    # ---- per-user plumbing -----------------------------------------------------------------------------------
    def _bind(self, u: int) -> None:
        for st, caches in zip(self.stages, self.caches[u]):
            st.caches = caches
        self.stages[0].pkt = self.pkts[u]

    def _write_packet(self, u: int, token: int) -> None:
        pkt = DecodeInfo.packet(token, self.sessions[u].pos, self.kpool)
        first = self.stages[0]
        host = ttnn.from_torch(pkt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=first.ctx.replicate())
        ttnn.copy_host_to_device_tensor(host, self.pkts[u])

    def _advance(self, u: int, token: int) -> None:
        sess = self.sessions[u]
        assert sess.pos < self.sparse_from, f"user {u} reached the sparse DSA form (pos {sess.pos})"
        assert sess.pos < self.max_seq
        sess.pos += 1
        sess.tokens.append(int(token))

    def _capture(self, first_tokens: list) -> torch.Tensor:
        """User 0's first step runs eagerly (compiling every program), then every user's step is captured on every
        stage. -> user 0's logits."""
        for st in self.stages:
            st.release()
            st.set_form(False)
        self._bind(0)
        self._write_packet(0, first_tokens[0])
        for st in self.stages:
            st.run_eager()
        logits0 = self.stages[-1].read_logits()
        self._advance(0, first_tokens[0])
        for u in range(self.n):
            self._bind(u)
            for s, st in enumerate(self.stages):
                st.capture()
                self.trace_ids[u][s], st.trace_id = st.trace_id, None
        self._bind(0)
        self.captured = True
        return logits0

    def _issue(self, u: int, token: int) -> None:
        """Enqueue user ``u``'s next step (non-blocking); its logits come out of ``_collect`` in issue order."""
        self._write_packet(u, token)
        for st, tid in zip(self.stages, self.trace_ids[u]):
            ttnn.execute_trace(st.ctx.device, tid, cq_id=0, blocking=False)
        self._advance(u, token)

    def _collect(self) -> torch.Tensor:
        return self.stages[-1].read_logits()

    # ---- host schedule ---------------------------------------------------------------------------------------
    def generate(
        self,
        n_steps: int,
        first_tokens: Optional[list] = None,
        on_token: Optional[Callable[[int, int], None]] = None,
    ) -> list:
        """Decode ``n_steps`` tokens for every user, each step fed the user's previous greedy token. The first call
        needs ``first_tokens`` (the token each user's prefill produced); later calls continue from
        ``self.last_tokens``. -> per-user list of the ids generated by this call. ``on_token(u, i)`` fires as user
        ``u``'s ``i``-th token of this call arrives (timing hooks)."""
        out = [[] for _ in range(self.n)]
        if n_steps <= 0:
            return out
        pending = deque()
        if not self.captured:
            assert first_tokens is not None and len(first_tokens) == self.n
            self.last_tokens = [int(t) for t in first_tokens]
            logits0 = self._capture(self.last_tokens)
            self.last_tokens[0] = int(logits0.argmax())
            out[0].append(self.last_tokens[0])
            if on_token:
                on_token(0, 0)
            order = list(range(1, self.n)) + ([0] if n_steps > 1 else [])
        else:
            order = list(range(self.n))
        for u in order:
            self._issue(u, self.last_tokens[u])
            pending.append(u)
        while pending:
            u = pending.popleft()
            nxt = int(self._collect().argmax())
            self.last_tokens[u] = nxt
            out[u].append(nxt)
            if on_token:
                on_token(u, len(out[u]) - 1)
            if len(out[u]) < n_steps:
                self._issue(u, nxt)
                pending.append(u)
        return out

    def release(self) -> None:
        for u in range(self.n):
            for s, st in enumerate(self.stages):
                if self.trace_ids[u][s] is not None:
                    ttnn.release_trace(st.ctx.device, self.trace_ids[u][s])
                    self.trace_ids[u][s] = None
        self.captured = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


SHORT_PROMPT_ROWS = 512


def prefill_users(model, prompts: list, sessions: list, chunk: int = 0, on_done: Optional[Callable] = None) -> list:
    """Prefill several sequences through the pipeline at once: user ``u + 1``'s chunks enter stage 0 as soon as
    user ``u``'s leave it, so the eight stages work on different users instead of one prompt crossing them alone.
    Same per-stage step as ``GLMPipelinePrefill.prefill`` (``_stage_step`` with the D2D hand-off), one worker thread
    per stage, the chunks of every user in one FIFO. ``chunk`` 0: one chunk per prompt up to 2048 rows (the users
    already fill the stages). -> per-user last-token logits; ``on_done(u)`` fires when user ``u``'s logits are on
    the host."""
    assert model.mtp is None, "prefill_users: build the model with mtp=False"
    n_stages = len(model.stages)
    jobs = []  # (user, start, rows, n_valid, offset into ids, want_logits)
    for u, (ids, sess) in enumerate(zip(prompts, sessions)):
        n = len(ids)
        c = chunk or min(2048, pad_rows(n, SEQ_ALIGN))
        chunks = model._chunks(n, c, sess.pos)
        for i, (start, rows, nv) in enumerate(chunks):
            jobs.append((u, start, rows, nv, start - sess.pos, i == len(chunks) - 1))
    # many short prompts: the dense MoE with the D2D hand-off pipelines better than the grouped MoE (whose mid-chunk
    # host routing read forces the host hand-off once several chunks are in flight): ISL128 c8 TTFT 3.2 -> 2.4 s
    from . import ffn as _ffn

    saved_moe = _ffn.PREFILL_MOE
    if saved_moe == "grouped" and len(jobs) > 1 and max(j[2] for j in jobs) <= SHORT_PROMPT_ROWS:
        _ffn.PREFILL_MOE = "dense"
    try:
        return _prefill_jobs(model, prompts, sessions, jobs, on_done)
    finally:
        _ffn.PREFILL_MOE = saved_moe


def _prefill_jobs(model, prompts, sessions, jobs, on_done):
    n_stages = len(model.stages)
    links = model.links if _pp._d2d_prefill(len(jobs)) else None
    tensors = [torch.as_tensor(ids).reshape(-1) for ids in prompts]
    queues = [queue.Queue() for _ in range(n_stages + 1)]
    errors = []

    def worker(s):
        try:
            for u, start, rows, nv, _, want in jobs:
                item = queues[s].get()
                if item is None:
                    break
                out, sessions[u].states[s] = model._stage_step(
                    s, item, sessions[u].states[s], start, rows, nv, want, links
                )
                queues[s + 1].put(out if out is not None else False)
        except BaseException as e:
            errors.append((s, e))
            for q in queues[s + 1 :]:
                q.put(None)

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(n_stages)]
    for t in threads:
        t.start()
    for u, start, rows, nv, i0, _ in jobs:
        queues[0].put(tensors[u][i0 : i0 + nv])
    logits = [None] * len(prompts)
    for u, *_rest, want in jobs:
        item = queues[n_stages].get()
        if item is None:
            break
        if want:
            logits[u] = item
            if on_done:
                on_done(u)
    for t in threads:
        t.join()
    if errors:
        s, e = errors[0]
        raise RuntimeError(f"prefill_users: stage {s} failed") from e
    for ids, sess in zip(tensors, sessions):
        sess.pos += ids.numel()
        sess.tokens.extend(ids.tolist())
    return logits
