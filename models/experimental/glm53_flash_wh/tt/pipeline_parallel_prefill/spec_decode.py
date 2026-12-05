# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MTP self-speculative decode on the pipeline-parallel GLM-5.3-Flash (one draft a step; after the Blackhole port's
MTP mode and vLLM's MTP semantics).

A step verifies two tokens at once and drafts the next step's second one:

* verify: the bonus token ``b`` (position ``p``) and the draft ``d`` (``p + 1``) run through the 45 layers as rows
  0, 1 of the step (``DecoderLayer.verify_step``: packed mHC over two tokens, KDA applied to each in turn, both
  queries in one SDPA-decode call, one fused-experts call). The last stage returns both rows' logits: greedy
  ``a0`` (at ``p + 1``) and ``a1`` (at ``p + 2``). The draft is accepted iff ``a0 == d``: the step then yields
  ``a0, a1``, else only ``a0``.
* draft: the MTP layer (``mtp.py``, on the last stage) runs on rows ``(embed(a0), h[p])`` at ``p`` and
  ``(embed(a1), h[p + 1])`` at ``p + 1`` (``h`` the main model's final normed hidden states, kept on device by the
  verify trace) and the host takes row ``accepted``'s greedy token as the next draft.

Rejected rows need no rollback in the attention caches (rows past the accepted position are rewritten before any
query reads them: the next step starts at the first unaccepted position). KDA (the fused ops' chunked form,
``KDAFusedSpecCache``, the default) keeps the start state of the last step and its tokens' rows and first redoes the
tokens the next packet's ``sel`` accepted; the composite form (``KDASpecCache``, GLM_PP_KDA_FUSED_DECODE=0) keeps both
candidate states and ``sel`` picks one. So the output is the model's greedy output,
up to the rounding of a two-row step (which can flip near-ties).

Each of the verify and draft computations is one trace a stage (two forms, dense / sparse DSA, as
``traced_decode.py``); the host reads the logits of each and enqueues the next.
"""

from __future__ import annotations

import time
from typing import Optional

import torch

import ttnn

from .common import PACKET_WIDTH, RM, VerifyInfo, decode_mm, decode_rms_norm, pad_rows32, sparse_from
from .decode_mhc import embed_rows_n, pack_streams_n, stream_mean_n, unpack_streams_n
from .model import Session, Stage
from .traced_decode import D2H_CORE, D2H_FIFO_BYTES, REUSE_D2H, _l1_zeros, _socket_pair, d2h_page_plan

N_TOK = 2  # tokens a verify step: the bonus token and one draft


class _SpecStage:
    def __init__(self, stage: Stage, states, max_seq: int, kpool: int, mtp=None, mtp_state=None):
        ctx = self.ctx = stage.ctx
        self.stage = stage
        n = N_TOK
        if stage.last and (not REUSE_D2H or getattr(stage, "_d2h_socket", None) is None):
            # the last stage's one D2H socket (shared with TracedDecoder, see traced_decode.REUSE_D2H: a fresh socket
            # per decoder exhausts the hugepage aux region its pinned host FIFO comes out of). Made before any of
            # this decoder's L1 buffers: it outlives them, and below them it clashes with a later prefill's CBs.
            stage._d2h_socket = ttnn.D2HSocket(
                ctx.device, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), D2H_CORE), D2H_FIFO_BYTES
            )
        has_mla = any(not layer.is_kda for layer in stage.layers)
        self.info = VerifyInfo(ctx, max_seq, n, kpool, attention_masks=has_mla)
        self.caches = [layer.spec_cache(st, max_seq, n) for layer, st in zip(stage.layers, states)]
        self.width = stage.hc * stage.hidden
        self.pkt = _l1_zeros(ctx, (1, 1, 1, PACKET_WIDTH), ttnn.int32)
        if not stage.first:
            self.streams_in = _l1_zeros(ctx, (1, 1, n, self.width), ttnn.bfloat16)
        self.send = self.recv = None
        self.trace_id: Optional[int] = None
        self.mtp = mtp
        if stage.last:
            self.out_plan = d2h_page_plan(n * stage.vocab, 4)
            self.d2h = stage._d2h_socket
            self.d2h.set_page_size(self.out_plan[1] * 4)
            self.h_keep = ctx.upload(torch.zeros(1, 1, 32, stage.hidden), ttnn.bfloat16)  # rows 0, 1: h[p], h[p+1]
            if mtp is not None:
                self.mtp_info = VerifyInfo(ctx, max_seq, n, kpool, attention_masks=True)
                self.mtp_cache = mtp.attn.spec_cache(
                    mtp_state if mtp_state is not None else mtp.new_state(), max_seq, n
                )
                self.mtp_pkt = _l1_zeros(ctx, (1, 1, 1, PACKET_WIDTH), ttnn.int32)
                self.mtp_trace: Optional[int] = None

    # ---- verify ---------------------------------------------------------------------------------------------
    def _receive(self) -> ttnn.Tensor:
        stage, n = self.stage, N_TOK
        if not stage.first:
            ttnn.experimental.recv_direct_async(self.streams_in, self.recv)
            ttnn.experimental.recv_direct_async(self.pkt, self.recv)
            return pack_streams_n(self.ctx, self.streams_in, stage.hc, stage.hidden, n)
        ids = VerifyInfo.tokens(self.pkt, n)
        e = ttnn.embedding(ids, stage.embed, layout=RM, dtype=ttnn.bfloat16)  # [1, n, D]
        return embed_rows_n(self.ctx, ttnn.reshape(e, (1, 1, n, stage.hidden)), stage.hc, stage.hidden, n)

    def _head(self, h: ttnn.Tensor) -> None:
        """Head input rows 0 .. n - 1 -> both rows' fp32 logits over the D2H socket."""
        stage, ctx = self.stage, self.ctx
        lg = decode_mm(ctx, h, stage.lm_head_dec, dtype=ttnn.float32, ckc=ctx.hifi4)
        lg = ttnn.slice(lg, (0, 0, 0, 0), (1, 1, N_TOK, stage.vocab_chip))
        lg = ttnn.all_gather(lg, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)  # [1, 1, n, V]
        rows, cols = self.out_plan
        out = ttnn.to_layout(ttnn.reshape(lg, (1, 1, rows, cols)), RM, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.experimental.send_async_d2h(ttnn.reshape(out, (rows, cols)), self.d2h)

    def _graph(self) -> None:
        stage, n = self.stage, N_TOK
        streams = self._receive()
        self.info.build(self.pkt)
        for layer, cache in zip(stage.layers, self.caches):
            streams = layer.verify_step(streams, cache, self.info)
        if stage.last:
            hm = ttnn.typecast(stream_mean_n(self.ctx, streams, stage.hc, stage.hidden, n), ttnn.bfloat16)
            h = decode_rms_norm(self.ctx, hm, stage.final_norm_rm, stage.cfg.rms_norm_eps)
            ttnn.copy(h, self.h_keep)
            self._head(h)
        else:
            rows = unpack_streams_n(streams, stage.hc, stage.hidden, n, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.experimental.send_direct_async(rows, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)

    # ---- draft (last stage) -----------------------------------------------------------------------------------
    def _mtp_graph(self) -> None:
        ids = VerifyInfo.tokens(self.mtp_pkt, N_TOK)
        self.mtp_info.build(self.mtp_pkt)
        self._head(self.mtp.decode_verify(ids, self.h_keep, self.mtp_cache, self.mtp_info))

    # ---- traces ---------------------------------------------------------------------------------------------
    def _capture(self, graph) -> int:
        device = self.ctx.device
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        graph()
        ttnn.end_trace_capture(device, tid, cq_id=0)
        return tid

    def run(self, captured: bool) -> None:
        if captured:
            ttnn.execute_trace(self.ctx.device, self.trace_id, cq_id=0, blocking=False)
        else:
            self._graph()

    def run_mtp(self, captured: bool) -> None:
        if captured:
            ttnn.execute_trace(self.ctx.device, self.mtp_trace, cq_id=0, blocking=False)
        else:
            self._mtp_graph()

    def write(self, dst: ttnn.Tensor, packet: torch.Tensor) -> None:
        host = ttnn.from_torch(packet, dtype=ttnn.int32, layout=RM, mesh_mapper=self.ctx.replicate())
        ttnn.copy_host_to_device_tensor(host, dst)

    def read_logits(self) -> torch.Tensor:
        rows, cols = self.out_plan
        out = torch.empty(rows, cols, dtype=torch.float32)
        self.d2h.read_tensor(out)
        return out.reshape(N_TOK, -1)

    def release(self) -> None:
        for name in ("trace_id", "mtp_trace"):
            tid = getattr(self, name, None)
            if tid is not None:
                ttnn.release_trace(self.ctx.device, tid)
                setattr(self, name, None)

    def free(self) -> None:
        """Drop the step's L1 buffers (packets, received streams, the scalars sliced from the packets) and sockets:
        an interleaved L1 buffer left behind clashes with a later prefill's SDPA circular buffers."""
        self.release()
        infos = [self.info] + ([self.mtp_info] if getattr(self, "mtp_info", None) is not None else [])
        for info in infos:
            for name in ("sel", "unsel", "sel3", "unsel3", "keep"):
                t = info.__dict__.pop(name, None)
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        for name in ("pkt", "streams_in", "mtp_pkt"):
            t = self.__dict__.pop(name, None)
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        self.send = self.recv = self.d2h = None

    def set_form(self, sparse: bool) -> None:
        self.info.sparse = sparse
        if self.stage.last and self.mtp is not None:
            self.mtp_info.sparse = sparse
        if sparse:
            for layer, cache in zip(self.stage.layers, self.caches):
                layer.enter_sparse(cache)
            if self.stage.last and self.mtp is not None:
                self.mtp.attn.seed_pooled(self.mtp_cache)


class SpecDecoder:
    """MTP speculative greedy decode of one sequence, continuing a session prefilled by a model built with
    ``mtp=True``. ``generate`` yields the new tokens; ``verify`` / ``draft`` are the two device calls."""

    def __init__(self, model, session: Session, max_seq: int):
        assert model.mtp is not None, "build the model with mtp=True"
        assert session.mtp_h is not None, "prefill the session with the MTP model first"
        assert session.pos + 2 < max_seq
        self.model = model
        self.kpool = model.cfg.index_kpool
        self.max_seq = max_seq
        n_st = len(model.stages)
        self.stages = [
            _SpecStage(stage, states, max_seq, self.kpool,
                       mtp=model.mtp if s == n_st - 1 else None,
                       mtp_state=session.mtp_state if s == n_st - 1 else None)
            for s, (stage, states) in enumerate(zip(model.stages, session.states))
        ]  # fmt: skip
        for a, b in zip(self.stages, self.stages[1:]):
            a.send, b.recv = _socket_pair(a.ctx.device, b.ctx.device)
        last = self.stages[-1]
        ttnn.copy(pad_rows32(session.mtp_h), last.h_keep)  # row 0: h of the prompt's last position
        session.states = None
        session.mtp_state = None
        self.session = session
        self.sparse_from = sparse_from(model.cfg)
        self.form = None
        self.warm = {"verify": False, "mtp": False}
        self.captured = False
        self.stats = {"steps": 0, "accepted": 0, "t_verify": 0.0, "t_draft": 0.0, "n_timed": 0}

    def _ensure_form(self, last_pos: int) -> None:
        form = "sparse" if last_pos >= self.sparse_from else "dense"
        if form != self.form:
            for st in self.stages:
                st.release()
                st.set_form(form == "sparse")
            self.form = form
            self.warm = {"verify": False, "mtp": False}
            self.captured = False

    def _maybe_capture(self) -> None:
        """Capture the verify and draft traces once both have run eagerly in this form (every program compiled and
        every lazily made constant allocated before any trace of the form exists)."""
        if self.captured or not all(self.warm.values()):
            return
        for st in self.stages:
            st.trace_id = st._capture(st._graph)
        last = self.stages[-1]
        last.mtp_trace = last._capture(last._mtp_graph)
        self.captured = True

    def verify(self, b: int, d: int, pos: int, sel: int) -> torch.Tensor:
        """Rows (b at pos, d at pos + 1) -> fp32 logits [2, V]; ``sel``: the previous step accepted its draft."""
        assert pos + 1 < self.max_seq
        self._ensure_form(pos + 1)
        packet = VerifyInfo.packet([b, d], pos, sel, self.kpool)
        first, last = self.stages[0], self.stages[-1]
        first.write(first.pkt, packet)
        captured = self.captured
        for st in self.stages:
            st.run(captured)
        logits = last.read_logits()
        self.warm["verify"] = True
        self._maybe_capture()
        return logits

    def draft(self, a0: int, a1: int, pos: int) -> torch.Tensor:
        """MTP rows (embed(a0), h[pos]) at pos and (embed(a1), h[pos + 1]) at pos + 1 -> fp32 logits [2, V]."""
        self._ensure_form(pos + 1)
        last = self.stages[-1]
        last.write(last.mtp_pkt, VerifyInfo.packet([a0, a1], pos, 0, self.kpool))
        last.run_mtp(self.captured)
        logits = last.read_logits()
        self.warm["mtp"] = True
        self._maybe_capture()
        return logits

    def generate(self, first_token: int, max_new_tokens: int, stop=()):
        """Greedy tokens after the prompt, starting with ``first_token`` (the prefill's) -> yields lists of new
        tokens, one list a step (1 or 2 tokens)."""
        sess = self.session
        L = sess.pos
        a = int(first_token)
        self.margins = [float("nan")]  # the prefill's token
        yield [a]
        n_out = 1
        d = int(self.draft(a, a, L - 1)[0].argmax())  # the prompt's last row: embed(a) with h[L - 1]
        b, pos, sel = a, L, 1  # the first step: "all accepted" (the fused KDA ops read the history as it is)
        while n_out < max_new_tokens and b not in stop and pos + 2 < self.max_seq:
            t0 = time.perf_counter()
            lg = self.verify(b, d, pos, sel)
            t1 = time.perf_counter()
            a0, a1 = int(lg[0].argmax()), int(lg[1].argmax())
            top = lg.topk(2, dim=-1).values
            margins = (top[:, 0] - top[:, 1]).tolist()  # each row's top-1 / top-2 logit gap (near-tie diagnosis)
            acc = int(a0 == d)
            new = [a0, a1] if acc else [a0]
            self.margins.extend(margins[: 1 + acc])
            self.stats["steps"] += 1
            self.stats["accepted"] += acc
            sess.tokens.extend([b, d] if acc else [b])
            sess.pos = pos + 1 + acc
            if a0 in stop:
                new = [a0]
            new = new[: max_new_tokens - n_out]
            n_out += len(new)
            yield new
            if new[-1] in stop or n_out >= max_new_tokens:
                break
            dl = self.draft(a0, a1, pos)
            d = int(dl[acc].argmax())
            if self.captured:
                self.stats["t_verify"] += t1 - t0
                self.stats["t_draft"] += time.perf_counter() - t1
                self.stats["n_timed"] += 1
            b, pos, sel = (a1 if acc else a0), pos + 1 + acc, acc

    def release(self) -> None:
        """Release the traces and free the decoder's L1 buffers (the decoder is done after this)."""
        for st in self.stages:
            st.free()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
