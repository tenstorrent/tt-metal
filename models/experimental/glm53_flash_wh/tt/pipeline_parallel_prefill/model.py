# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-parallel GLM-5.3-Flash prefill (after models/experimental/deepseek_v41_flash/.../pipeline_parallel_prefill).

The Galaxy's 8 x 4 mesh is split into its 1 x 4 rows; each row is one pipeline stage holding a contiguous run of
layers, tensor parallel inside the stage (see ``decoder_layer.py``). The embedding lives on the first stage and the
head (stream mean -> final norm -> vocab-sharded lm_head) on the last.

Activations are ROW_MAJOR everywhere they leave a sublayer: the residual streams travel as bf16 RM
``[1, 1, T, hc * D]`` between layers and between stages (HF's ``[B, S, hc, D]`` memory order, so a stage hand-off is a
plain copy of one replica). A prompt is prefilled in chunks; with ``pipelined=True`` every stage runs in its own host
thread and chunk ``c`` on stage ``s`` overlaps chunk ``c - 1`` on stage ``s + 1``.

Eager decode (``decode``) reuses the chunk path: a step is a chunk of ``DECODE_ROWS`` rows starting at the session
position with one real row. Traced decode (``traced_decoder``) runs dedicated one-token forms (``traced_decode.py``). The per-layer caches (KDA conv tail + recurrent state, MLA latent + indexer pools) live in a ``Session`` and are
trimmed to the real tokens, so prefill and decode steps can be interleaved freely.
"""

from __future__ import annotations

import os
import queue
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import torch
from loguru import logger

import ttnn

from .common import (
    DRAM,
    RM,
    ChunkInfo,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_rms_norm,
    norm_gamma_rm,
    pad_rows,
    to_tile,
)
from .decode_mhc import stream_mean
from .prefill_mhc import PACKED_MHC, pack_streams, unpack_streams
from .decoder_layer import DecoderLayer
from .weights import ModelSource

SEQ_ALIGN = 128  # prefill chunk rows are padded to the SDPA chunk size
MAX_CHUNK = 2048  # the largest prefill chunk (the auto size never exceeds it)
GROUPED_MIN_CHUNK = 1024  # auto chunk floor with the grouped prefill MoE (ISL 2K: 256 -> 1024 = 4.57 -> 4.26 s TTFT)
# prefill streams go stage to stage over device-to-device sockets (send_async / recv_async, 4 cores a chip: ~3 ms
# for a 2048-token chunk) instead of a host download + upload (~150 ms); 0: through the host. The socket FIFO is in
# DRAM (as fast as L1 here): prefill programs' circular buffers reach within ~20 KB of the top of L1. The pipeline-
# filling chunk size (``auto_chunk``) puts a chunk on every stage at once
D2D_HANDOFF = os.environ.get("GLM_PP_D2D_HANDOFF", "1") not in ("0", "", "false")
LINK_CORES = 4
LINK_FIFO_BYTES = 256 << 10
DECODE_ROWS = 32  # rows of a decode step (one real)


@dataclass
class Session:
    """One sequence's caches: ``states[s][i]`` is layer ``i`` of stage ``s``; ``pos`` tokens have been consumed."""

    states: list
    pos: int = 0
    tokens: list = field(default_factory=list)
    mtp_state: Optional[object] = None  # the MTP layer's DSA cache (``mtp.py``), when the model has one
    mtp_h: Optional[ttnn.Tensor] = None  # the last prefilled row's final normed hidden state (bf16 TILE [1, 1, 1, D])


def plan_layer_placement(n_layers: int, n_stages: int) -> list[list[int]]:
    """Contiguous, as-even-as-possible split (earlier stages take the remainder)."""
    n_stages = min(n_stages, n_layers)
    base, extra = divmod(n_layers, n_stages)
    out, i = [], 0
    for s in range(n_stages):
        n = base + (1 if s < extra else 0)
        out.append(list(range(i, i + n)))
        i += n
    return out


def streams_from_host(ctx: TPContext, x: torch.Tensor, rows: int) -> ttnn.Tensor:
    """[n, hc * D] host streams -> bf16 RM [1, 1, rows, hc * D] replicated on the stage (zero padded rows)."""
    n, w = x.shape
    if n < rows:
        x = torch.cat([x, torch.zeros(rows - n, w, dtype=x.dtype)])
    return ctx.upload(x.to(torch.bfloat16).reshape(1, 1, rows, w), ttnn.bfloat16, RM)


def streams_to_host(ctx: TPContext, streams: ttnn.Tensor) -> torch.Tensor:
    """bf16 RM [1, 1, T, hc * D] (replicated) -> [T, hc * D] host bf16 (chip 0's replica)."""
    t = ctx.download(streams)
    return t.reshape(t.shape[-2], t.shape[-1])


class Stage:
    def __init__(
        self, device, cfg, layer_ids: Sequence[int], source: ModelSource, *, first: bool, last: bool, cache_dir=None
    ):
        self.ctx = ctx = TPContext(device)
        self.cfg = cfg
        self.layer_ids = list(layer_ids)
        self.first, self.last = first, last
        self.hc, self.hidden = cfg.hc_mult, cfg.hidden_size
        self.layers = []
        for idx in self.layer_ids:
            src = source.layer(idx)
            self.layers.append(DecoderLayer(ctx, cfg, idx, src, cache_dir=cache_dir))
            src.release()
        load = WeightLoader(ctx, cache_dir, "model")
        if first:
            self.embed = load("embed", source.embedding, dtype=ttnn.bfloat16, layout=RM)
        if last:
            self.final_norm = load("norm", lambda: source.final_norm().float().reshape(1, 1, 1, -1))
            self.final_norm_rm = load(
                "norm.rm", lambda: norm_gamma_rm(source.final_norm()), dtype=ttnn.bfloat16, layout=RM
            )
            self.vocab = cfg.vocab_size
            assert self.vocab % (ctx.tp * 32) == 0
            self.lm_head = load("lm_head", lambda: source.lm_head().t(), dtype=ttnn.bfloat16, shard_dim=-1)
            # decode copy (as the Blackhole port): BFP8, each chip's vocab slice padded to a multiple of 64 tiles so
            # the one-tile-row matmul splits evenly over the cores
            self.vocab_chip = self.vocab // ctx.tp
            self.vocab_chip_pad = -(-self.vocab_chip // (64 * 32)) * 64 * 32

            def lm_head_dec():
                w = source.lm_head().t()  # [D, V]
                pad = torch.zeros(w.shape[0], self.vocab_chip_pad - self.vocab_chip, dtype=w.dtype)
                return torch.cat([torch.cat([c, pad], 1) for c in w.chunk(ctx.tp, 1)], 1)

            self.lm_head_dec = load("lm_head_dec", lm_head_dec, dtype=ttnn.bfloat8_b, shard_dim=-1)

    def new_state(self):
        return [layer.new_state() for layer in self.layers]

    def embed_tokens(self, ids: torch.Tensor, rows: int) -> ttnn.Tensor:
        """ids [n] -> bf16 RM streams [1, 1, rows, hc * D] (every stream starts as the token embedding)."""
        ctx = self.ctx
        padded = torch.zeros(1, rows, dtype=torch.int32)
        padded[0, : ids.numel()] = ids.to(torch.int32)
        tok = ttnn.from_torch(
            padded, dtype=ttnn.uint32, layout=RM, device=ctx.device, memory_config=DRAM, mesh_mapper=ctx.replicate()
        )
        return self.embed_device(tok)

    def embed_device(self, tok: ttnn.Tensor) -> ttnn.Tensor:
        """uint32 RM token ids [1, rows] on the stage -> bf16 RM streams [1, 1, rows, hc * D]."""
        rows = tok.shape[-1]
        e = ttnn.embedding(tok, self.embed, layout=RM, dtype=ttnn.bfloat16, memory_config=DRAM)  # [1, rows, D]
        e = ttnn.reshape(e, (1, 1, rows, self.hidden))
        return ttnn.concat([e] * self.hc, dim=-1)

    def run_layers(self, streams: ttnn.Tensor, states: list, info: ChunkInfo):
        new_states = []
        if PACKED_MHC:  # token-packed TILE streams through all the stage's layers (prefill_mhc.py)
            xp = pack_streams(self.ctx, streams, self.hc)
            for layer, st in zip(self.layers, states):
                out, st = layer.forward_packed(xp, st, info)
                ttnn.deallocate(xp)
                xp = out
                new_states.append(st)
            return unpack_streams(self.ctx, xp, self.hc), new_states
        for layer, st in zip(self.layers, states):
            streams, st = layer.forward(streams, st, info)
            new_states.append(st)
        return streams, new_states

    def logits(self, streams: ttnn.Tensor, row: int) -> torch.Tensor:
        """Head on one row of the final streams -> fp32 logits [vocab] on the host."""
        return self.logits_to_host(self.logits_device(streams, row))

    def logits_to_host(self, lg: ttnn.Tensor) -> torch.Tensor:
        return self.ctx.download_sharded(lg, dim=-1).float().reshape(-1)[: self.vocab]

    def logits_device_packed(self, packed: ttnn.Tensor) -> ttnn.Tensor:
        """Head on decode-packed streams (``decode_mhc.py``) -> this chip's vocab slice of the fp32 logits
        [1, 1, 1, vocab / tp] (BFP8 head, see ``lm_head_dec``)."""
        ctx = self.ctx
        h = ttnn.typecast(stream_mean(ctx, packed, self.hc, self.hidden), ttnn.bfloat16)
        h = decode_rms_norm(ctx, h, self.final_norm_rm, self.cfg.rms_norm_eps)
        lg = decode_mm(ctx, h, self.lm_head_dec, dtype=ttnn.float32, ckc=ctx.hifi4)  # [1, 1, 32, padded]
        return ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, self.vocab_chip))

    def final_hidden(self, streams: ttnn.Tensor) -> ttnn.Tensor:
        """Every row's final normed hidden state (what the LM head reads): bf16 RM streams [1, 1, T, hc * D] ->
        bf16 TILE [1, 1, T, D]."""
        ctx = self.ctx
        t = streams.shape[-2]
        x = to_tile(streams, ttnn.float32)
        acc = None
        for i in range(self.hc):
            s = ttnn.slice(x, (0, 0, 0, i * self.hidden), (1, 1, t, (i + 1) * self.hidden))
            acc = s if acc is None else ttnn.add(acc, s)
        h = ttnn.typecast(ttnn.multiply(acc, 1.0 / self.hc), ttnn.bfloat16)
        return ttnn.rms_norm(h, weight=self.final_norm, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=ctx.hifi4)

    def logits_device(self, streams: ttnn.Tensor, row: int) -> ttnn.Tensor:
        """Head on one row of the final streams -> this chip's vocab slice of the fp32 logits [1, 1, 1, vocab / tp]."""
        ctx = self.ctx
        w = self.hc * self.hidden
        x = to_tile(ttnn.slice(streams, (0, 0, row, 0), (1, 1, row + 1, w)), ttnn.float32)
        acc = None
        for i in range(self.hc):
            s = ttnn.slice(x, (0, 0, 0, i * self.hidden), (1, 1, 1, (i + 1) * self.hidden))
            acc = s if acc is None else ttnn.add(acc, s)
        h = ttnn.typecast(ttnn.multiply(acc, 1.0 / self.hc), ttnn.bfloat16)
        h = ttnn.rms_norm(h, weight=self.final_norm, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=ctx.hifi4)
        return ttnn.matmul(h, self.lm_head, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM)


def _link(sender_mesh, receiver_mesh):
    """A streaming D2D socket pair between two 1 x tp stages (chip c -> chip c, LINK_CORES cores a chip)."""
    conns = [
        ttnn.SocketConnection(ttnn.MeshCoreCoord(c, ttnn.CoreCoord(0, k)), ttnn.MeshCoreCoord(c, ttnn.CoreCoord(1, k)))
        for c in ttnn.MeshCoordinateRange(sender_mesh.shape)
        for k in range(LINK_CORES)
    ]
    cfg = ttnn.SocketConfig(conns, ttnn.SocketMemoryConfig(ttnn.BufferType.DRAM, LINK_FIFO_BYTES))
    return ttnn.create_socket_pair(sender_mesh, receiver_mesh, cfg)


def _d2d_prefill(n_chunks: int = 2) -> bool:
    """Stage-to-stage prefill hand-off over D2D sockets, unless the grouped prefill MoE (which reads each layer's
    routing to the host mid-chunk) is on with more than one chunk in flight: a stage thread blocked in that read while
    its device waits on the previous stage's socket send deadlocks pipelined chunks, so those hand off through the
    host (a single chunk crosses the stages one at a time and keeps the sockets)."""
    from .ffn import PREFILL_MOE

    return D2D_HANDOFF and (PREFILL_MOE != "grouped" or n_chunks <= 1)


def auto_chunk(n_tokens: int, n_stages: int) -> int:
    """The chunk that splits a prompt over at least ``n_stages`` chunks (every stage busy at once), in SEQ_ALIGN
    steps, at most MAX_CHUNK."""
    from .ffn import PREFILL_MOE

    per = -(-n_tokens // n_stages)
    chunk = max(SEQ_ALIGN, min(MAX_CHUNK, pad_rows(per, SEQ_ALIGN)))
    if PREFILL_MOE == "grouped":  # a chunk's cost is mostly one read of its active experts: fewer, larger chunks
        chunk = min(pad_rows(n_tokens, SEQ_ALIGN), max(chunk, GROUPED_MIN_CHUNK))
    return chunk


class GLMPipelinePrefill:
    """``prefill(ids)`` -> last-token logits; ``decode(token, session)`` / ``generate(ids, n)`` continue a sequence.
    ``stages`` are 1 x tp submeshes in pipeline order."""

    def __init__(
        self,
        stage_devices: Sequence,
        cfg,
        source: Optional[ModelSource] = None,
        *,
        n_layers: Optional[int] = None,
        cache_dir: Optional[Path] = None,
        parallel_build: bool = True,
        mtp: bool = False,
    ):
        self.cfg = cfg
        self.source = source or ModelSource()
        n_layers = cfg.num_hidden_layers if n_layers is None else n_layers
        self.placement = plan_layer_placement(n_layers, len(stage_devices))
        n = len(self.placement)
        self.hc, self.hidden = cfg.hc_mult, cfg.hidden_size
        _ = self.source.headers  # read the shard index once, before the build threads

        def build(s):
            return Stage(
                stage_devices[s],
                cfg,
                self.placement[s],
                self.source,
                first=s == 0,
                last=s == n - 1,
                cache_dir=cache_dir,
            )

        if parallel_build and n > 1:
            with ThreadPoolExecutor(max_workers=n) as pool:
                self.stages = list(pool.map(build, range(n)))
        else:
            self.stages = [build(s) for s in range(n)]
        self.mtp = None
        self._mtp_job = None
        self.timeline = None  # set to a list to record each stage's chunk intervals (prefill)
        # the prefill hand-off sockets, opened once (their config pages, ~128 B a core, at the top of L1; the FIFOs
        # are in DRAM) and reused by every prefill: the programs that use a socket keep it alive in the program cache
        self.links = None
        if n > 1:
            self.links = [_link(self.stages[s].ctx.device, self.stages[s + 1].ctx.device) for s in range(n - 1)]
        if mtp:
            from .mtp import MTPLayer

            self.mtp = MTPLayer(self.stages[-1].ctx, cfg, self.source, cache_dir=cache_dir)

    # ---------------------------------------------------------------------------------------------------------
    def new_session(self) -> Session:
        return Session(
            states=[st.new_state() for st in self.stages], mtp_state=self.mtp.new_state() if self.mtp else None
        )

    def _chunks(self, n_tokens: int, chunk: int, offset: int = 0):
        assert chunk % SEQ_ALIGN == 0
        out = []
        for start in range(0, n_tokens, chunk):
            n = min(chunk, n_tokens - start)
            out.append((offset + start, pad_rows(n, SEQ_ALIGN), n))
        return out

    def _stage_step(self, s: int, payload, states, start, rows, n_valid, want_logits: bool, links=None):
        """One chunk through stage ``s``. payload: token ids (first stage) or host streams [n_valid, hc * D]; with
        ``links`` (the stage-to-stage sockets) the streams come and go over them instead (payload unused)."""
        stage = self.stages[s]
        info = ChunkInfo(stage.ctx, start, rows, n_valid, self.cfg.index_kpool)
        if stage.first:
            streams = stage.embed_tokens(payload, rows)
        elif links is not None:
            streams = ttnn.empty(
                (1, 1, rows, self.hc * self.hidden), ttnn.bfloat16, RM, stage.ctx.device, memory_config=DRAM
            )
            ttnn.experimental.recv_async(streams, links[s - 1][1])
        else:
            streams = streams_from_host(stage.ctx, payload, rows)
        streams, states = stage.run_layers(streams, states, info)
        if stage.last and self._mtp_job is not None:
            self._mtp_prefill(stage, streams, start, rows, n_valid)
        if stage.last:
            out = stage.logits(streams, n_valid - 1) if want_logits else None
        elif links is not None:
            ttnn.experimental.send_async(streams, links[s][0])
            out = True
        else:
            out = streams_to_host(stage.ctx, streams)[:n_valid]
        ttnn.deallocate(streams)
        return out, states

    def prefill(
        self,
        ids,
        *,
        chunk: Optional[int] = None,
        pipelined: bool = True,
        all_chunk_logits: bool = False,
        session: Optional[Session] = None,
    ):
        """ids: 1-D token ids -> fp32 logits [vocab] of the last token (or one per chunk with ``all_chunk_logits``).
        With ``session`` the tokens continue that sequence and its caches are advanced in place. ``chunk`` None (or
        0): ``auto_chunk``, so the prompt fills every pipeline stage at once."""
        ids = torch.as_tensor(ids).reshape(-1)
        if not chunk:
            chunk = auto_chunk(ids.numel(), len(self.stages))
        offset = session.pos if session is not None else 0
        chunks = [(start, rows, n, start - offset) for start, rows, n in self._chunks(ids.numel(), chunk, offset)]
        states = session.states if session is not None else [st.new_state() for st in self.stages]
        if self.mtp is not None and session is not None:
            assert session.mtp_state.length == offset, "MTP prefill continues a session only from its start"
            self._mtp_job = {"ids": ids, "offset": offset, "session": session}
        try:
            result = self._prefill_chunks(ids, chunks, states, pipelined, all_chunk_logits)
        finally:
            self._mtp_job = None
        if session is not None:
            session.pos += ids.numel()
            session.tokens.extend(ids.tolist())
        return result

    def _prefill_chunks(self, ids, chunks, states, pipelined, all_chunk_logits):
        """Run ``chunks`` (start, rows, n_valid, offset into ids) through the stages, advancing ``states`` in place."""
        links = self.links if _d2d_prefill(len(chunks)) else None
        return self._run_chunks(ids, chunks, states, pipelined, all_chunk_logits, links)

    def _run_chunks(self, ids, chunks, states, pipelined, all_chunk_logits, links):
        n_stages = len(self.stages)
        logits = [None] * len(chunks)
        timeline = self.timeline  # optional [(stage, chunk, t0, t1)]: each stage synchronized after each chunk

        def want(c):
            return all_chunk_logits or c == len(chunks) - 1

        if not pipelined or n_stages == 1:
            for c, (start, rows, n, i0) in enumerate(chunks):
                payload = ids[i0 : i0 + n]
                for s in range(n_stages):
                    payload, states[s] = self._stage_step(s, payload, states[s], start, rows, n, want(c), links)
                logits[c] = payload
            return logits if all_chunk_logits else logits[-1]

        queues = [queue.Queue() for _ in range(n_stages + 1)]
        errors = []

        def worker(s):
            try:
                for c, (start, rows, n, _) in enumerate(chunks):
                    item = queues[s].get()
                    if item is None:
                        break
                    t0 = time.perf_counter()
                    out, states[s] = self._stage_step(s, item, states[s], start, rows, n, want(c), links)
                    queues[s + 1].put(out if out is not None else False)
                    if timeline is not None:  # after the hand-off: this stage's send completes on the next one's recv
                        ttnn.synchronize_device(self.stages[s].ctx.device)
                        timeline.append((s, c, t0, time.perf_counter()))
            except BaseException as e:  # surface the stage error and unblock the rest of the pipeline
                # logged here: with the socket hand-off the other stages can stay blocked on the device
                logger.exception(f"prefill pipeline stage {s} failed")
                errors.append((s, e))
                for q in queues[s + 1 :]:
                    q.put(None)

        threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(n_stages)]
        for t in threads:
            t.start()
        for start, rows, n, i0 in chunks:
            queues[0].put(ids[i0 : i0 + n])
        for c in range(len(chunks)):
            item = queues[n_stages].get()
            if item is None:
                break
            logits[c] = item if item is not False else None
        for t in threads:
            t.join()
        if errors:
            s, e = errors[0]
            raise RuntimeError(f"pipeline stage {s} failed") from e
        return logits if all_chunk_logits else logits[-1]

    def _mtp_prefill(self, stage: Stage, streams, start: int, rows: int, n_valid: int) -> None:
        """The MTP layer's cache rows of a prefill chunk (row i: embed(t[i + 1]) with h[i]); the prompt's last row
        has no next token yet: its h is kept for the first draft (``spec_decode``)."""
        job = self._mtp_job
        ids, session = job["ids"], job["session"]
        i0 = start - job["offset"]
        h = stage.final_hidden(streams)  # [1, 1, rows, D]
        n_mtp = min(n_valid, ids.numel() - 1 - i0)  # rows whose next token is in the prompt
        if n_mtp > 0:
            nxt = torch.zeros(1, rows, dtype=torch.int32)
            nxt[0, :n_mtp] = ids[i0 + 1 : i0 + 1 + n_mtp].to(torch.int32)
            ctx = stage.ctx
            nxt = ttnn.from_torch(nxt, dtype=ttnn.uint32, layout=RM, device=ctx.device, memory_config=DRAM,
                                  mesh_mapper=ctx.replicate())  # fmt: skip
            info = ChunkInfo(ctx, start, rows, n_mtp, self.cfg.index_kpool)
            session.mtp_state = self.mtp.prefill_chunk(h, nxt, session.mtp_state, info)
        if i0 + n_valid == ids.numel():
            session.mtp_h = ttnn.slice(h, (0, 0, n_valid - 1, 0), (1, 1, n_valid, self.hidden))

    # ---------------------------------------------------------------------------------------------------------
    def decode(self, token: int, session: Session) -> torch.Tensor:
        """Append one token to the session -> fp32 logits [vocab] of the next token."""
        payload = torch.tensor([int(token)])
        for s in range(len(self.stages)):
            payload, session.states[s] = self._stage_step(
                s, payload, session.states[s], session.pos, DECODE_ROWS, 1, True
            )
        session.pos += 1
        session.tokens.append(int(token))
        return payload

    def spec_decoder(self, session: Session, max_seq: int):
        """Take over a session prefilled with ``mtp=True`` for MTP speculative decode (``spec_decode.py``)."""
        from .spec_decode import SpecDecoder

        return SpecDecoder(self, session, pad_rows(max_seq, SEQ_ALIGN))

    def traced_decoder(self, session: Session, max_seq: int, host_input: str = "copy"):
        """Take over a (prefilled) session for traced, socket-chained decode up to ``max_seq`` positions (rounded up
        to 128). The mesh must have been opened with a trace region and a 2D fabric; ``release()`` (or a ``with``
        block) frees the traces. ``host_input``: how the step packet reaches stage 0 (see ``traced_decode.py``)."""
        from .traced_decode import TracedDecoder

        return TracedDecoder(self, session, pad_rows(max_seq, SEQ_ALIGN), host_input)

    def generate(
        self,
        ids,
        max_new_tokens: int,
        *,
        chunk: Optional[int] = None,
        eos_token_id=None,
        session=None,
        traced: bool = False,
    ):
        """Greedy decoding: prefill ``ids`` then decode -> (new token ids, session). Every new token but the last is
        fed back, so the session ends holding the prompt and all new tokens except the final one. ``eos_token_id``
        may be one id or a collection; with ``traced`` the decode steps replay per-stage traces."""
        session = session or self.new_session()
        stop = (
            set()
            if eos_token_id is None
            else set(eos_token_id if hasattr(eos_token_id, "__iter__") else [eos_token_id])
        )
        logits = self.prefill(ids, chunk=chunk, session=session)
        decoder = self.traced_decoder(session, session.pos + max_new_tokens) if traced else None
        step = decoder.decode if traced else (lambda tok: self.decode(tok, session))
        out = []
        try:
            for i in range(max_new_tokens):
                tok = int(torch.argmax(logits))
                out.append(tok)
                if i == max_new_tokens - 1 or tok in stop:
                    break
                logits = step(tok)
        finally:
            if decoder is not None:
                decoder.release()
        return out, session


GLMPipeline = GLMPipelinePrefill
