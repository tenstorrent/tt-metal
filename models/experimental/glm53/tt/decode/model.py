# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 pipeline-parallel traced decode: ``1 x tp`` stages of :class:`~.decoder_layer.GLM53DecoderLayer`, one
ttnn trace per stage, chained by sockets (after deepseek_v41_flash's full-model decode demo).

A step's whole state is one int32 packet ``[token, pos, 0 ...]`` (``PACKET``). Inside the traces:

* stage 0 embeds the packet's token; every stage builds its position inputs from the packet on device
  (``DecodeStep.from_packet``: cache rows, key counts, RoPE rows looked up in ``max_seq`` tables) and runs its layers
  against fixed ``max_seq`` caches updated in place, then sends row 0 of its hidden state and the packet to the next
  stage over a device-to-device socket;
* the last stage applies the final norm and the vocab-sharded LM head, all-gathers the logits, takes the argmax and
  builds the next packet ``[argmax, pos + 1]``, which it streams to the host over a D2H socket and -- while
  generating -- back to stage 0 over a D2D socket.

So generation needs no host input at all: the token loop closes on device, and the host posts the stage traces ahead
of time (``generate``: a bounded window of ``execute_trace`` calls, each parked on its in-trace receive) and only
reads tokens off the D2H socket. This replaces deepseek_v41_flash's H2D packet socket, which does not work on Wormhole
(``recv_async_h2d`` supports only HOST_PUSH, and a HOST_PUSH H2D round trip hangs on the first packet here).

Trace forms (each stage keeps one per role):
  stage 0 ``host``: the packet is copied in by the host before the replay (prompt tokens);
  stage 0 ``loop``: the packet is received from the last stage (generation);
  last    ``host``: the next packet goes to the host only (prompt tokens before the last);
  last    ``loop``: the next packet goes to the host and back to stage 0 (the last prompt token, and generation).
Every form runs once eagerly first (compiling its programs) at the scratch positions ``max_seq - 2`` and
``max_seq - 1``, whose cache rows no real step ever selects; then each is captured.

Across hosts (``stage_ranks``): the pipeline continues on another host's Galaxy, as deepseek_v41_flash's disaggregated
servers do -- the hosts are the ranks of one ``tt-run`` job, each its own mesh of one fabric (a two-mesh mesh graph
descriptor), so a stage on one host reaches a stage on the other over the inter-host links. Where DeepSeek pushes the
KV cache with fabric writes to addresses swapped over TCP, the per-step stream here (the hidden row and packet forward,
the next packet back to stage 0) stays a D2D socket: the boundary link is a rank-scoped ``MeshSocket`` whose two ends
the two ranks build, and the traces send and receive on it exactly as on a local link.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

import ttnn
from models.experimental.glm53.tt.common import (
    DRAM,
    RM,
    TL,
    TPContext,
    WeightLoader,
    row_mem,
    row_norm,
)
from models.experimental.glm53.tt.decode.attention import DecodeStep, IndexerState
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer, flush

L1 = ttnn.L1_MEMORY_CONFIG
TILE = 32
PACKET = 16  # int32 slots: [token, pos, 0 ...] -- one 64 B socket page
D2D_CORES = (ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))  # sender / receiver core of each stage link
D2D_L1_BYTES = 16384
D2H_CORE = ttnn.CoreCoord(0, 3)
D2H_FIFO_BYTES = 4032  # one pinned 4 KB host page minus the trailing bytes_acked counter
MAX_AHEAD = D2H_FIFO_BYTES // (PACKET * 4) - 1  # generation steps the host may lag the device by


def packet(token: int, pos: int) -> torch.Tensor:
    p = torch.zeros(1, 1, 1, PACKET, dtype=torch.int32)
    p[0, 0, 0, 0], p[0, 0, 0, 1] = int(token), int(pos)
    return p


def _socket_connections(mesh_shape) -> list:
    """Chip ``c`` of the sending stage to chip ``c`` of the receiving one (stages of the same shape)."""
    return [
        ttnn.SocketConnection(ttnn.MeshCoreCoord(c, D2D_CORES[0]), ttnn.MeshCoreCoord(c, D2D_CORES[1]))
        for c in ttnn.MeshCoordinateRange(mesh_shape)
    ]


def socket_pair(sender_mesh, receiver_mesh):
    """D2D socket pair between two stages of this process (L1 FIFOs: sends out of DRAM deliver zeros)."""
    config = ttnn.SocketConfig(
        _socket_connections(sender_mesh.shape), ttnn.SocketMemoryConfig(ttnn.BufferType.L1, D2D_L1_BYTES)
    )
    return ttnn.create_socket_pair(sender_mesh, receiver_mesh, config)


def rank_socket(mesh, sender_rank: int, receiver_rank: int):
    """This process's end of a D2D socket to (or from) a stage another rank drives -- in a multi-host run, a stage on
    another host's Galaxy (a separate mesh of the same fabric, reached over the inter-host links).

    Rank-scoped: the two ranks each build their own end, in the same order on both (the constructor swaps endpoint
    descriptors with the peer rank and then barriers with it), and chip ``c`` of the sender stage talks to chip ``c``
    of the receiver stage (submesh-local coordinates, so the two stages must have the same shape)."""
    config = ttnn.SocketConfig(
        _socket_connections(mesh.shape),
        ttnn.SocketMemoryConfig(ttnn.BufferType.L1, D2D_L1_BYTES),
        sender_rank=sender_rank,
        receiver_rank=receiver_rank,
    )
    return ttnn.MeshSocket(mesh, config)


def _l1_zeros(ctx: TPContext, shape, dtype) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.zeros(shape), dtype=dtype, layout=RM, device=ctx.device, memory_config=L1, mesh_mapper=ctx.replicate()
    )


def argmax_constants(ctx: TPContext, vocab_local: int) -> tuple[ttnn.Tensor, None]:
    """For :func:`vocab_sharded_argmax`: each chip's first vocab id ``[1, 1, 1, 1]`` (fp32 TILE, per chip)."""
    tp = ctx.tp
    offset = ttnn.from_torch(
        (torch.arange(tp, dtype=torch.float32) * vocab_local).reshape(tp, 1, 1, 1),
        dtype=ttnn.float32,
        layout=TL,
        device=ctx.device,
        memory_config=DRAM,
        mesh_mapper=ctx.shard(0),
    )
    return offset, None


def vocab_sharded_argmax(ctx: TPContext, lg: ttnn.Tensor, offset: ttnn.Tensor, _unused=None) -> ttnn.Tensor:
    """Argmax of logits vocab-sharded over the stage (``lg`` this chip's ``[1, 1, 1, V / tp]`` TILE) -> the global token
    ``[1, 1, 1, 1]`` int32 RM, replicated.

    Two levels: each chip takes the max of its shard and its global index, one all-gather swaps the ``tp`` pairs, and
    the first chip holding the largest max wins -- the global argmax with its first-index tie-break, without gathering
    the logits (a 154,880-wide row: ~490 us of gather, slice, untilize and argmax)."""
    v = lg.shape[-1]
    rm = ttnn.to_layout(lg, RM, memory_config=DRAM)
    idx = ttnn.argmax(rm, dim=3, keepdim=True)  # [1, 1, 1, 1] uint32
    if ctx.tp == 1:
        return ttnn.typecast(idx, ttnn.int32)
    tp = ctx.tp
    # the max as [V / 32, 32] tiles: a row-wise max spreads over the cores (a [1, V] row's max runs on one, ~200 us)
    blk = ttnn.to_layout(ttnn.reshape(rm, (1, 1, v // TILE, TILE)), TL, memory_config=DRAM)
    val = ttnn.max(ttnn.max(blk, dim=3, keepdim=True), dim=2, keepdim=True)  # [1, 1, 1, 1]
    val = ttnn.typecast(val, ttnn.float32)
    gidx = ttnn.add(ttnn.typecast(ttnn.to_layout(idx, TL), ttnn.float32), offset)  # exact below 2^24
    pair = ttnn.all_gather(
        ttnn.concat([val, gidx], dim=3),
        dim=1,
        cluster_axis=ctx.axis,
        topology=ttnn.Topology.Linear,
        memory_config=DRAM,
    )  # [1, tp, 1, 2]: (max, global index) per chip, over the stage's row or column
    lane = lambda i, c: ttnn.slice(pair, (0, i, 0, c), (1, i + 1, 1, c + 1))  # [1, 1, 1, 1]
    vals = [lane(i, 0) for i in range(tp)]
    best = vals[0]
    for v_i in vals[1:]:
        best = ttnn.maximum(best, v_i)
    tok = lane(tp - 1, 1)
    for i in range(tp - 2, -1, -1):  # the first lane holding the max wins
        tok = ttnn.where(ttnn.eq(vals[i], best), lane(i, 1), tok)
    return ttnn.to_layout(ttnn.typecast(tok, ttnn.int32), RM)


class GLM53DecodeStage:
    """The layers ``layer_ids`` on one ``1 x tp`` (row) or ``tp x 1`` (column) stage, plus the embedding (``first``) and the final norm / LM head
    (``last``). ``model_src`` is the checkpoint's :class:`~models.experimental.glm53.tt.weights.ModelSource`."""

    def __init__(
        self,
        ctx: TPContext,
        cfg,
        layer_ids: list[int],
        layer_src: Callable[[int], object],
        model_src,
        cache_dir,
        *,
        max_seq: int,
        first: bool,
        last: bool,
    ):
        self.ctx, self.cfg, self.first, self.last = ctx, cfg, first, last
        self.hidden = cfg.hidden_size
        self.layer_ids = layer_ids
        self.layers: list[GLM53DecoderLayer] = []
        built: dict[int, object] = {}  # layer -> the indexer source it offers later layers
        # a shared first layer reuses a full layer on an earlier stage: mirror its indexer state, fed each step from the
        # previous stage (which then forwards IndexerState.flat with the hidden row)
        self.mirror: Optional[IndexerState] = None
        if not cfg.owns_indexer(layer_ids[0]):
            self.mirror = IndexerState(ctx, cfg, max_seq)
            built[cfg.indexer_source(layer_ids[0])] = self.mirror
        for i in layer_ids:
            src_layer = None if cfg.owns_indexer(i) else built.get(cfg.indexer_source(i))
            assert (
                cfg.owns_indexer(i) or src_layer is not None
            ), f"layer {i} reuses layer {cfg.indexer_source(i)}'s selection, which is not on this stage"
            layer = GLM53DecoderLayer(
                ctx,
                cfg,
                i,
                layer_src(i),
                WeightLoader(ctx, cache_dir, f"L{i}"),
                max_seq=max_seq,
                indexer_source=src_layer,
            )
            built[i] = layer
            self.layers.append(layer)
        # the indexer state the next stage mirrors, if its first layer is shared
        self.export: Optional[IndexerState] = None
        nxt = layer_ids[-1] + 1
        if not last and nxt < cfg.num_hidden_layers and not cfg.owns_indexer(nxt):
            src = built[cfg.indexer_source(nxt)]
            self.export = src.attn.idx_state if isinstance(src, GLM53DecoderLayer) else src
            self.export.export_row = True
        load = WeightLoader(ctx, cache_dir, "model")
        self.tables = DecodeStep.rope_tables(ctx, cfg, max_seq)
        if first:
            self.embed = load("embed", model_src.embedding, layout=RM)  # [V, D] bf16 RM, replicated
        if last:
            self.final_norm = load("norm", lambda: model_src.final_norm().float().reshape(1, 1, 1, -1))
            # [D, V / tp] per chip, interleaved: the 72-core 1D matmul (~1.3 ms) beats the 12-core DRAM-sharded one
            # (~2.3 ms, compute bound at 101 output tiles per core)
            self.lm_head = load("lm_head", lambda: model_src.lm_head().t(), dtype=ttnn.bfloat8_b, shard_dim=-1)
            self.vocab_local = self.lm_head.shape[-1]
            self.vocab_offset, _ = argmax_constants(ctx, self.vocab_local)

    def embed_token(self, pkt: ttnn.Tensor) -> ttnn.Tensor:
        """The packet's token -> its embedding as the residual row (:func:`~..common.row_mem`)."""
        tok = ttnn.reshape(ttnn.typecast(ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, 1)), ttnn.uint32), (1, 1))
        e = ttnn.reshape(ttnn.embedding(tok, self.embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, self.hidden))
        return ttnn.to_memory_config(e, row_mem(self.ctx, self.hidden))

    def run_layers(
        self, x: ttnn.Tensor, step: DecodeStep, idx_in: Optional[ttnn.Tensor] = None
    ) -> tuple[ttnn.Tensor, Optional[ttnn.Tensor]]:
        """The stage's layers on the residual row ``x`` (updated in place) -> ``(x, pending)``: the last MLP output
        is not yet added (the final norm or ``flush`` adds it)."""
        if self.mirror is not None:
            self.mirror.ingest(idx_in, step)
        pending = None
        for layer in self.layers:
            x, pending = layer.forward_row(x, pending, step)
        return x, pending

    def next_packet(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], pkt: ttnn.Tensor, zeros: ttnn.Tensor
    ) -> ttnn.Tensor:
        """Last stage: final norm -> LM head -> argmax; ``[argmax, pos + 1, 0 ...]`` int32 RM in L1.

        The argmax is two-level: each chip takes the max of its vocab shard and its (global) index, one all-gather
        swaps the ``tp`` pairs, and the first chip holding the largest max wins -- the global argmax with its
        first-index tie-break, without gathering the logits."""
        ctx = self.ctx
        h = row_norm(x, self.final_norm, self.cfg.rms_norm_eps, residual=pending, layout=TL)  # [1, 1, 1(32), D]
        lg = ttnn.matmul(h, self.lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)  # [1, 1, 32, V / tp]
        lg = ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, self.vocab_local))  # row 0
        tok = vocab_sharded_argmax(ctx, lg, self.vocab_offset)
        pos_f = ttnn.typecast(ttnn.to_layout(ttnn.slice(pkt, (0, 0, 0, 1), (1, 1, 1, 2)), TL), ttnn.float32)
        nxt = ttnn.to_layout(ttnn.typecast(ttnn.add(pos_f, 1.0), ttnn.int32), RM)
        return ttnn.concat([tok, nxt, zeros], dim=3, memory_config=L1)


class _StageTrace:
    """One stage's traced step in its two forms (see the module docstring)."""

    def __init__(self, stage: GLM53DecodeStage):
        self.stage = stage
        ctx = stage.ctx
        self.pkt = _l1_zeros(ctx, (1, 1, 1, PACKET), ttnn.int32)  # this step's packet
        self.row_in = None if stage.first else _l1_zeros(ctx, (1, 1, 1, stage.hidden), ttnn.bfloat16)
        self.zeros = _l1_zeros(ctx, (1, 1, 1, PACKET - 2), ttnn.int32) if stage.last else None
        self.idx_in = None if stage.mirror is None else _l1_zeros(ctx, (1, 1, 1, stage.mirror.width), ttnn.bfloat16)
        self.d2h = None
        if stage.last:
            self.d2h = ttnn.D2HSocket(
                ctx.device, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), D2H_CORE), D2H_FIFO_BYTES
            )
            self.d2h.set_page_size(PACKET * 4)
        self.send = self.recv = None  # to / from the next / previous stage
        self.loop_send = self.loop_recv = None  # last -> first (the token loop)
        self.trace: dict[tuple[bool, bool], int] = {}

    def graph(self, form: tuple[bool, bool]) -> None:
        """One step: receive, run the layers, send. ``form = (recv_loop, send_loop)``: whether stage 0 takes its packet
        from the last stage (else the host wrote it) and whether the last stage sends the next packet back to stage 0
        (see the module docstring). A single-stage pipeline uses both halves."""
        recv_loop, send_loop = form
        st = self.stage
        if st.first:
            if recv_loop and self.loop_recv is not None:  # single stage: the last step already copied it in
                ttnn.experimental.recv_direct_async(self.pkt, self.loop_recv)
            x = st.embed_token(self.pkt)
        else:
            ttnn.experimental.recv_direct_async(self.row_in, self.recv)
            ttnn.experimental.recv_direct_async(self.pkt, self.recv)
            if self.idx_in is not None:
                ttnn.experimental.recv_direct_async(self.idx_in, self.recv)
            x = ttnn.to_memory_config(self.row_in, row_mem(st.ctx, st.hidden))  # a copy: the layers update it
        step = DecodeStep.from_packet(st.cfg, self.pkt, st.tables)
        x, pending = st.run_layers(x, step, self.idx_in)
        if st.last:
            nxt = st.next_packet(x, pending, self.pkt, self.zeros)
            ttnn.experimental.send_async_d2h(ttnn.reshape(nxt, (1, PACKET)), self.d2h)
            if send_loop:
                if self.loop_send is None:  # single stage (no fabric link to itself): the next step's packet in place
                    ttnn.copy(nxt, self.pkt)
                else:
                    ttnn.experimental.send_direct_async(nxt, self.loop_send)
        else:
            last_layer = st.layers[-1]
            flush(x, pending, last_layer.input_norm, last_layer.eps)
            row = ttnn.to_memory_config(x, L1)  # the residual row, interleaved for the socket
            ttnn.experimental.send_direct_async(row, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)
            if st.export is not None:
                ttnn.experimental.send_direct_async(st.export.flat, self.send)

    def forms(self) -> list[tuple[bool, bool]]:
        """The forms this stage is ever run in."""
        recv = [False, True] if self.stage.first else [False]
        send = [False, True] if self.stage.last else [False]
        return [(r, s) for r in recv for s in send]

    def capture(self, form: tuple[bool, bool]) -> None:
        device = self.stage.ctx.device
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        self.graph(form)  # recorded, not executed
        ttnn.end_trace_capture(device, tid, cq_id=0)
        self.trace[form] = tid

    def replay(self, form: tuple[bool, bool]) -> None:
        ttnn.execute_trace(self.stage.ctx.device, self.trace[form], cq_id=0, blocking=False)

    def write_packet(self, p: torch.Tensor) -> None:
        host = ttnn.from_torch(p, dtype=ttnn.int32, layout=RM, mesh_mapper=self.stage.ctx.replicate())
        ttnn.copy_host_to_device_tensor(host, self.pkt)

    def read_packet(self) -> torch.Tensor:
        out = torch.empty(1, PACKET, dtype=torch.int32)
        self.d2h.read_tensor(out)
        return out.reshape(-1)

    def release(self) -> None:
        for tid in self.trace.values():
            ttnn.release_trace(self.stage.ctx.device, tid)
        self.trace = {}


class GLM53TracedDecoder:
    """``prefill(ids) -> next token`` (one traced step per prompt token) and ``generate(n) -> tokens`` (the token
    loop on device, traces posted ahead) over ``stages`` (:class:`GLM53DecodeStage`, in pipeline order).

    Multi-host: with ``stage_ranks`` (the rank of every stage of the whole pipeline, in order), ``stages`` are only the
    ones this rank drives, and every rank of the ``tt-run`` job builds its decoder with the same ``stage_ranks`` and
    makes the same calls (``prefill`` with the same ids, ``generate`` with the same ``n``). A link between stages of
    different ranks is a rank-scoped :func:`rank_socket` over the fabric; the rest stay :func:`socket_pair`. The
    ranks need no host-side handshake per step: the stage traces wait on their in-trace receives. The rank driving
    stage 0 writes the prompt packets; only the rank driving the last stage reads tokens (the others' ``prefill``
    returns ``None`` and ``generate`` ``[]``, once their steps are posted)."""

    def __init__(self, stages: list[GLM53DecodeStage], max_seq: int, stage_ranks: Optional[list[int]] = None):
        if stage_ranks is None:
            stage_ranks, rank = [0] * len(stages), 0
        else:
            rank = int(ttnn.distributed_context_get_rank())
        self.rank, self.stage_ranks = rank, list(stage_ranks)
        mine = [i for i, r in enumerate(self.stage_ranks) if r == rank]
        assert len(mine) == len(stages), f"rank {rank} drives stages {mine}, but was given {len(stages)}"
        assert all(b == a + 1 for a, b in zip(mine, mine[1:])), f"rank {rank}'s stages {mine} are not consecutive"
        n = len(self.stage_ranks)
        for i, st in zip(mine, stages):
            assert st.first == (i == 0) and st.last == (i == n - 1), f"stage {i}: first / last flags"
        self.n_stages = n
        self.stages = {i: _StageTrace(s) for i, s in zip(mine, stages)}  # global stage index -> trace
        self.max_seq = max_seq
        self.max_pos = max_seq - 2  # max_seq - 2 / - 1 are the warm-up's scratch rows
        # every socket and persistent buffer exists before the first trace on any stage; the links are visited in the
        # same order on every rank, which builds its rank-scoped ends in that order
        links = [(i, i + 1, "send", "recv") for i in range(n - 1)]
        if n > 1:
            links.append((n - 1, 0, "loop_send", "loop_recv"))
        if len(set(self.stage_ranks)) > 1:
            # a rank-scoped socket's handshake waits only seconds for its peer: start once every rank has built its
            # stages (their weight loads differ by minutes)
            ttnn.distributed_context_barrier()
        for a, b, tx, rx in links:
            ra, rb = self.stage_ranks[a], self.stage_ranks[b]
            if ra == rank and rb == rank:
                s, r = socket_pair(self.stages[a].stage.ctx.device, self.stages[b].stage.ctx.device)
                setattr(self.stages[a], tx, s)
                setattr(self.stages[b], rx, r)
            elif ra == rank:
                setattr(self.stages[a], tx, rank_socket(self.stages[a].stage.ctx.device, ra, rb))
            elif rb == rank:
                setattr(self.stages[b], rx, rank_socket(self.stages[b].stage.ctx.device, ra, rb))
        self.pos = 0
        # A ``loop`` step on the last stage sends the next packet back to stage 0, and that send only completes once
        # stage 0 receives it: after prefill / generate one such packet is outstanding (generate continues from it).
        # ``release`` drains it, or the last stage's program never finishes and closing the mesh hangs.
        self.loop_pending = False
        self._warm_up_and_capture()

    @property
    def first(self) -> Optional[_StageTrace]:
        """Stage 0's trace, if this rank drives it."""
        return self.stages.get(0)

    @property
    def last(self) -> Optional[_StageTrace]:
        """The last stage's trace, if this rank drives it."""
        return self.stages.get(self.n_stages - 1)

    def _run(self, first_form: str, last_form: str, eager: bool) -> None:
        for i, st in self.stages.items():
            form = (i == 0 and first_form == "loop", i == self.n_stages - 1 and last_form == "loop")
            st.graph(form) if eager else st.replay(form)

    def _write(self, p: torch.Tensor) -> None:
        if self.first is not None:
            self.first.write_packet(p)

    def _read(self) -> Optional[torch.Tensor]:
        return self.last.read_packet() if self.last is not None else None

    def _warm_up_and_capture(self) -> None:
        """Compile every form eagerly at the scratch rows (host -> loop at max_seq - 2, then loop -> host at
        max_seq - 1, which consumes the looped packet), then capture each."""
        self._write(packet(0, self.max_seq - 2))
        self._run("host", "loop", eager=True)
        self._read()
        self._run("loop", "host", eager=True)
        self._read()
        for st in self.stages.values():
            for f in st.forms():
                st.capture(f)

    def prefill(self, ids: list[int]) -> Optional[int]:
        """Feeds the prompt one token per step (positions ``pos ..``) -> the first generated token (``None`` on a rank
        without the last stage). The last prompt step also hands that token to stage 0 for ``generate``."""
        assert self.pos + len(ids) <= self.max_pos
        nxt = None
        for j, tok in enumerate(ids):
            self._write(packet(tok, self.pos))
            self._run("host", "loop" if j == len(ids) - 1 else "host", eager=False)
            nxt = self._read()
            self.pos += 1
        self.loop_pending = True
        return None if nxt is None else int(nxt[0])

    def generate(self, n: int, ahead: int = 32, on_token: Optional[Callable[[int, int], None]] = None) -> list[int]:
        """``n`` more tokens, the loop closed on device. Keeps up to ``ahead`` steps of traces posted beyond the
        token being read (``ahead`` < MAX_AHEAD: a posted step's output must fit the D2H FIFO). A rank without the
        last stage reads nothing: it posts all ``n`` steps (each parks on its receive) and returns ``[]``."""
        assert 0 < ahead <= MAX_AHEAD and self.pos + n <= self.max_pos
        assert self.loop_pending, "generate continues from prefill's (or the previous generate's) looped packet"
        if self.last is None:
            for _ in range(n):
                self._run("loop", "loop", eager=False)
            self.pos += n
            return []
        out: list[int] = []
        posted = 0
        while len(out) < n:
            while posted < n and posted - len(out) < ahead:
                self._run("loop", "loop", eager=False)
                posted += 1
            p = self.last.read_packet()
            assert int(p[1]) == self.pos + 1, f"packet position {int(p[1])} != {self.pos + 1}"
            self.pos += 1
            out.append(int(p[0]))
            if on_token is not None:
                on_token(len(out), int(p[0]))
        return out

    def drain(self) -> None:
        """Receives the outstanding looped packet on stage 0 (eagerly), so the last stage's send completes; then
        waits for this rank's stages to finish (on the other ranks, until stage 0's rank has drained)."""
        if self.loop_pending and self.first is not None and self.first.loop_recv is not None:
            ttnn.experimental.recv_direct_async(self.first.pkt, self.first.loop_recv)
        self.loop_pending = False
        for st in self.stages.values():
            ttnn.synchronize_device(st.stage.ctx.device)

    def release(self) -> None:
        self.drain()
        for st in self.stages.values():
            st.release()
