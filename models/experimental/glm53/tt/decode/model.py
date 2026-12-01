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
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

import ttnn
from models.experimental.glm53.tt.common import DRAM, RM, TL, TPContext, WeightLoader
from models.experimental.glm53.tt.decode.attention import DecodeStep, IndexerState
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer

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


def socket_pair(sender_mesh, receiver_mesh):
    """Rank-to-rank D2D socket pair between two ``1 x tp`` stages (L1 FIFOs: sends out of DRAM deliver zeros)."""
    connections = [
        ttnn.SocketConnection(ttnn.MeshCoreCoord(c, D2D_CORES[0]), ttnn.MeshCoreCoord(c, D2D_CORES[1]))
        for c in ttnn.MeshCoordinateRange(sender_mesh.shape)
    ]
    config = ttnn.SocketConfig(connections, ttnn.SocketMemoryConfig(ttnn.BufferType.L1, D2D_L1_BYTES))
    return ttnn.create_socket_pair(sender_mesh, receiver_mesh, config)


def _l1_zeros(ctx: TPContext, shape, dtype) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.zeros(shape), dtype=dtype, layout=RM, device=ctx.device, memory_config=L1, mesh_mapper=ctx.replicate()
    )


class GLM53DecodeStage:
    """The layers ``layer_ids`` on one ``1 x tp`` stage, plus the embedding (``first``) and the final norm / LM head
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
            self.lm_head = load(
                "lm_head", lambda: model_src.lm_head().t(), dtype=ttnn.bfloat8_b, shard_dim=-1
            )  # [D, V / tp] per chip

    def embed_token(self, pkt: ttnn.Tensor) -> ttnn.Tensor:
        """The packet's token -> its embedding, bf16 TILE [1, 1, 32, D] (row 0)."""
        tok = ttnn.reshape(ttnn.typecast(ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, 1)), ttnn.uint32), (1, 1))
        e = ttnn.reshape(ttnn.embedding(tok, self.embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, self.hidden))
        return ttnn.to_layout(ttnn.pad(e, [(0, 0), (0, 0), (0, TILE - 1), (0, 0)], 0.0), TL, memory_config=DRAM)

    def run_layers(self, x: ttnn.Tensor, step: DecodeStep, idx_in: Optional[ttnn.Tensor] = None) -> ttnn.Tensor:
        if self.mirror is not None:
            self.mirror.ingest(idx_in, step)
        for layer in self.layers:
            x = layer.forward(x, step)
        return x

    def next_packet(self, x: ttnn.Tensor, pkt: ttnn.Tensor, zeros: ttnn.Tensor) -> ttnn.Tensor:
        """Last stage: final norm -> LM head -> all-gathered logits -> argmax; ``[argmax, pos + 1, 0 ...]`` int32 RM
        in L1."""
        ctx = self.ctx
        h = ttnn.rms_norm(x, epsilon=self.cfg.rms_norm_eps, weight=self.final_norm, compute_kernel_config=ctx.hifi4)
        lg = ttnn.matmul(h, self.lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)  # [1, 1, 32, V / tp]
        if ctx.tp > 1:
            lg = ttnn.all_gather(lg, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=DRAM)
        lg = ttnn.to_layout(ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, lg.shape[-1])), RM, memory_config=DRAM)
        tok = ttnn.typecast(ttnn.argmax(lg, dim=3, keepdim=True), ttnn.int32)  # [1, 1, 1, 1]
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
        self.trace: dict[str, int] = {}

    def graph(self, form: str) -> None:
        """One step: receive, run the layers, send. ``form``: ``host`` or ``loop`` (see the module docstring)."""
        st = self.stage
        if st.first:
            if form == "loop":
                ttnn.experimental.recv_direct_async(self.pkt, self.loop_recv)
            x = st.embed_token(self.pkt)
        else:
            ttnn.experimental.recv_direct_async(self.row_in, self.recv)
            ttnn.experimental.recv_direct_async(self.pkt, self.recv)
            if self.idx_in is not None:
                ttnn.experimental.recv_direct_async(self.idx_in, self.recv)
            x = ttnn.to_layout(
                ttnn.pad(self.row_in, [(0, 0), (0, 0), (0, TILE - 1), (0, 0)], 0.0), TL, memory_config=DRAM
            )
        step = DecodeStep.from_packet(st.cfg, self.pkt, st.tables)
        x = st.run_layers(x, step, self.idx_in)
        if st.last:
            nxt = st.next_packet(x, self.pkt, self.zeros)
            ttnn.experimental.send_async_d2h(ttnn.reshape(nxt, (1, PACKET)), self.d2h)
            if form == "loop":
                ttnn.experimental.send_direct_async(nxt, self.loop_send)
        else:
            row = ttnn.to_layout(ttnn.slice(x, (0, 0, 0, 0), (1, 1, 1, st.hidden)), RM, memory_config=L1)
            ttnn.experimental.send_direct_async(row, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)
            if st.export is not None:
                ttnn.experimental.send_direct_async(st.export.flat, self.send)

    def capture(self, form: str) -> None:
        device = self.stage.ctx.device
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        self.graph(form)  # recorded, not executed
        ttnn.end_trace_capture(device, tid, cq_id=0)
        self.trace[form] = tid

    def replay(self, form: str) -> None:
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
    loop on device, traces posted ahead) over ``stages`` (:class:`GLM53DecodeStage`, in pipeline order)."""

    def __init__(self, stages: list[GLM53DecodeStage], max_seq: int):
        assert stages[0].first and stages[-1].last
        self.stages = [_StageTrace(s) for s in stages]
        self.max_seq = max_seq
        self.max_pos = max_seq - 2  # max_seq - 2 / - 1 are the warm-up's scratch rows
        # every socket and persistent buffer exists before the first trace on any stage
        for a, b in zip(self.stages, self.stages[1:]):
            a.send, b.recv = socket_pair(a.stage.ctx.device, b.stage.ctx.device)
        first, last = self.stages[0], self.stages[-1]
        last.loop_send, first.loop_recv = socket_pair(last.stage.ctx.device, first.stage.ctx.device)
        self.pos = 0
        # A ``loop`` step on the last stage sends the next packet back to stage 0, and that send only completes once
        # stage 0 receives it: after prefill / generate one such packet is outstanding (generate continues from it).
        # ``release`` drains it, or the last stage's program never finishes and closing the mesh hangs.
        self.loop_pending = False
        self._warm_up_and_capture()

    @property
    def first(self) -> _StageTrace:
        return self.stages[0]

    @property
    def last(self) -> _StageTrace:
        return self.stages[-1]

    def _run(self, first_form: str, last_form: str, eager: bool) -> None:
        for i, st in enumerate(self.stages):
            form = first_form if i == 0 else (last_form if i == len(self.stages) - 1 else "host")
            st.graph(form) if eager else st.replay(form)

    def _warm_up_and_capture(self) -> None:
        """Compile every form eagerly at the scratch rows (host -> loop at max_seq - 2, then loop -> host at
        max_seq - 1, which consumes the looped packet), then capture each."""
        self.first.write_packet(packet(0, self.max_seq - 2))
        self._run("host", "loop", eager=True)
        self.last.read_packet()
        self._run("loop", "host", eager=True)
        self.last.read_packet()
        for st in self.stages:
            forms = ["host", "loop"] if (st.stage.first or st.stage.last) else ["host"]
            for f in forms:
                st.capture(f)

    def prefill(self, ids: list[int]) -> int:
        """Feeds the prompt one token per step (positions ``pos ..``) -> the first generated token. The last prompt
        step also hands that token to stage 0 for ``generate``."""
        assert self.pos + len(ids) <= self.max_pos
        nxt = None
        for j, tok in enumerate(ids):
            self.first.write_packet(packet(tok, self.pos))
            self._run("host", "loop" if j == len(ids) - 1 else "host", eager=False)
            nxt = self.last.read_packet()
            self.pos += 1
        self.loop_pending = True
        return int(nxt[0])

    def generate(self, n: int, ahead: int = 32, on_token: Optional[Callable[[int, int], None]] = None) -> list[int]:
        """``n`` more tokens, the loop closed on device. Keeps up to ``ahead`` steps of traces posted beyond the
        token being read (``ahead`` < MAX_AHEAD: a posted step's output must fit the D2H FIFO)."""
        assert 0 < ahead <= MAX_AHEAD and self.pos + n <= self.max_pos
        assert self.loop_pending, "generate continues from prefill's (or the previous generate's) looped packet"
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
        """Receives the outstanding looped packet on stage 0 (eagerly), so the last stage's send completes."""
        if self.loop_pending:
            ttnn.experimental.recv_direct_async(self.first.pkt, self.first.loop_recv)
            ttnn.synchronize_device(self.first.stage.ctx.device)
            self.loop_pending = False

    def release(self) -> None:
        self.drain()
        for st in self.stages:
            st.release()
