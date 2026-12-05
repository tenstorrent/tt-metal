# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced decode for the pipeline-parallel GLM-5.3-Flash: one ttnn trace per pipeline stage, chained by sockets
(after deepseek_v4_flash's traced decode).

A step's only host input is one int32 packet ``[token, pos, tail_start]`` (``DecodeInfo.packet``) and its only
host output is the next-token logits; everything in between runs inside the stage traces:

* host -> stage 0: the packet lands in a persistent L1 tensor -- written over an H2D PCIe socket and received in
  the trace (``recv_async_h2d``, ``host_input="h2d"``) like DeepSeek, or enqueued with ``copy_host_to_device_tensor``
  just ahead of stage 0's replay (``host_input="copy"``, the default, see below);
* each stage builds its position masks on device from the packet (``DecodeInfo.build``), runs its layers against
  fixed ``max_seq`` caches updated in place, and sends row 0 of its residual streams plus the packet to the next
  stage over a device-to-device socket (``send_direct_async`` / ``recv_direct_async``);
* the last stage all-gathers its vocab-sharded logits and streams them to the host over a D2H PCIe socket
  (``send_async_d2h``), where ``D2HSocket.read_tensor`` picks them up.

The host therefore only enqueues the packet and the eight ``execute_trace`` calls and reads the D2H socket: no
per-stage readback, upload or host hop between stages.

Platform notes (Wormhole Galaxy): the D2D sockets need a 2D fabric (they hang on ``FABRIC_1D``) and L1 buffers
(direct sends out of / into DRAM deliver zeros). The H2D socket delivers pages, but its acknowledgements to the
host never arrive here, so ``H2DSocket.write`` blocks once ``H2D_FIFO_PAGES`` packets are in flight -- the ttnn
H2D tests skip Wormhole B0 for the same reason. ``host_input="h2d"`` is therefore only usable for runs shorter
than the FIFO; the packet copy has no such limit and costs one small enqueue on stage 0's command queue.

Inside a stage the step runs one-token forms of every sublayer (after the Blackhole port, models/demos/blackhole/
glm53_flash): the residual streams packed 4 rows a token so mHC's read and write are tile matmuls (``decode_mhc.py``),
KDA as a single delta-rule update (``KDAPrefill.decode_step``), DSA through SDPA decode bounded by ``cur_pos`` with
in-place cache writes (``MLAPrefill.decode_traced``), the MoE as an indexed sparse matmul over the token's 8 experts
sliced over the stage's chips (``MoEEP.decode_forward``), one-tile-row matmul configs (``decode_mm``), 16-core norms
and a BFP8 LM head.

The step has two forms (``DecodeInfo.sparse``): below ``sparse_from`` (2,051) DSA's indexer keeps every token, so the
dense form skips it; from there on the sparse form runs the indexer. Each form is captured when first needed: the
first step of a form runs eagerly (compiling every program and taking the real step), any older traces having been
released first, then each stage's step is captured once. The decoder takes over a prefilled ``Session``: its caches are seeded from the session's states, after which
the session's own states are no longer advanced.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

import ttnn

from .common import PACKET_WIDTH, RM, DecodeInfo, sparse_from
from .decode_mhc import embed_rows, pack_streams, unpack_streams
from .model import DECODE_ROWS, Session, Stage

L1 = ttnn.L1_MEMORY_CONFIG
D2D_CORES = (ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))  # sender / receiver core of each stage-to-stage link
D2D_L1_BYTES = 16384
H2D_CORE = ttnn.CoreCoord(0, 2)
H2D_FIFO_PAGES = 64
D2H_CORE = ttnn.CoreCoord(0, 3)
D2H_FIFO_BYTES = 4032  # one pinned 4 KB host page minus the trailing bytes_acked counter
PCIE_ALIGNMENT = 64
# 1: the last stage picks the greedy token on device (ttnn.argmax over the gathered logits) and streams one 64 B page
# (the token id) instead of the fp32 logits (vocab x 4 B over 4 KB socket pages); read_logits() then returns a
# one-hot stand-in whose argmax is that token. Greedy decode only.
DEVICE_ARGMAX = os.environ.get("GLM_PP_DEVICE_ARGMAX", "0") not in ("0", "", "false")
ARGMAX_PAGE = PCIE_ALIGNMENT // 4  # uint32 ids per D2H page
REUSE_D2H = os.environ.get("GLM_PP_REUSE_D2H", "1") not in ("0", "", "false")


def d2h_page_plan(numel: int, elem_bytes: int, page_cap: int = D2H_FIFO_BYTES, align: int = PCIE_ALIGNMENT):
    """``(rows, cols)`` for streaming ``numel`` elements over a D2H socket: a row-major row is one socket page, so
    the widest PCIe-aligned row of at most ``page_cap`` bytes that divides the output."""
    for cols in range(min(numel, page_cap // elem_bytes), 0, -1):
        if numel % cols == 0 and (cols * elem_bytes) % align == 0:
            return numel // cols, cols
    raise ValueError(f"no {align} B-aligned page of at most {page_cap} B divides {numel} x {elem_bytes} B")


def _socket_pair(sender_mesh, receiver_mesh):
    """Directed rank-to-rank D2D socket pair between two 1 x tp stages."""
    connections = [
        ttnn.SocketConnection(ttnn.MeshCoreCoord(c, D2D_CORES[0]), ttnn.MeshCoreCoord(c, D2D_CORES[1]))
        for c in ttnn.MeshCoordinateRange(sender_mesh.shape)
    ]
    config = ttnn.SocketConfig(connections, ttnn.SocketMemoryConfig(ttnn.BufferType.L1, D2D_L1_BYTES))
    return ttnn.create_socket_pair(sender_mesh, receiver_mesh, config)


def _l1_zeros(ctx, shape, dtype, layout=RM):
    return ttnn.from_torch(
        torch.zeros(shape), dtype=dtype, layout=layout, device=ctx.device, memory_config=L1, mesh_mapper=ctx.replicate()
    )


class _StageTrace:
    def __init__(self, stage: Stage, states, max_seq: int, kpool: int, host_input: str):
        ctx = self.ctx = stage.ctx
        self.stage = stage
        self.host_input = host_input
        has_mla = any(not layer.is_kda for layer in stage.layers)
        self.info = DecodeInfo(ctx, max_seq, kpool, DECODE_ROWS, attention_masks=has_mla)
        self.caches = [layer.decode_cache(st, max_seq) for layer, st in zip(stage.layers, states)]
        self.width = stage.hc * stage.hidden
        self.pkt = _l1_zeros(ctx, (1, 1, 1, PACKET_WIDTH), ttnn.int32)  # stage 0: from the host; else from s - 1
        if not stage.first:
            self.streams_in = _l1_zeros(ctx, (1, 1, 1, self.width), ttnn.bfloat16)
        self.h2d = self.d2h = self.send = self.recv = None
        if stage.first and host_input == "h2d":
            self.h2d = ttnn.H2DSocket(
                ctx.device,
                ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), H2D_CORE),
                ttnn.BufferType.L1,
                H2D_FIFO_PAGES * PCIE_ALIGNMENT,
                ttnn.H2DMode.HOST_PUSH,
            )
            self.h2d.set_page_size(PACKET_WIDTH * 4)
        if stage.last:
            self.out_plan = (1, ARGMAX_PAGE) if DEVICE_ARGMAX else d2h_page_plan(stage.vocab, 4)
            # one D2H socket per stage for the model's lifetime: its pinned host FIFO comes out of the small hugepage
            # aux region, which a released decoder does not give back (a third decoder in one process exhausted it)
            if not REUSE_D2H or getattr(stage, "_d2h_socket", None) is None:
                stage._d2h_socket = ttnn.D2HSocket(
                    ctx.device, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), D2H_CORE), D2H_FIFO_BYTES
                )
            self.d2h = stage._d2h_socket
            self.d2h.set_page_size(self.out_plan[1] * 4)
        self.trace_id: Optional[int] = None

    # ---- the traced step ----------------------------------------------------------------------------------
    def _receive(self) -> ttnn.Tensor:
        """This step's packet and input streams, packed (bf16 TILE [1, 1, 32, D], see ``decode_mhc.py``)."""
        stage = self.stage
        if not stage.first:
            ttnn.experimental.recv_direct_async(self.streams_in, self.recv)
            ttnn.experimental.recv_direct_async(self.pkt, self.recv)
            return pack_streams(self.ctx, self.streams_in, stage.hc, stage.hidden)
        if self.h2d is not None:
            ttnn.experimental.recv_async_h2d(self.pkt, self.h2d)  # lands on rank 0 only
            if self.ctx.tp > 1:
                ttnn.copy(
                    ttnn.broadcast(self.pkt, ttnn.MeshCoordinate(0, 0), cluster_axis=1, topology=ttnn.Topology.Linear),
                    self.pkt,
                )
        e = ttnn.embedding(DecodeInfo.token(self.pkt), stage.embed, layout=RM, dtype=ttnn.bfloat16)  # [1, 1, D]
        return embed_rows(self.ctx, ttnn.reshape(e, (1, 1, 1, stage.hidden)), stage.hc, stage.hidden)

    def _graph(self) -> None:
        stage = self.stage
        streams = self._receive()
        self.info.build(self.pkt)
        for layer, cache in zip(stage.layers, self.caches):
            streams = layer.decode_step(streams, cache, self.info)
        if stage.last:
            lg = stage.logits_device_packed(streams)  # [1, 1, 1, V / tp] fp32
            lg = ttnn.all_gather(lg, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)
            if DEVICE_ARGMAX:
                idx = ttnn.argmax(ttnn.to_layout(lg, RM), dim=-1, keepdim=True)  # uint32 RM [1, 1, 1, 1]
                page = ttnn.concat([idx] * ARGMAX_PAGE, dim=-1)
                ttnn.experimental.send_async_d2h(ttnn.reshape(page, (1, ARGMAX_PAGE)), self.d2h)
                return
            rows, cols = self.out_plan
            out = ttnn.to_layout(ttnn.reshape(lg, (1, 1, rows, cols)), RM, memory_config=L1)
            ttnn.experimental.send_async_d2h(ttnn.reshape(out, (rows, cols)), self.d2h)
        else:
            row = unpack_streams(streams, stage.hc, stage.hidden, memory_config=L1)
            ttnn.experimental.send_direct_async(row, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)

    def run_eager(self) -> None:
        self._graph()

    def capture(self) -> None:
        device = self.ctx.device
        self.trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        self._graph()  # recorded, not executed
        ttnn.end_trace_capture(device, self.trace_id, cq_id=0)

    def replay(self) -> None:
        ttnn.execute_trace(self.ctx.device, self.trace_id, cq_id=0, blocking=False)

    # ---- host side ------------------------------------------------------------------------------------------
    def write_packet(self, packet: torch.Tensor) -> None:
        """Stage 0: hand this step's packet to the device (before its replay in ``copy`` mode)."""
        if self.h2d is not None:
            self.h2d.write_tensor(packet)
        else:
            host = ttnn.from_torch(packet, dtype=ttnn.int32, layout=RM, mesh_mapper=self.ctx.replicate())
            ttnn.copy_host_to_device_tensor(host, self.pkt)

    def read_logits(self) -> torch.Tensor:
        """Last stage: block until this step's logits are off the D2H socket -> fp32 [vocab]."""
        rows, cols = self.out_plan
        if DEVICE_ARGMAX:
            ids = torch.empty(rows, cols, dtype=torch.int32)
            self.d2h.read_tensor(ids)
            onehot = torch.zeros(self.stage.vocab, dtype=torch.float32)
            onehot[int(ids[0, 0])] = 1.0
            return onehot
        out = torch.empty(rows, cols, dtype=torch.float32)
        self.d2h.read_tensor(out)
        return out.reshape(-1)

    def release(self) -> None:
        if self.trace_id is not None:
            ttnn.release_trace(self.ctx.device, self.trace_id)
            self.trace_id = None

    def set_form(self, sparse: bool) -> None:
        """Switch the step's form (``DecodeInfo.sparse``); entering the sparse form seeds the DSA pooled caches."""
        self.info.sparse = sparse
        if sparse:
            for layer, cache in zip(self.stage.layers, self.caches):
                layer.enter_sparse(cache)


class TracedDecoder:
    """``decode(token) -> logits`` for one sequence, continuing ``session`` up to ``max_seq`` positions."""

    def __init__(self, model, session: Session, max_seq: int, host_input: str = "copy"):
        assert host_input in ("copy", "h2d"), host_input
        assert session.pos < max_seq, f"session already holds {session.pos} >= max_seq {max_seq} tokens"
        self.model = model
        self.kpool = model.cfg.index_kpool
        self.max_seq = max_seq
        self.host_input = host_input
        # every socket and persistent buffer is allocated before the first trace exists on any stage
        self.stages = [
            _StageTrace(stage, states, max_seq, self.kpool, host_input)
            for stage, states in zip(model.stages, session.states)
        ]
        for a, b in zip(self.stages, self.stages[1:]):
            a.send, b.recv = _socket_pair(a.ctx.device, b.ctx.device)
        session.states = None  # the caches now live here
        self.session = session
        self.sparse_from = sparse_from(model.cfg)
        self.form = None  # the captured form: "dense" or "sparse" (see DecodeInfo)
        self.steps = 0

    @property
    def pos(self) -> int:
        return self.session.pos

    def decode(self, token: int) -> torch.Tensor:
        """Append ``token`` at the current position -> fp32 logits [vocab] of the next token."""
        pos = self.session.pos
        assert pos < self.max_seq, f"decode position {pos} reached max_seq {self.max_seq}"
        if self.host_input == "h2d":
            assert self.steps < H2D_FIFO_PAGES, "H2D packets past the FIFO depth block on Wormhole (no host acks)"
        packet = DecodeInfo.packet(token, pos, self.kpool)
        first, last = self.stages[0], self.stages[-1]
        form = "sparse" if pos >= self.sparse_from else "dense"
        if form != self.form:
            # a new form (the first step, or the step where the DSA selection turns sparse): drop the old traces,
            # then an eager step JITs every program and takes this step -- every stage is issued before the output
            # is read so the stage-to-stage sends and receives pair up across devices -- and each stage captures
            for st in self.stages:
                st.release()
                st.set_form(form == "sparse")
            first.write_packet(packet)
            for st in self.stages:
                st.run_eager()
            logits = last.read_logits()
            for st in self.stages:
                st.capture()
            self.form = form
        else:
            if self.host_input == "copy":
                first.write_packet(packet)  # enqueued on stage 0's queue ahead of its replay
            for st in self.stages:
                st.replay()
            if self.host_input == "h2d":
                first.write_packet(packet)  # the replay is already parked on the in-trace receive
            logits = last.read_logits()
        self.steps += 1
        self.session.pos += 1
        self.session.tokens.append(int(token))
        return logits

    def release(self) -> None:
        for st in self.stages:
            st.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
