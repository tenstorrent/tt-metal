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

So ``generate`` needs no host input at all: the token loop closes on device, and the host posts the stage traces ahead
of time (``generate``: a bounded window of ``execute_trace`` calls, each parked on its in-trace receive) and only
reads tokens off the D2H socket. This replaces deepseek_v41_flash's H2D packet socket, which does not work on Wormhole
(``recv_async_h2d`` supports only HOST_PUSH, and a HOST_PUSH H2D round trip hangs on the first packet here).

The server closes the loop on the host instead (``submit`` / ``poll``, the ``host`` forms): each step's packet names its
conversation's cache slot (``attention.CacheSlots``) and may carry a request's sampling parameters
(:class:`~.sampler.CandidateSampler`), and nothing is left in flight when a reply stops.

Trace forms (each stage keeps one per role):
  stage 0 ``host``: the packet is copied in by the host before the replay (prompt tokens);
  stage 0 ``loop``: the packet is received from the last stage (generation);
  last    ``host``: the next packet goes to the host only (prompt tokens before the last);
  last    ``loop``: the next packet goes to the host and back to stage 0 (the last prompt token, and generation);
  the stage with the LM head, built with ``sampling``: ``host`` again, its tokens sampled rather than the argmax.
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

import os
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tt.common import (
    DRAM,
    RM,
    TL,
    TPContext,
    WeightLoader,
    row_mem,
    row_norm,
    to_row,
    verify_mem,
)
from models.experimental.glm53.tt.decode.attention import (
    VERIFY_TOKENS,
    CacheSlots,
    DecodeStep,
    IndexerState,
    VerifyStep,
)
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer, flush
from models.experimental.glm53.tt.decode.sampler import CandidateSampler
from models.experimental.glm53.tt.sampling import SamplingParams

L1 = ttnn.L1_MEMORY_CONFIG
TILE = 32
PACKET = 32  # int32 slots: [token, pos, 0 ...] -- one 128 B socket page (the block verify step's in / out, B_*); the
# last one of an in-packet names the conversation's cache slot (attention.CacheSlots.PACKET_SLOT)
D2D_CORES = (ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))  # sender / receiver core of each stage link
D2D_L1_BYTES = 16384
D2H_CORE = ttnn.CoreCoord(0, 3)
D2H_FIFO_BYTES = 4032  # one pinned 4 KB host page minus the trailing bytes_acked counter
MAX_AHEAD = D2H_FIFO_BYTES // (PACKET * 4) - 1  # generation steps the host may lag the device by
# The LM head's weight dtype (GLM53_LM_HEAD_DTYPE: bf4, the default, as deepseek_v41_flash's head -- half the bytes
# of bf8, the head ~1.0 -> ~0.73 ms on a TP8 column and the same greedy tokens over the full model -- or bf8), streamed
# by each of the main model's and the MTP head's LM head matmuls
LM_HEAD_DTYPE = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[os.environ.get("GLM53_LM_HEAD_DTYPE", "bf4")]


# The MTP verify step's packet (``GLM53_MTP``: two tokens per step). In: ``[t, pos, draft, force, e, e_valid, ...]`` --
# rows ``t`` at ``pos`` and ``draft`` at ``pos + 1``; ``force`` accepts the draft whatever the model says (a prompt step,
# whose draft is the next prompt token); ``e`` (with ``e_valid``) the token at ``pos + 2`` when known (the prompt's),
# for the MTP head's second row. Out: the next step's in-packet in slots 0 .. 5 (``[next, next_pos, draft, 0, 0, 0]``)
# and what this step committed: ``y0`` (the token at ``pos + 1``), ``y1`` (at ``pos + 2``), ``acc`` (y1 is valid).
V_TOK, V_POS, V_DRAFT, V_FORCE, V_E, V_E_VALID, V_Y0, V_Y1, V_ACC = range(9)


def verify_packet(token: int, pos: int, draft: int, force: bool = False, e: Optional[int] = None) -> torch.Tensor:
    p = torch.zeros(1, 1, 1, PACKET, dtype=torch.int32)
    p[0, 0, 0, V_TOK], p[0, 0, 0, V_POS], p[0, 0, 0, V_DRAFT], p[0, 0, 0, V_FORCE] = token, pos, draft, int(force)
    if e is not None:
        p[0, 0, 0, V_E], p[0, 0, 0, V_E_VALID] = e, 1
    return p


# The block verify step's packet (``GLM53_SPEC=block``: T = ``block`` tokens a step, the bonus token and K = T - 1
# drafts, e.g. DFlash 2's 7). In: ``[t, pos, d_1 .. d_K, n_force]`` -- rows ``t`` at ``pos`` and ``d_j`` at ``pos + j``;
# the first ``n_force`` drafts are accepted whatever the model says (prompt tokens). Out: the next step's in-packet in
# slots ``0 .. B_NFORCE`` (``[next, next_pos, the drafter's K drafts, 0]``) and what this step computed: ``y_0 ..
# y_{T-1}`` (row r's argmax, the token at ``pos + r + 1``) from ``B_Y`` and ``n`` (drafts accepted: the longest prefix
# with ``d_{j+1} == y_j`` or forced) at ``B_NACC``. The step commits ``y_0 .. y_n``; ``next = y_n`` at ``pos + n + 1``.
B_TOK, B_POS, B_DRAFT = 0, 1, 2
BLOCK_MAX = 8  # tokens a block step: the MQA query's 64 rows at 8 heads a chip, the packet's slots
B_NFORCE = B_DRAFT + BLOCK_MAX - 1
B_Y = 16
B_NACC = B_Y + BLOCK_MAX


def block_packet(tokens: list[int], pos: int, n_force: int = 0, block: int = BLOCK_MAX) -> torch.Tensor:
    """``tokens[0]`` at ``pos`` and ``tokens[1:]`` (at most ``block - 1``; the rest 0) as drafts, the first ``n_force``
    of them forced."""
    assert 1 <= len(tokens) <= block <= BLOCK_MAX and 0 <= n_force <= len(tokens) - 1
    p = torch.zeros(1, 1, 1, PACKET, dtype=torch.int32)
    p[0, 0, 0, B_TOK], p[0, 0, 0, B_POS], p[0, 0, 0, B_NFORCE] = int(tokens[0]), int(pos), int(n_force)
    for j, t in enumerate(tokens[1:]):
        p[0, 0, 0, B_DRAFT + j] = int(t)
    return p


def packet(token: int, pos: int, next_token: int = 0) -> torch.Tensor:
    """``[token, pos, next_token, 0 ...]``: ``next_token`` (a prompt step's next prompt token) feeds the MTP head."""
    p = torch.zeros(1, 1, 1, PACKET, dtype=torch.int32)
    p[0, 0, 0, 0], p[0, 0, 0, 1], p[0, 0, 0, 2] = int(token), int(pos), int(next_token)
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
    (``last``). ``model_src`` is the checkpoint's :class:`~models.experimental.glm53.tt.weights.ModelSource`.

    ``mtp_next``: the MTP head runs on the next stage (a :class:`GLM53MTPStage`, the pipeline's tail) instead of this
    one. This last model stage then sends it the final-normed hidden state, the step's packet and the head's verdict
    (``head_for_mtp`` / ``head_for_mtp_verify``) rather than emitting the next packet itself."""

    is_mtp_stage = False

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
        mtp_src=None,
        verify: bool = False,
        mtp_next: bool = False,
        block: int = 0,
        drafter: bool = False,
        taps=None,
        drafter_next: bool = False,
        moe_service=None,
        slots: int = 1,
        sampling: bool = False,
    ):
        """``slots``: the conversations the caches hold, ``max_seq`` rows each. ``sampling``: the stage with the LM head
        can also sample its tokens. ``moe_service`` (a :class:`~.persistent_moe.MoEService`): the MoE layers it serves
        run on it (requested over D2D sockets from this stage's mesh), the rest in the stage.
        ``block``: the block verify step (``B_*``) with that many tokens a step instead of the MTP one;
        ``drafter`` (the last model stage, block steps with ``taps``): the DFlash 2 drafter on this stage
        (:func:`build_drafter`) makes the next step's drafts (:meth:`next_packet_block`), else
        they are 0 (only a prompt's forced drafts are accepted then). ``taps`` (a
        :class:`~.dflash2.DFlash2Taps`, block steps with a drafter): this stage adds its target layers' terms
        to the drafter's running ``acc``, which every model stage passes on; ``drafter_next``: the last model stage,
        the drafter on the next (:class:`GLM53DFlashStage`, the pipeline's tail)."""
        assert slots == 1 or taps is None, "the DFlash 2 drafter's cache holds one conversation"
        assert not mtp_next or (last and mtp_src is None), "mtp_next: the last model stage, its MTP head on the next"
        assert not block or (2 <= block <= BLOCK_MAX and not mtp_next and mtp_src is None), "block: no MTP head"
        assert not drafter or (block and last and taps is not None and not drafter_next), "drafter: the last stage's"
        self.block, self.drafter, self.taps, self.drafter_next = block, None, taps, drafter_next
        assert not drafter_next or (block and last and taps is not None), "drafter_next: a block step's last stage"
        verify = verify or bool(block)
        self.ctx, self.cfg, self.first, self.last = ctx, cfg, first, last
        self.mtp_next = mtp_next
        self.tail = last and not mtp_next and not drafter_next  # emits the next packet (D2H, the token loop)
        self.verify = verify  # a verify step (the MTP's two tokens, or ``block``) instead of the one-token step
        self.verify_tokens = block or (VERIFY_TOKENS if verify else 0)
        self.hidden = cfg.hidden_size
        self.layer_ids = layer_ids
        self.layers: list[GLM53DecoderLayer] = []
        built: dict[int, object] = {}  # layer -> the indexer source it offers later layers
        # a shared first layer reuses a full layer on an earlier stage: mirror its indexer state, fed each step from the
        # previous stage (which then forwards IndexerState.flat with the hidden row)
        self.mirror: Optional[IndexerState] = None
        if not cfg.owns_indexer(layer_ids[0]):
            self.mirror = IndexerState(ctx, cfg, max_seq, slots)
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
                verify=self.verify_tokens or False,
                moe_service=moe_service,
                slots=slots,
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
        self.cache_slots = CacheSlots(ctx, max_seq, slots) if slots > 1 else None
        self.sampler: Optional[CandidateSampler] = None
        self.sample = False  # the form graph() is building draws its tokens with the sampler
        if first:
            self.embed = load("embed", model_src.embedding, layout=RM)  # [V, D] bf16 RM, replicated
        if last:
            self.final_norm = load("norm", lambda: model_src.final_norm().float().reshape(1, 1, 1, -1))
            # [D, V / tp] per chip, interleaved: the 72-core 1D matmul (~1.3 ms) beats the 12-core DRAM-sharded one
            # (~2.3 ms, compute bound at 101 output tiles per core)
            self.lm_head = load("lm_head", lambda: model_src.lm_head().t(), dtype=LM_HEAD_DTYPE, shard_dim=-1)
            self.vocab_local = self.lm_head.shape[-1]
            self.vocab_offset, _ = argmax_constants(ctx, self.vocab_local)
            if sampling:
                self.sampler = CandidateSampler(ctx, self.vocab_local, self.vocab_offset, self.verify_tokens or 1)
        # the MTP head (layer 78) on the last stage: drafts the token after the one the LM head picks
        self.mtp = None
        if last and mtp_src is not None:
            from models.experimental.glm53.tt.decode.mtp import GLM53MTP

            self.mtp = GLM53MTP(
                ctx,
                cfg,
                mtp_src,
                model_src,
                cache_dir,
                max_seq=max_seq,
                verify=verify,
                moe_service=moe_service,
                slots=slots,
            )
        assert block or not verify or not self.tail or self.mtp is not None, "the verify step drafts with the MTP head"
        if moe_service is not None and verify:
            from models.experimental.glm53.tt.decode.persistent_moe import link_prefetch

            n = link_prefetch(self.layers + ([self.mtp.layer] if self.mtp is not None else []))
            logger.info(f"stage {layer_ids[0]}-{layer_ids[-1]}: {n} layers' attention weights prefetched into L1")
        if block and last:
            k = block - 1
            # row r's index (fp32 TILE [1, 1, 1, T]): the accept logic's one-hot / forced-draft masks
            iota = lambda n: ttnn.from_torch(
                torch.arange(n, dtype=torch.float32).reshape(1, 1, 1, n),
                dtype=ttnn.float32,
                layout=TL,
                device=ctx.device,
                memory_config=DRAM,
                mesh_mapper=ctx.replicate(),
            )
            self.iota_t, self.iota_k = iota(block), iota(k)
        if drafter:
            embed = self.embed if first else load("embed", model_src.embedding, layout=RM)
            self.drafter = build_drafter(ctx, embed, self.lm_head, cache_dir, max_seq=max_seq, block=block)

    def pick_tokens(self, lg: ttnn.Tensor, rows: int) -> list[ttnn.Tensor]:
        """The token each of the logits' ``rows`` rows gives ([1, 1, 1, 1] int32 RM): the argmax, or in the ``sample``
        form a draw."""
        if self.sample:
            return self.sampler(ttnn.slice(lg, (0, 0, 0, 0), (1, 1, rows, self.vocab_local)))
        return [
            vocab_sharded_argmax(
                self.ctx, ttnn.slice(lg, (0, 0, r, 0), (1, 1, r + 1, self.vocab_local)), self.vocab_offset
            )
            for r in range(rows)
        ]

    def embed_token(self, pkt: ttnn.Tensor) -> ttnn.Tensor:
        """The packet's token -> its embedding as the residual row (:func:`~..common.row_mem`)."""
        tok = ttnn.reshape(ttnn.typecast(ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, 1)), ttnn.uint32), (1, 1))
        e = ttnn.reshape(ttnn.embedding(tok, self.embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, self.hidden))
        return ttnn.to_memory_config(e, row_mem(self.ctx, self.hidden))

    def embed_tokens_verify(self, pkt: ttnn.Tensor, tokens: int = 2) -> ttnn.Tensor:
        """The verify packet's T tokens (slot 0, then the drafts from slot 2: ``V_TOK`` / ``V_DRAFT``, ``B_TOK`` /
        ``B_DRAFT ..``) -> their embeddings as the verify residual stream [1, 1, T, D] in [T, 32] tiles
        (:func:`~..common.verify_mem`), tiled straight into it."""
        assert V_TOK == B_TOK == 0 and V_DRAFT == B_DRAFT == 2
        tok = ttnn.concat(
            [ttnn.slice(pkt, (0, 0, 0, 0), (1, 1, 1, 1)), ttnn.slice(pkt, (0, 0, 0, 2), (1, 1, 1, 1 + tokens))],
            dim=3,
        )
        idx = ttnn.reshape(ttnn.typecast(tok, ttnn.uint32), (1, tokens))
        e = ttnn.reshape(ttnn.embedding(idx, self.embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, tokens, self.hidden))
        return ttnn.tilize(e, tile=ttnn.Tile([tokens, 32]), memory_config=verify_mem(self.ctx, self.hidden, tokens))

    def run_layers_block(self, x: ttnn.Tensor, step: VerifyStep, acc: Optional[ttnn.Tensor]):
        """``run_layers_verify`` adding each target layer's tap (the residual after it, ``x + pending``) to the
        drafter's ``acc`` -> ``(x, pending, acc)``."""
        assert self.mirror is None, "TODO: the indexer mirror for the verify step"
        pending = None
        for layer in self.layers:
            x, pending = layer.forward_verify(x, pending, step)
            if layer.layer_idx in self.taps.index:
                # x += pending in place (the stream's [T, 32] tiles take no eltwise add); the next layer gets none
                flush(x, pending, layer.input_norm, layer.eps)
                pending = None
                acc = self.taps.add(acc, x, layer.layer_idx)
        return x, pending, acc

    def run_layers_verify(self, x: ttnn.Tensor, step: VerifyStep) -> tuple[ttnn.Tensor, Optional[ttnn.Tensor]]:
        """``run_layers`` for the verify step's residual stream (``forward_verify``)."""
        assert self.mirror is None, "TODO: the indexer mirror for the verify step"
        pending = None
        for layer in self.layers:
            x, pending = layer.forward_verify(x, pending, step)
        return x, pending

    def next_packet_verify(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], pkt: ttnn.Tensor, zeros: ttnn.Tensor, step: VerifyStep
    ) -> ttnn.Tensor:
        """Last stage of a verify step: final norm of both rows -> LM head -> per-row argmax ``y0`` (the token at
        ``pos + 1``), ``y1`` (at ``pos + 2``); accept the draft when ``force`` or ``y0 == draft``; the MTP head on both
        rows drafts the token after each; the next packet (see ``V_*``), [1, 1, 1, PACKET] int32 RM in L1. ``zeros`` is
        [1, 1, 1, PACKET] int32 zeros. Accepted: ``[y1, pos + 2, row 1's draft]``; rejected: ``[y0, pos + 1, row 0's]``.
        """
        h, y, acc, nxt, nxt_pos, m0, m1 = self._verify_head(x, pending, pkt, step)
        dr = self.mtp.forward_verify(h, [m0, m1], step, self.lm_head, self.vocab_offset)
        draft = ttnn.where(acc, _f32(dr[1]), _f32(dr[0]))
        return ttnn.concat(
            [_i32(nxt), _i32(nxt_pos), _i32(draft), _zeros(zeros, 3), y[0], y[1], _i32(acc), _zeros(zeros, PACKET - 9)],
            dim=3,
            memory_config=L1,
        )

    def head_for_mtp_verify(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], pkt: ttnn.Tensor, zeros: ttnn.Tensor, step: VerifyStep
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``next_packet_verify`` up to the MTP head, for an MTP stage next (``mtp_next``) -> ``(h, mid)``: the
        final-normed rows (the verify stream's layout) and the half-built packet ``[next, next_pos, 0, m0, m1, 0, y0,
        y1, acc, 0 ...]`` -- the MTP rows' tokens in slots 3 / 4, which :meth:`GLM53MTPStage.next_packet_verify` turns
        into the draft (and zeroes)."""
        h, y, acc, nxt, nxt_pos, m0, m1 = self._verify_head(x, pending, pkt, step)
        z = _zeros(zeros, 1)
        mid = ttnn.concat(
            [_i32(nxt), _i32(nxt_pos), z, _i32(m0), _i32(m1), z, y[0], y[1], _i32(acc), _zeros(zeros, PACKET - 9)],
            dim=3,
            memory_config=L1,
        )
        return h, mid

    def next_packet_block(
        self,
        x: ttnn.Tensor,
        pending: Optional[ttnn.Tensor],
        pkt: ttnn.Tensor,
        zeros: ttnn.Tensor,
        step: VerifyStep,
        acc: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """Tail stage of a block verify step: final norm of the T rows -> LM head -> per-row argmax ``y``; ``n`` the
        drafts accepted (the longest prefix of ``d_{j+1} == y_j`` or ``j < n_force``: a cumulative count of misses
        that is still 0); ``next = y_n`` (a one-hot dot) at ``pos + n + 1``; this stage's drafter's next drafts
        from the step's ``acc`` (without one, 0). ->
        the next packet (``B_*``), [1, 1, 1, PACKET] int32 RM in L1."""
        ctx, t = self.ctx, step.tokens
        k = t - 1
        h_rm = row_norm(x, self.final_norm, self.cfg.rms_norm_eps, residual=pending)  # [1, 1, T, D] RM DRAM
        lg = ttnn.matmul(ttnn.to_layout(h_rm, TL), self.lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        y = self.pick_tokens(lg, t)
        y_rm = ttnn.concat(y, dim=3)  # [1, 1, 1, T] int32 RM
        n, nxt, nxt_pos = block_accept(y_rm, pkt, self.iota_k, self.iota_t)
        if self.drafter is not None:
            new = self.drafter.draft(acc, _slot_f32(pkt, B_POS), _i32(nxt), nxt_pos)  # [1, 1, 1, K] int32 RM
        else:
            new = _zeros(zeros, k)
        return ttnn.concat(
            [
                _i32(nxt),
                _i32(nxt_pos),
                new,
                _zeros(zeros, B_Y - B_DRAFT - k),  # the unused draft slots and n_force = 0
                y_rm,
                _zeros(zeros, BLOCK_MAX - t),
                _i32(n),
                _zeros(zeros, PACKET - B_NACC - 1),
            ],
            dim=3,
            memory_config=L1,
        )

    def _verify_head(self, x, pending, pkt, step: VerifyStep):
        """The verify step's final norm, LM head and verdict -> ``(h, y, acc, next, next_pos, m0, m1)``: ``h`` the
        final-normed rows in the verify stream's layout, ``y`` the per-row argmax (int32 RM), and the rest fp32 TILE
        [1, 1, 1, 1] -- ``acc`` the draft accepted, ``next`` / ``next_pos`` the next step's first token and position,
        ``m0`` / ``m1`` the tokens the MTP head's two rows take."""
        ctx, t, d = self.ctx, step.tokens, self.hidden
        h = row_norm(
            x, self.final_norm, self.cfg.rms_norm_eps, residual=pending, memory_config=verify_mem(ctx, d, t), layout=TL
        )
        h_rm = row_norm(x, self.final_norm, self.cfg.rms_norm_eps)  # [1, 1, T, D] RM DRAM, the LM head's input
        lg = ttnn.matmul(ttnn.to_layout(h_rm, TL), self.lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        y = self.pick_tokens(lg, t)
        f = lambda i: _slot_f32(pkt, i)
        y0, y1 = _f32(y[0]), _f32(y[1])
        draft_in = f(V_DRAFT)
        acc = ttnn.logical_or(f(V_FORCE), ttnn.eq(y0, draft_in))  # 1.0 / 0.0
        nxt = ttnn.where(acc, y1, y0)
        nxt_pos = ttnn.add(ttnn.add(f(V_POS), 1.0), acc)
        # the MTP rows' tokens: at pos + 1 the draft if accepted (== y0 unless forced), else y0; at pos + 2 the known
        # prompt token, else y1
        m0 = ttnn.where(acc, draft_in, y0)
        m1 = ttnn.where(f(V_E_VALID), f(V_E), y1)
        return h, y, acc, nxt, nxt_pos, m0, m1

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
        self,
        x: ttnn.Tensor,
        pending: Optional[ttnn.Tensor],
        pkt: ttnn.Tensor,
        zeros: ttnn.Tensor,
        step: Optional[DecodeStep] = None,
        mtp_from_packet: bool = False,
    ) -> ttnn.Tensor:
        """Last stage: final norm -> LM head -> argmax; ``[argmax, pos + 1, 0 ...]`` int32 RM in L1. With the MTP
        head, ``[argmax, pos + 1, draft, 0 ...]``: the draft of the token after ``argmax``, from ``argmax`` -- or, with
        ``mtp_from_packet`` (prompt steps, whose next token is known), from the packet's slot 2, which the host fills
        with the next prompt token.

        The argmax is two-level: each chip takes the max of its vocab shard and its (global) index, one all-gather
        swaps the ``tp`` pairs, and the first chip holding the largest max wins -- the global argmax with its
        first-index tie-break, without gathering the logits. ``zeros`` is [1, 1, 1, PACKET] int32."""
        h, tok, nxt = self._head(x, pending, pkt)
        if self.mtp is None:
            return ttnn.concat([tok, nxt, _zeros(zeros, PACKET - 2)], dim=3, memory_config=L1)
        mtp_tok = _slot(pkt, 2) if mtp_from_packet else tok
        draft = self.mtp.forward(h, mtp_tok, step, self.lm_head, self.vocab_offset)
        return ttnn.concat([tok, nxt, draft, _zeros(zeros, PACKET - 3)], dim=3, memory_config=L1)

    def head_for_mtp(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], pkt: ttnn.Tensor, zeros: ttnn.Tensor
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``next_packet`` up to the MTP head, for an MTP stage next (``mtp_next``) -> ``(h_row, mid)``: the
        final-normed hidden state as a [1, 1, 1, D] RM row in L1 (interleaved, for the socket) and ``[argmax, pos + 1,
        0 ...]``, which :meth:`GLM53MTPStage.next_packet` completes with the draft."""
        h, tok, nxt = self._head(x, pending, pkt)
        h_row = ttnn.to_memory_config(to_row(self.ctx, h), L1)
        return h_row, ttnn.concat([tok, nxt, _zeros(zeros, PACKET - 2)], dim=3, memory_config=L1)

    def _head(self, x, pending, pkt):
        """Final norm -> LM head -> argmax -> ``(h, argmax, pos + 1)``: ``h`` [1, 1, 32, D] TILE (row 0), the other two
        [1, 1, 1, 1] int32 RM."""
        ctx = self.ctx
        h = row_norm(x, self.final_norm, self.cfg.rms_norm_eps, residual=pending, layout=TL)  # [1, 1, 1(32), D]
        lg = ttnn.matmul(h, self.lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)  # [1, 1, 32, V / tp]
        (tok,) = self.pick_tokens(lg, 1)  # row 0
        nxt = _i32(ttnn.add(_slot_f32(pkt, 1), 1.0))
        return h, tok, nxt


def block_accept(y_rm: ttnn.Tensor, pkt: ttnn.Tensor, iota_k: ttnn.Tensor, iota_t: ttnn.Tensor):
    """A block step's verdict on device: ``y_rm`` the rows' argmax [1, 1, 1, T] int32 RM, ``pkt`` the step's packet
    (``B_*``), ``iota_k`` / ``iota_t`` ``[0 .. K - 1]`` / ``[0 .. T - 1]`` fp32 TILE -> ``(n, next, next_pos)`` fp32
    TILE [1, 1, 1, 1]: ``n`` the longest prefix of drafts with ``d_{j+1} == y_j`` or ``j < n_force`` (the cumulative
    count of misses still 0), ``next = y_n`` (a one-hot dot), ``next_pos = pos + n + 1``."""
    k = iota_k.shape[-1]
    yf = ttnn.typecast(ttnn.to_layout(y_rm, TL), ttnn.float32)  # exact below 2^24
    drafts = ttnn.typecast(
        ttnn.to_layout(ttnn.slice(pkt, (0, 0, 0, B_DRAFT), (1, 1, 1, B_DRAFT + k)), TL), ttnn.float32
    )
    hit = ttnn.eq(ttnn.slice(yf, (0, 0, 0, 0), (1, 1, 1, k)), drafts)
    forced = ttnn.lt(iota_k, _slot_f32(pkt, B_NFORCE))
    miss = ttnn.rsub(ttnn.logical_or(hit, forced), 1.0)  # 1.0 where draft j + 1 is rejected
    ok = ttnn.eq(ttnn.cumsum(miss, dim=3), 0.0)  # still in the accepted prefix
    n = ttnn.sum(ok, dim=3, keepdim=True)  # [1, 1, 1, 1]
    nxt = ttnn.sum(ttnn.multiply(ttnn.eq(iota_t, n), yf), dim=3, keepdim=True)
    nxt_pos = ttnn.add(ttnn.add(_slot_f32(pkt, B_POS), 1.0), n)
    return n, nxt, nxt_pos


def _slot(pkt: ttnn.Tensor, i: int) -> ttnn.Tensor:
    """Slot ``i`` of a packet, [1, 1, 1, 1] int32 RM."""
    return ttnn.slice(pkt, (0, 0, 0, i), (1, 1, 1, i + 1))


def _f32(v: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 1, 1, 1] int32 RM -> fp32 TILE (exact below 2^24)."""
    return ttnn.typecast(ttnn.to_layout(v, TL), ttnn.float32)


def _slot_f32(pkt: ttnn.Tensor, i: int) -> ttnn.Tensor:
    return _f32(_slot(pkt, i))


def _i32(v: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 1, 1, 1] fp32 TILE -> int32 RM."""
    return ttnn.to_layout(ttnn.typecast(v, ttnn.int32), RM)


def _zeros(zeros: ttnn.Tensor, n: int) -> ttnn.Tensor:
    """The first ``n`` of a [1, 1, 1, PACKET] int32 zeros row."""
    return ttnn.slice(zeros, (0, 0, 0, 0), (1, 1, 1, n))


class GLM53MTPStage:
    """The MTP head (layer 78) alone on the pipeline's last stage, after the model's last stage (built with
    ``mtp_next``): it receives that stage's final-normed hidden state, the step's packet and the head's half-built next
    packet, drafts with :class:`~.mtp.GLM53MTP`, and emits the next packet (to the host, and back to stage 0) exactly
    as a last stage holding the MTP head would. It holds its own copy of the LM head (the MTP's head is the model's)
    and the RoPE tables for its layer's step."""

    is_mtp_stage = True
    first, last, tail, mtp_next = False, True, True, False
    mirror = export = sampler = None

    def __init__(
        self,
        ctx: TPContext,
        cfg,
        mtp_src,
        model_src,
        cache_dir,
        *,
        max_seq: int,
        verify: bool = False,
        moe_service=None,
        slots: int = 1,
    ):
        from models.experimental.glm53.tt.decode.mtp import GLM53MTP

        self.ctx, self.cfg, self.verify = ctx, cfg, verify
        self.verify_tokens, self.block = (VERIFY_TOKENS if verify else 0), 0
        self.hidden = cfg.hidden_size
        self.layer_ids = [cfg.mtp_layer_idx]
        self.layers: list[GLM53DecoderLayer] = []
        load = WeightLoader(ctx, cache_dir, "model")
        self.tables = DecodeStep.rope_tables(ctx, cfg, max_seq)
        self.cache_slots = CacheSlots(ctx, max_seq, slots) if slots > 1 else None
        self.lm_head = load("lm_head", lambda: model_src.lm_head().t(), dtype=LM_HEAD_DTYPE, shard_dim=-1)
        self.vocab_local = self.lm_head.shape[-1]
        self.vocab_offset, _ = argmax_constants(ctx, self.vocab_local)
        self.mtp = GLM53MTP(
            ctx,
            cfg,
            mtp_src,
            model_src,
            cache_dir,
            max_seq=max_seq,
            verify=verify,
            moe_service=moe_service,
            slots=slots,
        )
        self.layers.append(self.mtp.layer)

    def next_packet(
        self, h_row: ttnn.Tensor, pkt: ttnn.Tensor, mid: ttnn.Tensor, zeros: ttnn.Tensor, mtp_from_packet: bool
    ) -> ttnn.Tensor:
        """The one-token step: ``mid`` ``[argmax, pos + 1, 0 ...]`` from the model's last stage -> ``[argmax, pos + 1,
        draft, 0 ...]`` (see :meth:`GLM53DecodeStage.next_packet`), the MTP layer run at the step's position."""
        step = DecodeStep.from_packet(self.cfg, pkt, self.tables, self.cache_slots)
        mtp_tok = _slot(pkt, 2) if mtp_from_packet else _slot(mid, 0)
        draft = self.mtp.forward(h_row, mtp_tok, step, self.lm_head, self.vocab_offset)
        return ttnn.concat(
            [ttnn.slice(mid, (0, 0, 0, 0), (1, 1, 1, 2)), draft, _zeros(zeros, PACKET - 3)], dim=3, memory_config=L1
        )

    def next_packet_verify(self, h: ttnn.Tensor, pkt: ttnn.Tensor, mid: ttnn.Tensor, zeros: ttnn.Tensor) -> ttnn.Tensor:
        """The verify step: ``mid`` from :meth:`GLM53DecodeStage.head_for_mtp_verify` -> the verify packet (``V_*``),
        as :meth:`GLM53DecodeStage.next_packet_verify` builds it."""
        step = VerifyStep.from_packet(self.cfg, pkt, self.tables, slots=self.cache_slots)
        dr = self.mtp.forward_verify(h, [_slot_f32(mid, 3), _slot_f32(mid, 4)], step, self.lm_head, self.vocab_offset)
        draft = ttnn.where(_slot_f32(mid, V_ACC), _f32(dr[1]), _f32(dr[0]))
        return ttnn.concat(
            [
                ttnn.slice(mid, (0, 0, 0, 0), (1, 1, 1, 2)),
                _i32(draft),
                _zeros(zeros, 3),
                ttnn.slice(mid, (0, 0, 0, 6), (1, 1, 1, PACKET)),
            ],
            dim=3,
            memory_config=L1,
        )


def build_drafter(ctx: TPContext, embed, lm_head, cache_dir, *, max_seq: int, block: int, drafter_path=None):
    """The DFlash 2 drafter on ``ctx``'s stage, for block steps of ``block`` tokens, on the stage's ``embed`` and
    ``lm_head`` (the target's)."""
    from models.experimental.glm53.tt.decode.dflash2 import DFlash2Drafter

    dcfg, w = DFlash2Drafter.load_weights(drafter_path)
    return DFlash2Drafter(ctx, dcfg, w, embed, lm_head, lm_head.shape[-1], cache_dir, max_seq=max_seq, step_rows=block)


class GLM53DFlashStage:
    """The DFlash 2 drafter alone on the pipeline's last stage, after the model's last stage (built with
    ``drafter_next``) in a block verify pipeline: it receives the step's packet, the model's half-built next packet
    (``B_*`` without the drafts) and the drafter's ``acc`` (the step's rows through ``fc``, summed over the model
    stages), writes the rows' context and drafts the next step's tokens (:class:`~.dflash2.DFlash2Drafter`), and
    emits the next packet. It holds the target's embedding (the block's rows) and LM head (its logits)."""

    is_mtp_stage, is_draft_stage = False, True
    first, last, tail, mtp_next, drafter_next = False, True, True, False, False
    mirror = export = taps = sampler = None
    verify = True

    def __init__(
        self, ctx: TPContext, cfg, model_src, cache_dir, *, max_seq: int, block: int = BLOCK_MAX, drafter_path=None
    ):
        self.ctx, self.cfg, self.block, self.verify_tokens = ctx, cfg, block, block
        self.hidden = cfg.hidden_size
        self.layers: list = []
        self.layer_ids: list[int] = []
        load = WeightLoader(ctx, cache_dir, "model")
        self.tables = DecodeStep.rope_tables(ctx, cfg, max_seq)
        embed = load("embed", model_src.embedding, layout=RM)
        lm_head = load("lm_head", lambda: model_src.lm_head().t(), dtype=LM_HEAD_DTYPE, shard_dim=-1)
        self.drafter = build_drafter(
            ctx, embed, lm_head, cache_dir, max_seq=max_seq, block=block, drafter_path=drafter_path
        )

    def next_packet(self, pkt: ttnn.Tensor, mid: ttnn.Tensor, acc: ttnn.Tensor) -> ttnn.Tensor:
        """``mid`` ``[next, next_pos, 0 x K, 0, ..., y, n, ...]`` -> the same with the drafter's K drafts."""
        k = self.block - 1
        drafts = self.drafter.draft(acc, _slot_f32(pkt, B_POS), _slot(mid, B_TOK), _slot_f32(mid, B_POS))
        return ttnn.concat(
            [
                ttnn.slice(mid, (0, 0, 0, 0), (1, 1, 1, B_DRAFT)),
                drafts,
                ttnn.slice(mid, (0, 0, 0, B_DRAFT + k), (1, 1, 1, PACKET)),
            ],
            dim=3,
            memory_config=L1,
        )


class _StageTrace:
    """One stage's traced step in its two forms (see the module docstring)."""

    def __init__(self, stage: GLM53DecodeStage):
        self.stage = stage
        ctx = stage.ctx
        self.verify = stage.verify
        self.pkt = _l1_zeros(ctx, (1, 1, 1, PACKET), ttnn.int32)  # this step's packet
        self.is_draft = getattr(stage, "is_draft_stage", False)
        # a block pipeline with a drafter stage: the drafter's running acc, received as [1, 1, T, D] RM
        carry = self.is_draft or getattr(stage, "taps", None) is not None
        self.acc_in = (
            _l1_zeros(ctx, (1, 1, stage.verify_tokens, stage.hidden), ttnn.bfloat16)
            if carry and not stage.first
            else None
        )
        if stage.first or self.is_draft:
            self.row_in = None
        elif self.verify:  # the verify residual stream, received in its own layout (the layers update it in place)
            t, d = stage.verify_tokens, stage.hidden
            self.row_in = ttnn.from_torch(
                torch.zeros(1, 1, t, d),
                dtype=ttnn.bfloat16,
                layout=TL,
                tile=ttnn.Tile([t, 32]),
                device=ctx.device,
                memory_config=verify_mem(ctx, d, t),
                mesh_mapper=ctx.replicate(),
            )
        else:
            self.row_in = _l1_zeros(ctx, (1, 1, 1, stage.hidden), ttnn.bfloat16)
        # the packet builders slice what they need of one zeros row
        self.zeros = _l1_zeros(ctx, (1, 1, 1, PACKET), ttnn.int32) if stage.last else None
        # an MTP stage: the model's last stage's half-built next packet (row_in is its final-normed hidden state)
        self.mid = _l1_zeros(ctx, (1, 1, 1, PACKET), ttnn.int32) if stage.is_mtp_stage or self.is_draft else None
        self.idx_in = None if stage.mirror is None else _l1_zeros(ctx, (1, 1, 1, stage.mirror.width), ttnn.bfloat16)
        self.d2h = None
        if stage.tail:
            self.d2h = ttnn.D2HSocket(
                ctx.device, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), D2H_CORE), D2H_FIFO_BYTES
            )
            self.d2h.set_page_size(PACKET * 4)
        self.send = self.recv = None  # to / from the next / previous stage
        self.loop_send = self.loop_recv = None  # last -> first (the token loop)
        self.trace: dict[tuple[bool, bool, bool], int] = {}

    def graph(self, form: tuple[bool, bool, bool]) -> None:
        """One step: receive, run the layers, send. ``form = (recv_loop, send_loop, sample)``: whether stage 0 takes
        its packet from the last stage (else the host wrote it), whether the last stage sends the next packet back to
        stage 0 (see the module docstring), and whether the LM head's tokens are sampled. A single-stage pipeline uses
        both halves."""
        recv_loop, send_loop, sample = form
        st = self.stage
        st.sample = sample
        if self.is_draft:
            return self._graph_draft(send_loop)
        if st.is_mtp_stage:
            return self._graph_mtp(send_loop)
        if self.verify:
            return self._graph_verify(recv_loop, send_loop)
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
        step = DecodeStep.from_packet(st.cfg, self.pkt, st.tables, st.cache_slots)
        x, pending = st.run_layers(x, step, self.idx_in)
        if st.mtp_next:  # the MTP stage finishes the packet: hand it the hidden state, the packet and the head's half
            h_row, mid = st.head_for_mtp(x, pending, self.pkt, self.zeros)
            self._send_to_mtp(h_row, mid)
        elif st.last:
            nxt = st.next_packet(x, pending, self.pkt, self.zeros, step, mtp_from_packet=not send_loop)
            self._emit(nxt, send_loop)
        else:
            last_layer = st.layers[-1]
            flush(x, pending, last_layer.input_norm, last_layer.eps)
            row = ttnn.to_memory_config(x, L1)  # the residual row, interleaved for the socket
            ttnn.experimental.send_direct_async(row, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)
            if st.export is not None:
                ttnn.experimental.send_direct_async(st.export.flat, self.send)

    def _graph_verify(self, recv_loop: bool, send_loop: bool) -> None:
        """``graph`` for the MTP verify step: the residual stream is the two token rows in [2, 32] tiles
        (:func:`~..common.verify_mem`), sent and received in that layout; the last stage accepts / rejects the draft
        and emits the verify packet (``V_*``)."""
        st = self.stage
        acc = None
        if st.first:
            if recv_loop and self.loop_recv is not None:
                ttnn.experimental.recv_direct_async(self.pkt, self.loop_recv)
            x = st.embed_tokens_verify(self.pkt, st.verify_tokens)
        else:
            ttnn.experimental.recv_direct_async(self.row_in, self.recv)
            ttnn.experimental.recv_direct_async(self.pkt, self.recv)
            if self.acc_in is not None:
                ttnn.experimental.recv_direct_async(self.acc_in, self.recv)
                acc = ttnn.to_layout(self.acc_in, TL, memory_config=DRAM)  # a copy: acc_in is the next receive's
            x = self.row_in
        step = VerifyStep.from_packet(st.cfg, self.pkt, st.tables, tokens=st.verify_tokens, slots=st.cache_slots)
        if st.taps is not None:
            x, pending, acc = st.run_layers_block(x, step, acc)
            assert acc is not None, "the drafter's acc starts on a stage holding a target layer"
            if st.drafter is None:
                acc_rm = ttnn.to_memory_config(ttnn.to_layout(acc, RM), L1)  # [1, 1, T, D] RM, for the socket
        else:
            x, pending = st.run_layers_verify(x, step)
        if st.block and st.last and st.drafter_next:  # the drafter stage completes the packet
            mid = st.next_packet_block(x, pending, self.pkt, self.zeros, step)
            ttnn.experimental.send_direct_async(self.pkt, self.send)
            ttnn.experimental.send_direct_async(mid, self.send)
            ttnn.experimental.send_direct_async(acc_rm, self.send)
        elif st.block and st.last:
            self._emit(st.next_packet_block(x, pending, self.pkt, self.zeros, step, acc), send_loop)
        elif st.mtp_next:
            h, mid = st.head_for_mtp_verify(x, pending, self.pkt, self.zeros, step)
            self._send_to_mtp(h, mid)
        elif st.last:
            nxt = st.next_packet_verify(x, pending, self.pkt, self.zeros, step)
            self._emit(nxt, send_loop)
        else:
            last_layer = st.layers[-1]
            flush(x, pending, last_layer.input_norm, last_layer.eps)
            ttnn.experimental.send_direct_async(x, self.send)
            ttnn.experimental.send_direct_async(self.pkt, self.send)
            if st.taps is not None:
                ttnn.experimental.send_direct_async(acc_rm, self.send)

    def _graph_draft(self, send_loop: bool) -> None:
        """``graph`` for a :class:`GLM53DFlashStage`: receive the step's packet, the model's half-built next packet
        and the drafter's acc (as the last model stage sends them), draft, emit the next packet."""
        st = self.stage
        ttnn.experimental.recv_direct_async(self.pkt, self.recv)
        ttnn.experimental.recv_direct_async(self.mid, self.recv)
        ttnn.experimental.recv_direct_async(self.acc_in, self.recv)
        acc = ttnn.to_layout(self.acc_in, TL, memory_config=DRAM)
        self._emit(st.next_packet(self.pkt, self.mid, acc), send_loop)

    def _graph_mtp(self, send_loop: bool) -> None:
        """``graph`` for a :class:`GLM53MTPStage`: receive the model's last stage's final-normed hidden state, the step's
        packet and its half-built next packet (as :meth:`_send_to_mtp` sends them), draft, emit the next packet."""
        st = self.stage
        ttnn.experimental.recv_direct_async(self.row_in, self.recv)
        ttnn.experimental.recv_direct_async(self.pkt, self.recv)
        ttnn.experimental.recv_direct_async(self.mid, self.recv)
        if self.verify:
            nxt = st.next_packet_verify(self.row_in, self.pkt, self.mid, self.zeros)
        else:
            nxt = st.next_packet(self.row_in, self.pkt, self.mid, self.zeros, mtp_from_packet=not send_loop)
        self._emit(nxt, send_loop)

    def _send_to_mtp(self, h: ttnn.Tensor, mid: ttnn.Tensor) -> None:
        """The model's last stage (``mtp_next``) -> the MTP stage: the hidden state, this step's packet, the half."""
        ttnn.experimental.send_direct_async(h, self.send)
        ttnn.experimental.send_direct_async(self.pkt, self.send)
        ttnn.experimental.send_direct_async(mid, self.send)

    def _emit(self, nxt: ttnn.Tensor, send_loop: bool) -> None:
        """The pipeline's tail: the next packet to the host and (``send_loop``) back to stage 0."""
        ttnn.experimental.send_async_d2h(ttnn.reshape(nxt, (1, PACKET)), self.d2h)
        if send_loop:
            if self.loop_send is None:  # single stage (no fabric link to itself): the next step's packet in place
                ttnn.copy(nxt, self.pkt)
            else:
                ttnn.experimental.send_direct_async(nxt, self.loop_send)

    def forms(self) -> list[tuple[bool, bool, bool]]:
        """The forms this stage is ever run in."""
        recv = [False, True] if self.stage.first else [False]
        send = [False, True] if self.stage.tail else [False]
        forms = [(r, s, False) for r in recv for s in send]
        return forms + ([(False, False, True)] if self.stage.sampler is not None else [])

    def capture(self, form: tuple[bool, bool, bool]) -> None:
        device = self.stage.ctx.device
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        self.graph(form)  # recorded, not executed
        ttnn.end_trace_capture(device, tid, cq_id=0)
        self.trace[form] = tid

    def replay(self, form: tuple[bool, bool, bool]) -> None:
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


@dataclass
class StepResult:
    """What a :meth:`GLM53TracedDecoder.submit` step gave."""

    tokens: list[int]  # the ones it committed past its forced ones, in order; the last is not in the cache yet
    drafts: list[int]  # guesses at the tokens after them, for the next step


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

    def __init__(
        self,
        stages: list[GLM53DecodeStage],
        max_seq: int,
        stage_ranks: Optional[list[int]] = None,
        slots: int = 1,
        sampling: bool = False,
    ):
        """``slots`` and ``sampling`` as the stages were built (the same on every rank)."""
        if stage_ranks is None:
            stage_ranks, rank = [0] * len(stages), 0
        else:
            rank = int(ttnn.distributed_context_get_rank())
        self.rank, self.stage_ranks = rank, list(stage_ranks)
        # A rank's stages need not be consecutive (e.g. stage 0 and the last ones on rank 0, the middle on rank 1, so
        # the token loop and the host's packets stay on one host): each stage is its own submesh with its own command
        # queue and every receive waits on device, so a rank posts its stages' steps in pipeline order and none blocks.
        mine = [i for i, r in enumerate(self.stage_ranks) if r == rank]
        assert len(mine) == len(stages), f"rank {rank} drives stages {mine}, but was given {len(stages)}"
        n = len(self.stage_ranks)
        for i, st in zip(mine, stages):
            assert st.first == (i == 0) and st.tail == (i == n - 1), f"stage {i}: first / last flags"
            assert not st.mtp_next or i == n - 2, f"stage {i}: mtp_next on a stage other than the one before the last"
            if st.mtp_next and self.stage_ranks[n - 1] == rank:
                assert stages[mine.index(n - 1)].is_mtp_stage, f"stage {i}: mtp_next, but the last stage has no MTP"
        self.n_stages = n
        self.stages = {i: _StageTrace(s) for i, s in zip(mine, stages)}  # global stage index -> trace
        self.verify = stages[0].verify  # speculative decode: the MTP's two tokens a step (V_*) or a block (B_*)
        self.block = stages[0].block  # block verify: tokens a step (0: not)
        assert all(s.verify == self.verify and s.block == self.block for s in stages), "every stage runs the same step"
        self.max_seq, self.slots, self.sampling = max_seq, slots, sampling
        self.per_step = self.block or (2 if self.verify else 1)  # tokens a step feeds, and may commit
        self.inflight: deque[tuple[int, int]] = deque()  # submitted steps not polled yet: (position, forced tokens)
        # the warm-up's scratch rows (slot 0's): max_seq - 2 / - 1 (a verify step of T tokens: max_seq - 2T .. - 1)
        self.max_pos = max_seq - 2 * (self.block or (2 if self.verify else 1))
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
        # with the MTP head: position -> the token there (prompt and generated) and -> the draft made for it
        self.tokens: dict[int, int] = {}
        self.drafts: dict[int, int] = {}
        self.verify_steps = self.verify_accepted = 0  # generation steps and drafts accepted (verify)
        self.accept_hist = [0] * (BLOCK_MAX + 1)  # block steps by drafts accepted
        self._warm_up_and_capture()

    @property
    def first(self) -> Optional[_StageTrace]:
        """Stage 0's trace, if this rank drives it."""
        return self.stages.get(0)

    @property
    def last(self) -> Optional[_StageTrace]:
        """The last stage's trace, if this rank drives it."""
        return self.stages.get(self.n_stages - 1)

    @property
    def head(self) -> Optional[_StageTrace]:
        """The trace of the stage that samples (the LM head's), if this rank drives it."""
        return next((st for st in self.stages.values() if st.stage.sampler is not None), None)

    def _run(self, first_form: str, last_form: str, eager: bool, sample: bool = False) -> None:
        for i, st in self.stages.items():
            form = (
                i == 0 and first_form == "loop",
                i == self.n_stages - 1 and last_form == "loop",
                sample and st.stage.sampler is not None,
            )
            st.graph(form) if eager else st.replay(form)

    def _write(self, p: torch.Tensor) -> None:
        if self.first is not None:
            self.first.write_packet(p)

    def _read(self) -> Optional[torch.Tensor]:
        return self.last.read_packet() if self.last is not None else None

    def _scratch_packet(self) -> torch.Tensor:
        """A step at the scratch rows, every draft forced: what it computes nothing reads."""
        if self.block:
            return block_packet([0] * self.block, self.max_pos, n_force=self.block - 1, block=self.block)
        return verify_packet(0, self.max_pos, 0, force=True) if self.verify else packet(0, self.max_pos)

    def _warm_up_and_capture(self) -> None:
        """Compile every form eagerly at the scratch rows (host -> loop at ``max_pos``, then loop -> host right after
        it, which consumes the looped packet; then the sampled form), then capture each."""
        self._write(self._scratch_packet())
        self._run("host", "loop", eager=True)
        self._read()
        self._run("loop", "host", eager=True)
        self._read()
        if self.sampling:
            self._write(self._scratch_packet())
            if self.head is not None:
                self.head.stage.sampler.write(SamplingParams(temperature=1.0, seed=0), 0)
            self._run("host", "host", eager=True, sample=True)
            self._read()
        for st in self.stages.values():
            for f in st.forms():
                st.capture(f)

    def prefill(self, ids: list[int]) -> Optional[int]:
        """Feeds the prompt one token per step (positions ``pos ..``) -> the first generated token (``None`` on a rank
        without the last stage). The last prompt step also hands that token to stage 0 for ``generate``.

        The verify step takes the prompt two tokens a step (the second as a forced draft), and an odd prompt's last
        token alone; its last step may commit two tokens, the second kept for ``generate`` (``self.ready``)."""
        assert self.pos + len(ids) <= self.max_pos
        if self.block:
            return self._prefill_block(ids)
        if self.verify:
            return self._prefill_verify(ids)
        nxt = None
        for j, tok in enumerate(ids):
            self._write(packet(tok, self.pos, ids[j + 1] if j + 1 < len(ids) else 0))
            self._run("host", "loop" if j == len(ids) - 1 else "host", eager=False)
            nxt = self._read()
            self.tokens[self.pos] = tok
            if nxt is not None:
                self._record(nxt)
            self.pos += 1
        self.loop_pending = True
        return None if nxt is None else int(nxt[0])

    def _prefill_verify(self, ids: list[int]) -> Optional[int]:
        big, base = len(ids), self.pos
        out = None
        self.ready: list[int] = []  # tokens committed past the one prefill returns, for generate
        j = 0
        while j + 1 < big:  # pairs (j, j + 1), the second forced
            last = j + 2 >= big
            e = ids[j + 2] if j + 2 < big else None
            self._write(verify_packet(ids[j], base + j, ids[j + 1], force=True, e=e))
            self._run("host", "loop" if last else "host", eager=False)
            out = self._read()
            self.tokens[base + j], self.tokens[base + j + 1] = ids[j], ids[j + 1]
            j += 2
        if j == big - 1:  # an odd prompt's last token alone (any draft: verification is exact)
            self._write(verify_packet(ids[j], base + j, 0))
            self._run("host", "loop", eager=False)
            out = self._read()
            self.tokens[base + j] = ids[j]
        self.loop_pending = True
        if out is None:  # a rank without the last stage: it cannot see whether the last step committed two
            self.pos = base + big
            return None
        got = self._commit_verify(out, prefill_forced=big % 2 == 0)
        self.pos = int(out[V_POS])  # the next step's position: the last committed token's
        first, self.ready = got[0], got[1:]
        return first

    def _prefill_block(self, ids: list[int]) -> Optional[int]:
        """The prompt ``block`` tokens a step (the bonus and the rest as forced drafts; the last chunk may be shorter,
        its free draft slots 0 -- verified like any draft). The last step commits ``y_f .. y_n`` past the prompt (``f``
        its forced drafts): the first is returned, the rest kept for ``generate`` (``ready``)."""
        base, out, f = self.pos, None, 0
        self.ready = []
        for j in range(0, len(ids), self.block):
            chunk = ids[j : j + self.block]
            last = j + self.block >= len(ids)
            f = len(chunk) - 1
            self._write(block_packet(chunk, base + j, n_force=f, block=self.block))
            self._run("host", "loop" if last else "host", eager=False)
            out = self._read()
            for i, t in enumerate(chunk):
                self.tokens[base + j + i] = t
        self.loop_pending = True
        if out is None:
            self.pos = base + len(ids)
            return None
        got = self._commit_block(out, forced=f)[f:]  # y_0 .. y_{f-1}: the model's guesses at forced prompt tokens
        self.pos = int(out[B_POS])
        first, self.ready = got[0], got[1:]
        return first

    def _commit_block(self, p: torch.Tensor, forced: int = 0) -> list[int]:
        """A block step's output packet -> ``y_0 .. y_n`` (recorded in ``tokens`` past the first ``forced``: those are
        the model's guesses at forced prompt tokens) and the next step's drafts (``drafts``)."""
        n = int(p[B_NACC])
        q = int(p[B_POS]) - 1 - n  # the step's own position
        got = [int(p[B_Y + i]) for i in range(n + 1)]
        for i, t in enumerate(got[forced:], start=forced):
            self.tokens[q + 1 + i] = t
        for j in range(self.block - 1):
            self.drafts[int(p[B_POS]) + 1 + j] = int(p[B_DRAFT + j])
        return got

    def _commit_verify(self, p: torch.Tensor, prefill_forced: bool = False) -> list[int]:
        """A verify step's output packet -> the tokens it committed (positions recorded in ``tokens``): ``y0`` at the
        step's ``pos + 1`` (not for a forced prompt pair, whose ``pos + 1`` is a prompt token) and ``y1`` at
        ``pos + 2`` when the draft was accepted."""
        acc = int(p[V_ACC])
        q = int(p[V_POS]) - 1 - acc  # the step's own position
        got = []
        if not prefill_forced:
            self.tokens[q + 1] = int(p[V_Y0])
            got.append(int(p[V_Y0]))
        if acc:
            self.tokens[q + 2] = int(p[V_Y1])
            got.append(int(p[V_Y1]))
        self.drafts[int(p[V_POS]) + 1] = int(p[V_DRAFT])  # the MTP's guess at the next step's pos + 1
        return got

    def _generate_verify(self, n: int, ahead: int, on_token) -> list[int]:
        """``generate`` for the verify step: each step commits one or two tokens. On one rank, steps are posted while
        the ones outstanding could still be needed (each commits at least one token). Across ranks only the last
        stage's rank sees the tokens, so every rank posts ``n`` steps (at least ``n`` tokens) and the last reads them
        all; ``seconds_to_n`` is the time to the ``n``-th token (the steps past it are not part of it)."""
        import time

        t0 = time.perf_counter()
        self.seconds_to_n = None
        multi_rank = len(set(self.stage_ranks)) > 1
        if self.last is None:
            for _ in range(n):
                self._run("loop", "loop", eager=False)
            return []
        out: list[int] = list(self.ready)
        self.ready = []
        posted = read = 0
        # the steps to post in all: n across ranks; on one rank, as many as could still be needed
        target = (lambda: n) if multi_rank else (lambda: read + max(n - len(out), 0))
        while True:
            while posted - read < ahead and posted < target():
                self._run("loop", "loop", eager=False)
                posted += 1
            if read == posted:
                break
            got = self.read_step()
            read += 1
            for t in got:
                out.append(t)
                if on_token is not None:
                    on_token(len(out), t)
            if self.seconds_to_n is None and len(out) >= n:
                self.seconds_to_n = time.perf_counter() - t0
        assert posted == read
        self.ready = out[n:]  # a last step's second token beyond n: the next generate's first
        return out[:n]

    def generate(
        self, n: int, ahead: int = MAX_AHEAD, on_token: Optional[Callable[[int, int], None]] = None
    ) -> list[int]:
        """``n`` more tokens, the loop closed on device. Keeps up to ``ahead`` steps of traces posted beyond the
        token being read (``ahead`` < MAX_AHEAD: a posted step's output must fit the D2H FIFO). A rank without the
        last stage reads nothing: it posts all ``n`` steps (each parks on its receive) and returns ``[]``."""
        assert 0 < ahead <= MAX_AHEAD and self.pos + n <= self.max_pos
        assert self.loop_pending, "generate continues from prefill's (or the previous generate's) looped packet"
        if self.verify:
            return self._generate_verify(n, ahead, on_token)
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
            (t,) = self.read_step()
            out.append(t)
            if on_token is not None:
                on_token(len(out), t)
        return out

    # The step API (``demo/server.py``): the caller closes the token loop, so it decides everything about each step --
    # which conversation, which tokens, how to sample -- and none is posted before its tokens are known. Only the rank
    # driving the first and the last stage submits and polls; the others ``post`` as many steps, ahead of time if they
    # like: a posted step waits on its receive and is the same whatever the step turns out to be.

    def submit(
        self,
        tokens: list[int],
        pos: int,
        *,
        forced: int = 0,
        following: Optional[int] = None,
        slot: int = 0,
        sampling: Optional[SamplingParams] = None,
    ) -> None:
        """Posts one step: ``tokens[0]`` at position ``pos`` of slot ``slot``'s conversation, whose cache holds
        everything below ``pos``, and the rest (at most ``per_step`` in all) after it: the first ``forced`` of them
        known (a prompt's), the others drafts to check. ``following``: the prompt token after them, for the MTP
        head. ``sampling`` (with a seed): draw the tokens; without it, or when greedy, they are the argmax. Steps may be
        submitted before earlier ones are polled as long as their tokens do not depend on them."""
        assert not self.loop_pending, "a looped packet is outstanding (prefill / generate)"
        assert self.first is not None and self.last is not None, "submit on the rank of the first and last stages"
        assert 0 <= slot < self.slots and 0 <= forced < len(tokens) <= self.per_step, (slot, forced, len(tokens))
        assert 0 <= pos <= self.max_pos and len(self.inflight) < MAX_AHEAD, (pos, len(self.inflight))
        if self.block:
            p = block_packet(tokens, pos, n_force=forced, block=self.block)
        elif self.verify:
            p = verify_packet(tokens[0], pos, tokens[1] if len(tokens) > 1 else 0, force=forced > 0, e=following)
        else:
            p = packet(tokens[0], pos, following or 0)
        p[0, 0, 0, CacheSlots.PACKET_SLOT] = slot
        sample = sampling is not None and not sampling.is_greedy
        # each write waits, on its stage's command queue, for the steps already posted there
        if sample:
            assert self.head is not None, "built without sampling, or another rank drives the LM head"
            self.head.stage.sampler.write(sampling, pos + 1)
        self._write(p)
        self._run("host", "host", eager=False, sample=sample)
        self.inflight.append((pos, forced))

    def post(self, n: int) -> None:
        """This rank's part of the next ``n`` steps the first stage's rank submits."""
        for _ in range(n):
            self._run("host", "host", eager=False)

    def poll(self) -> StepResult:
        """Waits for the oldest submitted step."""
        pos, forced = self.inflight.popleft()
        p = self._read().tolist()
        if self.block:
            got, drafts = p[B_Y : B_Y + p[B_NACC] + 1], p[B_DRAFT : B_DRAFT + self.block - 1]
        elif self.verify:
            got, drafts = [p[V_Y0], p[V_Y1]][: 1 + p[V_ACC]], [p[V_DRAFT]]
        else:
            got, drafts = p[:1], []
        assert p[1] == pos + len(got), f"a step at {pos} committed {len(got)} tokens, but its next is at {p[1]}"
        return StepResult(got[forced:], drafts)

    def flush(self, posted: int) -> None:
        """Before the ranks stop: polls what is in flight, then runs ``posted`` steps the other ranks have posted and
        none has used, at the scratch rows, so no stage is left waiting for a packet."""
        while self.inflight:
            self.poll()
        for _ in range(posted):
            self._write(self._scratch_packet())
            self._run("host", "host", eager=False)
            self._read()

    def read_step(self) -> list[int]:
        """The tokens ``generate``'s next posted step committed (the rank driving the last stage only): one, or with the
        verify step one or two. ``pos`` becomes the last committed token's position, the next step's."""
        p = self.last.read_packet()
        if self.block:
            n = int(p[B_NACC])
            self.verify_steps += 1
            self.verify_accepted += n
            self.accept_hist[n] += 1
            q = int(p[B_POS]) - 1 - n
            assert q == self.pos, f"block packet position {q} != {self.pos}"
            got = self._commit_block(p)
            self.pos = int(p[B_POS])
            return got
        if not self.verify:
            assert int(p[1]) == self.pos + 1, f"packet position {int(p[1])} != {self.pos + 1}"
            self._record(p)
            self.pos += 1
            return [int(p[0])]
        acc = int(p[V_ACC])
        self.verify_steps += 1
        self.verify_accepted += acc
        q = int(p[V_POS]) - 1 - acc
        assert q == self.pos, f"verify packet position {q} != {self.pos}"
        got = self._commit_verify(p)
        self.pos = int(p[V_POS])
        return got

    def _record(self, p: torch.Tensor) -> None:
        """A step's output packet ``[t, pos, draft]``: ``t`` is the token at ``pos``, ``draft`` the MTP's guess at
        ``pos + 1``."""
        pos = int(p[1])
        self.tokens[pos] = int(p[0])
        if self.last.stage.mtp is not None:
            self.drafts[pos + 1] = int(p[2])

    def mtp_acceptance(self, start: int = 0, end: Optional[int] = None) -> tuple[int, int]:
        """``(drafts matching the token later produced, drafts checked)`` over positions ``[start, end)``."""
        end = self.pos + 1 if end is None else end
        hits = [self.drafts[q] == self.tokens[q] for q in range(start, end) if q in self.drafts and q in self.tokens]
        return sum(hits), len(hits)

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
