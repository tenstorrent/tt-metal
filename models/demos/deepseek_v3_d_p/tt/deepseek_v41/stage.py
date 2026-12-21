# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""One serial Flash 1017 prefill stage on a Blackhole Galaxy."""

from pathlib import Path

from loguru import logger

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import KV_HEAD
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig

from .attention import FlashAttention
from .bfp4 import bfp4_round_trip
from .front import FlashFront
from .history import History, PairSource
from .residual import FlashResidual, TerminalKV
from .rope import FlashAngles
from .serving import ServedCache
from .shared_experts import SharedFlashExperts


class FlashStage:
    """Traceable device forward over stable input buffers and externally owned cache.

    Run only one chunk at a time. The caller owns input validation, the order
    of slot continuations and the completion fence. The stage writes all
    records, including snapshots. It never sends host notifications itself.
    """

    def __init__(self, mesh, weights: FlashCheckpoint, cache: Path, served: ServedCache):
        self.served = served
        slots, capacity = served.slots, served.max_seq_len
        if served.mesh is not mesh:
            raise ValueError("Serving storage and model must share a Galaxy")
        config, roles = weights.text, weights.roles
        self.front = FlashFront(mesh, weights, cache, num_users=slots, max_seq_len=capacity)
        self.sliding = FlashAngles(mesh, capacity, theta=config["rope_theta"])
        self.compressed = FlashAngles(
            mesh, capacity, theta=config["compress_rope_theta"], scaling=config["rope_scaling"]
        )
        self.blocks = []
        pairs = {}
        for role in roles[:-1]:
            layer = role.layer_id
            logger.info("Loading Flash prefill block {}", layer)
            if role.runs_indexer:
                pairs[layer] = PairSource(mesh, weights, role, config, served)
            source = None if role.topk_source is None else pairs[role.topk_source]
            attention = FlashAttention(mesh, weights, layer, slots, pairs=source, owner=role.runs_indexer)
            residual = FlashResidual(mesh, weights, role, config)
            experts = SharedFlashExperts(mesh, weights, layer, config, cache)
            self.blocks.append((residual, attention, experts))
        self.head = TerminalKV(mesh, weights, roles[-1], config)
        self.terminal_history = History(mesh, slots, capacity, 1)
        logger.info("Loaded twenty full Flash blocks and the layer 20 KV head")

    def __call__(self, ids, metadata, *, on_ready=None):
        streams, pre, positions, rows = self.front(ids, metadata)
        # Keep the caller's wire record unchanged for the completion sink.
        metadata = self.front.input.compute_record
        expert_input = self.front.input.expert_span
        sliding = self.sliding(positions)
        compressed = self.compressed(positions)
        for layer, (residual, attention, experts) in enumerate(self.blocks):
            rope = sliding if layer < 2 else compressed

            def attend(x):
                return attention(x, rope, metadata, angles=self.compressed, positions=positions)

            streams, pre = residual(
                streams, pre, rows=rows.get(layer), attention=attend, ffn=lambda x: experts(x, expert_input)
            )
            self.served.window(layer, metadata, attention.window.cache)
            if on_ready is not None:
                on_ready(layer)
        kv, keys = self.head(streams, pre, self.compressed, positions)
        history = self.terminal_history
        gathered = history.write(bfp4_round_trip(kv), keys, metadata)
        self.served.history(KV_HEAD, metadata, history.active_kv, gathered)
        if on_ready is not None:
            # The remaining logical layers all become ready at this publication.
            on_ready(KV_HEAD, tuple(range(KV_HEAD + 1, FlashConfig.NUM_LAYERS)))
