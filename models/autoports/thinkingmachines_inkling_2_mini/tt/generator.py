# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent traced TP4 text graph behind the vLLM adapter."""

import logging
import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from .configuration import PROMPT_WIDTHS, ROUTER_PLANES, SERVING_VARIANT
from .decoder.graph import Backbone, Plan, cache_pages
from .decoder.planes import split_qkv
from .decoder.variants import schedule
from .hybrid_layout import BUFFER_COUNT, GROUPS, check_pages
from .moe.planes import configure as configure_router
from .roofline import VISITS
from .sampler.shapes import BUCKETS, select_bucket
from .tail import LOCAL, VOCAB
from .wide.sequence import Sequence

logger = logging.getLogger(__name__)
VARIANT = ("INK_STRIPE", "INK_MULTICAST", "INK_DIRECT", "INKLING_FIXED_SPLITS")


def _load_backbone(mesh, directory):
    # Every recurrent visit uses one of the same 24 physical weight
    # banks. Finish all transformations before allocating cache pages.
    checkpoint = Checkpoint(directory)
    model = Backbone(mesh, checkpoint, scaled=True, direct=True, paired=True, signs=True)
    split_qkv(model, checkpoint, 1, full_depth=True, half="INK_HALF_QKV" in SERVING_VARIANT, signs=True)
    configure_router(model, checkpoint, ROUTER_PLANES, signs="INK_ROUTE_SIGNS" in SERVING_VARIANT)
    return model


class Generator:
    def __init__(self, mesh_device, checkpoint: Path, max_batch_size: int, max_seq_len: int, *, model=None):
        if tuple(mesh_device.shape) != (1, 4) or not 1 <= max_batch_size <= 16 or not 1 <= max_seq_len <= 1048576:
            raise ValueError("Inkling requires TP4, batch 1..16, context up to 1048576")
        self.model = _load_backbone(mesh_device, checkpoint) if model is None else model
        if self.model.mesh is not mesh_device:
            raise ValueError("Backbone belongs to another mesh")
        self.mesh = mesh_device
        self.max_batch_size = max_batch_size
        self.context = max_seq_len
        self.cache = None
        self.decode_plans = {}
        self.prefill_plan = None
        self.sequence = None
        self.buckets = {}

    def allocate_cache(self, num_blocks: int, block_size: int, *, hybrid=False):
        if self.cache is not None or block_size != 128 or num_blocks * block_size < self.context:
            raise ValueError((num_blocks, block_size, self.context))
        self.num_blocks = num_blocks
        self.hybrid = hybrid
        if hybrid:
            if num_blocks <= GROUPS:
                raise ValueError("Need separate warmup pages and one null block")
            # Six consecutive visits lease disjoint physical ids from
            # the same allocator. One backing store for each such set.
            physical = [
                cache_pages(self.mesh, num_blocks, variant=SERVING_VARIANT, visit=i * GROUPS)
                for i in range(BUFFER_COUNT)
            ]
            self.cache = [physical[i // GROUPS] for i in range(len(VISITS))]
        else:
            self.cache = [
                cache_pages(self.mesh, num_blocks, variant=SERVING_VARIANT, visit=i) for i in range(len(VISITS))
            ]
        self.prefill_plan = Plan(
            self.model, self.cache, 16, self.context, chunk=True, variant=schedule(SERVING_VARIANT, 16), hybrid=hybrid
        )
        self.prefill_out = self.model.tail.allocate(1, LOCAL)
        groups = GROUPS if hybrid else 1
        widths = [w for w in PROMPT_WIDTHS if ((w + 127) // 128) * groups < num_blocks]
        self.sequence = Sequence(
            self.model, self.cache, self.context, variant=schedule(SERVING_VARIANT, 16), hybrid=hybrid, widths=widths
        )
        for batch in BUCKETS:
            variant = SERVING_VARIANT
            if hybrid and batch == 1 and os.environ.get("INKLING_B1_TRANSFER_PROBE") == "1":
                # The measured comparison changes data movement on this bucket only.
                logger.info("B1 transfer probe enabled for sliding attention and folded expert sends")
                variant = (*variant, "INK_SLIDING_KV", "INK_FOLD_SEND_B1")
            self.decode_plans[batch] = Plan(
                self.model, self.cache, batch, self.context, variant=schedule(variant, batch), hybrid=hybrid
            )
            if batch >= self.max_batch_size:
                break
        logger.info(
            "Inkling TP4 blocks=%d hybrid=%s prompt widths=%s decode buckets=%s",
            num_blocks,
            hybrid,
            self.sequence.widths,
            tuple(self.decode_plans),
        )
        return self.cache

    def _warm_pages(self):
        if self.hybrid:
            return torch.arange(1, GROUPS + 1, dtype=torch.int32).reshape(1, GROUPS, 1)
        return torch.zeros(1, 1, dtype=torch.int32)

    def _check_pages(self, table, positions, starts=None):
        if self.hybrid:
            if len(table) > self.max_batch_size:
                raise ValueError(table.shape)
            return check_pages(table, positions, self.num_blocks, starts=starts)
        if table.ndim != 2 or len(table) != len(positions) or not 1 <= len(table) <= self.max_batch_size:
            raise ValueError((table.shape, positions.shape))
        width = int(positions.max()) // 128 + 1
        if width > table.shape[1]:
            raise ValueError("Missing page table entry")
        if width:
            ids = table[:, :width]
            used = torch.arange(width)[None, :] * 128 <= positions[:, None]
            if ((ids < 0) | (ids >= self.num_blocks))[used].any():
                raise ValueError("Page table points outside allocated cache")

    def warmup_prefill(self):
        plan = self.prefill_plan
        if plan.trace is not None:
            return
        n = min(self.context, 16)
        plan.update(torch.zeros(n, dtype=torch.int32), torch.arange(n), self._warm_pages())
        plan.eager(project=False)
        self.model.tail.project(plan.final, 1, out=self.prefill_out, last_indices=[n - 1])
        ttnn.synchronize_device(self.mesh)

        self.sequence.warm(self.num_blocks)

    def warmup_decode(self, *, trace: bool):
        if trace and self.prefill_plan.trace is None:
            self.prefill_plan.capture(project=False)
            self.sequence.capture()
        for plan in self.decode_plans.values():
            if plan.trace is not None:
                continue
            # Use only one live slot even on a tiny cache. All other positions are inactive.
            plan.update(
                torch.zeros(1, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                self._warm_pages(),
            )
            if trace:
                plan.capture()
            else:
                plan.eager()
            ttnn.synchronize_device(self.mesh)

    def prefill(self, tokens, starts, ends, page_table):
        starts, ends = starts.flatten(), ends.flatten()
        if tokens.ndim != 2 or len(tokens) != len(starts) or len(tokens) != len(ends):
            raise ValueError((tokens.shape, starts.shape, ends.shape))
        if (starts < 0).any() or (ends <= starts).any() or int(ends.max()) > min(self.context, tokens.shape[1]):
            raise ValueError((starts, ends, tokens.shape))
        self._check_pages(page_table, ends - 1, starts=starts)
        if self.sequence.packed_logits:
            return self.sequence.forward_batch(
                tokens, starts.tolist(), ends.tolist(), page_table, self.prefill_plan, self.prefill_out
            )
        plan = self.prefill_plan
        output = []
        for i, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
            output.append(self.sequence.forward(tokens[i, start:end], start, page_table[i], plan, self.prefill_out))
        return torch.cat(output)

    def decode(self, tokens, positions, page_table, *, trace: bool):
        ids = tokens.flatten()
        pos = positions.flatten()
        if len(ids) != len(pos) or int(pos.min()) < -1 or int(pos.max()) >= self.context:
            raise ValueError((tokens.shape, pos))
        self._check_pages(page_table, pos)
        active = torch.where(pos >= 0)[0]
        if not len(active):
            return torch.zeros(len(ids), VOCAB)
        bucket = select_bucket(self.decode_plans, len(active))
        self.buckets[bucket] = self.buckets.get(bucket, 0) + 1
        plan = self.decode_plans[bucket]
        if trace and plan.trace is None:
            raise RuntimeError("Decode trace requested before warmup")
        plan.update(ids[active], pos[active], page_table[active])
        if trace:
            plan.execute()
        else:
            plan.eager()
        host = self.model.tail.to_host(plan.logits)[: len(active)]
        if len(ids) == len(active):
            return host
        out = torch.zeros(len(ids), VOCAB)
        out[active] = host
        return out

    def close(self):
        logger.info("Inkling decode bucket counts %s", self.buckets)
        for plan in self.decode_plans.values():
            plan.close()
        if self.prefill_plan is not None:
            self.prefill_plan.close()
        if self.sequence is not None:
            self.sequence.close()
