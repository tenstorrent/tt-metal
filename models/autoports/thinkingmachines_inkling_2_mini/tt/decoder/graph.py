# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent 48-visit graph. Captures reference only live buffers, including the page tables."""

import logging
from time import perf_counter

import torch

import ttnn

from ..fabric import Fabric
from ..hybrid_layout import GROUPS
from ..roofline import VISITS
from ..tail import LOCAL, Tail
from .program import descriptor
from .variants import cache_planes, expanded_prefix, float_history, paired_visits, visit_schedule
from .weights import load

log = logging.getLogger(__name__)


class Backbone:
    def __init__(self, mesh, checkpoint, *, scaled=False, direct=False, paired=False, signs=False):
        self.signs = signs
        self.mesh = mesh
        self.scaled = scaled
        self.tail = Tail(mesh, checkpoint)
        self.weights = []
        for index in range(24):
            start = perf_counter()
            self.weights.append(load(mesh, checkpoint, index, scaled=scaled, direct=direct, paired=paired, signs=signs))
            ttnn.synchronize_device(mesh)
            log.info("Physical layer %d loaded in %.2f s", index, perf_counter() - start)


def cache_pages(mesh, count, *, variant=(), visit=0):
    def allocate(shape, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)

    if count < 1:
        raise ValueError(count)
    return (
        allocate([count * 12, 128], ttnn.float32 if float_history(variant) else ttnn.bfloat16),
        allocate([count * cache_planes(variant, visit), 128, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
        allocate([count * 3, 2304]),
        allocate([count * 3, 2304]),
    )


class Plan:
    def __init__(self, backbone, cache, rows, context, *, chunk=False, profile=False, variant=(), hybrid=False):
        if rows not in (1, 2, 4, 8, 16) or (chunk and rows == 1) or not 0 < context <= 1048576 or len(cache) != 48:
            raise ValueError((rows, context, chunk, len(cache)))
        if "INK_MOE_LOW_X" in variant and not {"INK_STRIPE", "INK_DIRECT", "INK_MOE_OUTER"}.issubset(variant):
            raise ValueError("Two-term inputs require direct stripes and scaled experts")
        if getattr(backbone, "signs", False) != ("INK_TP_SIGNS" in variant):
            raise ValueError("Signed weights require the matching TP reduction")
        if getattr(backbone, "signs", False) and any("wo_planes" in w for w in backbone.weights):
            raise ValueError("Expanded output banks require ordinary TP signs")
        if "INK_TP_SIGNS" in variant and "INK_TP_CONV" not in variant:
            raise ValueError("Signed reduction requires TP convolution")
        self.backbone = backbone
        self.paired_visits = paired_visits(variant)
        self.float_ring = float_history(variant)
        self.expanded_prefix = expanded_prefix(variant)
        self.byte_kv = "INK_BYTE_KV" in variant
        self.mesh = backbone.mesh
        self.fabric = Fabric(self.mesh, rows)
        self.rows = rows
        self.chunk = chunk
        self.context = context
        self.trace = None
        tail = backbone.tail
        self.ids = tail.replicate(torch.zeros(1, 32, dtype=torch.int32), ttnn.int32)
        self.pos = tail.replicate(torch.full((1, 16), -1, dtype=torch.int32), ttnn.int32)
        self.table_shape = (1 if chunk else rows, 16 * ((context + 2047) // 2048))
        self.hybrid = hybrid
        self.tables = [
            tail.replicate(torch.zeros(self.table_shape, dtype=torch.int32), ttnn.int32)
            for _ in range(GROUPS if hybrid else 1)
        ]
        self.pages = self.tables[0]
        self.embedding = tail.allocate(rows)
        self.logits = tail.allocate(rows, LOCAL)
        self.stats = []
        self.visits = []
        self.residuals = []
        self.outputs = []
        x = self.embedding
        blocks = ()
        prior = ()
        for visit, index in enumerate(VISITS):
            if visit == 6:
                entry = x, blocks
            if visit in (18, 30):
                prior = (blocks[-1], x)
                x, blocks = entry
            if visit == 42:
                prior = ()
            residual = tail.allocate(rows)
            out = tail.allocate(rows)
            if profile:
                self.stats.append(
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([72, 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
                    )
                )
            self.visits.append(
                descriptor(
                    self.fabric,
                    visit,
                    backbone.weights[index],
                    (*blocks, x),
                    prior,
                    self.pos,
                    self.tables[visit % len(self.tables)],
                    cache[visit],
                    residual,
                    out,
                    chunk=chunk,
                    variant=visit_schedule(variant, visit),
                    stats=self.stats[-1] if profile else None,
                )
            )
            self.residuals.append(residual)
            self.outputs.append(out)
            if index % 6 == 0:
                blocks = (*blocks, x)
            x = out
        self.final = (*blocks, x)

    def _copy(self, data, dest):
        host = ttnn.from_torch(
            data.contiguous(),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, dest)

    def update(self, ids, positions, pages):
        ids = ids.flatten()
        positions = positions.flatten()
        n = len(ids)
        if (
            not 1 <= n <= self.rows
            or n != len(positions)
            or pages.ndim != (3 if self.hybrid else 2)
            or pages.shape[0] != (1 if self.chunk else n)
        ):
            raise ValueError((ids.shape, positions.shape, pages.shape))
        if (
            int(positions.min()) < -1
            or int(positions.max()) >= self.context
            or int(positions.max()) >= 128 * pages.shape[-1]
        ):
            raise ValueError((positions, self.context, pages.shape))
        if self.chunk and (positions[0] < 0 or not torch.equal(positions, positions[0] + torch.arange(n))):
            raise ValueError(positions)
        tokens = torch.zeros(1, 32, dtype=torch.int32)
        tokens[0, :n] = torch.where(positions >= 0, ids, 0)
        pos = torch.full((1, 16), -1, dtype=torch.int32)
        pos[0, :n] = positions
        self._copy(tokens, self.ids)
        self._copy(pos, self.pos)
        self.update_pages(pages)

    def update_pages(self, pages):
        if not 1 <= len(pages) <= self.table_shape[0] or pages.ndim != (3 if self.hybrid else 2):
            raise ValueError((pages.shape, self.table_shape))
        if self.hybrid and pages.shape[1] != GROUPS:
            raise ValueError(pages.shape)
        width = min(self.table_shape[1], pages.shape[-1])
        for g, dest in enumerate(self.tables):
            table = torch.zeros(self.table_shape, dtype=torch.int32)
            src = pages[:, g] if self.hybrid else pages
            table[: len(pages), :width] = src[:, :width]
            self._copy(table, dest)

    def eager(self, *, project=True):
        tail = self.backbone.tail
        tail.embed(self.ids, self.rows, out=self.embedding)
        for tensors, program in self.visits:
            ttnn.generic_op(tensors, program)
        if project:
            tail.project(self.final, self.rows, out=self.logits)

    def capture(self, *, project=True):
        if self.trace is not None:
            raise RuntimeError("Already captured")
        self.eager(project=project)
        ttnn.synchronize_device(self.mesh)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.eager(project=project)
        finally:
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        self.trace = trace

    def execute(self):
        if self.trace is None:
            self.eager()
        else:
            ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=False)

    def close(self):
        if self.trace is not None:
            ttnn.synchronize_device(self.mesh)
            ttnn.release_trace(self.mesh, self.trace)
            self.trace = None
