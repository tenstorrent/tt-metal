# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 sequence prefill. Mixer state and KV buffers are shared with decode."""

import torch

import ttnn

from . import attention_prefill, mamba_prefill
from .collective import Collective
from .layer import run, upload
from .model import host_tensor


class Prompt:
    def __init__(self, model):
        self.model = model
        mesh = model.mesh
        self.collective = Collective(mesh, 32, model.ring_pool)
        self.ids = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
        self.projections = {n: upload(mesh, torch.zeros(4, 32, n), True) for n in (2592, 1280)}
        self.mixed = upload(mesh, torch.zeros(4, 32, 1024), True)

    def inputs(self, tokens, pos, slot, *, restore=0, save=0):
        m = self.model
        valid = tokens.numel()
        if not 1 <= valid <= 32:
            raise ValueError("Expected 1..32 tokens")
        ids = torch.zeros(1, 32, dtype=torch.int32)
        ids[0, :valid] = tokens.flatten()
        m._copy(ids, self.ids)
        meta = torch.full((1, 32), -1, dtype=torch.int32)
        meta[0, 0] = slot
        meta[0, 1] = pos
        meta[0, 2] = valid
        meta[0, 3] = restore
        meta[0, 4] = save
        m._copy(meta, m.meta)

    def forward(self, head, observe=None):
        m = self.model
        mesh = m.mesh
        x = m.embeddings[0]
        for i, layer in enumerate(m.layers):
            mode = layer["mode"]
            y = m.buffers[i % 2]
            tp = dict(collective=self.collective, site=i % 2)
            if mode == "MOE":
                run(
                    mesh, 32, x=x, output=y, route_union=True, **tp, **{k: v for k, v in layer.items() if k != "routes"}
                )
            else:
                width = layer["width"]
                z = self.projections[width * 32]
                embed = {} if i else dict(ids=self.ids, embeddings=m.embeddings)
                run(mesh, 32, "PROJECTION_ONLY", width, x, layer["gamma"], layer["up"], None, z, **embed)
                if mode == "MAMBA":
                    mamba_prefill.run(mesh, z, self.mixed, layer["aux"], m.meta, 32)
                else:
                    attention_prefill.run(mesh, z, self.mixed, layer["aux"], m.meta, m.table, 32)
                run(mesh, 32, "POST_ONLY", 84, x, None, self.mixed, layer["down"], y, **tp, **embed)
            x = y
            if observe is not None:
                observe(i, x)
        if head:
            run(mesh, 32, "LM_HEAD", 1024, x, m.norm, m.head, None, m.logits)

    def warmup(self):
        m = self.model
        m._table(torch.tensor([[m.pages]], dtype=torch.int32))
        self.inputs(torch.zeros(32, dtype=torch.int32), 0, m.capacity)
        self.forward(True)
        ttnn.synchronize_device(m.mesh)

    def trace(self, head):
        m = self.model
        key = (32, head)
        if key not in m.traces:
            # Warmup can occur between chunks of a live request. Use the
            # reserved final KV page and Mamba slot beyond the admitted pool.
            m._table(torch.tensor([[m.pages]], dtype=torch.int32))
            self.inputs(torch.zeros(32, dtype=torch.int32), 0, m.capacity)
            self.forward(head)
            ttnn.synchronize_device(m.mesh)
            trace = ttnn.begin_trace_capture(m.mesh, cq_id=0)
            try:
                self.forward(head)
            finally:
                ttnn.end_trace_capture(m.mesh, trace, cq_id=0)
            m.traces[key] = trace
        return m.traces[key]

    def prefill(self, tokens, pos, slot, table, *, restore=0, save=0, save_at=0):
        m = self.model
        n = tokens.numel()
        first = m.capacity + 2
        if any(index and not first <= index < first + m.prefix_slots for index in (restore, save)):
            raise ValueError("Prefix slot is outside reserved Mamba storage")
        if restore and (pos <= 0 or pos % 128):
            raise ValueError("Can only restore a positive multiple of 128 tokens")
        if save and (save_at % 128 or not pos < save_at <= pos + n or (save_at - pos) % 32):
            raise ValueError("Snapshot requires a completed, aligned prompt page")
        middle = self.trace(False) if n > 32 else None
        last = self.trace(True)
        m._table(table.reshape(1, -1))
        for start in range(0, n, 32):
            self.inputs(
                tokens[start : start + 32],
                pos + start,
                slot,
                restore=restore if not start else 0,
                save=save if pos + start + 32 == save_at else 0,
            )
            trace = last if start + 32 >= n else middle
            ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=False)
        return m.read(32)[(n - 1) % 32]
