# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 sequence prefill. Mixer state and KV buffers are shared with decode."""

import os

import torch

import ttnn

from . import attention_prefill, mamba_prefill, prompt_projection
from .attention import projection_mode, split_keys
from .collective import Collective
from .layer import run, upload
from .model import host_tensor
from .prefix import isolated_page
from .projection_planes import page_layers
from .token_ids import validate_ids


class Prompt:
    def __init__(self, model, length=32):
        self.length = length
        self.isolated = isolated_page()
        self.tail_min = None
        self.full_relay = 0
        if length == 128:
            self.full_relay = int(os.environ.get("CASCADE_FULL_PAGE_RELAY", "23"))
            if self.full_relay not in (0, 23, 31):
                raise ValueError("Invalid full-page expert relay")
            minimum = int(os.environ.get("CASCADE_TAIL_MIN", "33"))
            if not 33 <= minimum <= 128:
                raise ValueError("Expected CASCADE_TAIL_MIN from 33 to 128")
            self.tail_min = minimum if minimum < 128 else None
            if self.isolated and self.tail_min is None:
                raise ValueError("Isolated pages require the counted T128 kernel")
        elif length in (256, 512, 1024) and os.getenv("CASCADE_LONG_TAILS", "1") == "1":
            # At these crossovers the shorter traces would revisit most
            # expert weights at least once. Compare with test_long_tails.
            self.tail_min = {256: 161, 512: 289, 1024: 641}[length]
        self.model = model
        mesh = model.mesh
        self.collective = Collective(mesh, 32, model.ring_pool)
        self.ids = ttnn.to_device(host_tensor(mesh, torch.zeros(length // 32, 32, dtype=torch.int32)), mesh)
        if split_keys():
            self.key_projection = upload(mesh, torch.zeros(4, length, 2560), True)
        qkv = 2304 if projection_mode() >= 3 else 1280
        self.projections = {n: upload(mesh, torch.zeros(4, length, c), True) for n, c in ((2592, 2592), (1280, qkv))}
        self.mixed = upload(mesh, torch.zeros(4, length, 1024), True)
        if any(l["mode"] == "MAMBA" and l["aux"][2].dtype == ttnn.float32 for l in model.layers):
            self.precise_projection = upload(mesh, torch.zeros(4, length, 2592), True, dtype=ttnn.float32)
        if hasattr(self, "precise_projection") or projection_mode() >= 2:
            self.precise_mixed = upload(mesh, torch.zeros(4, length, 2048), True)

        if length >= 128:
            # These choices must be fixed before any model traces are built.
            # Only the FP32 residual path has an in-program TP epilogue.
            fused = {int(n) for n in os.getenv("CASCADE_EXPERT_TP", "128,256,512,1024").split(",") if n}
            if not fused.issubset({128, 256, 512, 1024}):
                raise ValueError("Unknown grouped length in CASCADE_EXPERT_TP")
            self.fused_tp = length in fused and model.residual_dtype == ttnn.float32
            self.share_up = int(os.getenv("CASCADE_SHARE_UP", "3")) if length > 128 else 0
            self.row_offsets = 3 if length > 128 else 0
            self.shared_tail = int(os.getenv("CASCADE_SHARED_TAIL", "3")) if length == 128 else 0
            self.buffers = [upload(mesh, torch.zeros(length, 2688), dtype=model.residual_dtype) for _ in range(2)]
            self.partials = None if self.fused_tp else upload(mesh, torch.zeros(4, length, 2688), True)
        self.bulk = Prompt(model, 1024) if length == 32 and model.bulk else None
        self.wide = Prompt(model, 128) if length == 32 and model.grouped else None
        self.intermediate = ()
        if self.bulk and self.wide:
            policy = os.environ.get("CASCADE_INTERMEDIATE", "both")
            if policy not in ("0", "256", "512", "both"):
                raise ValueError("Unknown CASCADE_INTERMEDIATE setting")
            self.intermediate = tuple(Prompt(model, n) for n in (512, 256) if policy in ("both", str(n)))

    def inputs(self, tokens, pos, slot, *, restore=0, save=0, through=0, continuation=False):
        m = self.model
        valid = tokens.numel()
        validate_ids(tokens)
        if continuation:
            if self.length != 128 or not self.isolated or self.tail_min is None:
                raise ValueError("A continuation requires isolated counted pages")
            partial = 1 <= valid < self.length
        else:
            partial = self.tail_min is not None and self.tail_min <= valid < self.length
        if partial:
            if pos % 128:
                raise ValueError("A partial trace requires an aligned start")
            if (save or through) and not (save and 0 < through <= valid and through % 128 == 0):
                raise ValueError("A partial trace can only save at a completed page")
        if not 1 <= valid <= self.length or (self.length > 32 and valid != self.length and not partial):
            raise ValueError("Bad number of prompt rows")
        ids = torch.zeros(self.length, dtype=torch.int32)
        ids[:valid] = tokens.flatten()
        m._copy(ids.view(-1, 32), self.ids)
        meta = torch.full((1, 32), -1, dtype=torch.int32)
        meta[0, 0] = slot
        meta[0, 1] = pos
        meta[0, 2] = valid
        meta[0, 3] = restore
        meta[0, 4] = save
        meta[0, 5] = through
        meta[0, 6] = int(partial)
        m._copy(meta, m.meta)

    def _operands(self, layer):
        if layer["mode"] == "MAMBA" and layer["aux"][2].dtype == ttnn.float32:
            return self.precise_projection, self.precise_mixed
        if layer["mode"] == "ATTENTION" and projection_mode() >= 2:
            z = self.key_projection if len(layer["aux"]) in (3, 4) else self.projections[1280]
            return z, self.precise_mixed
        return self.projections[layer["width"] * 32], self.mixed

    def wide_forward(self, head, observe, *, packed=None, partial=False, continuation=False):
        m = self.model
        # A packed trace uses independent metadata and selects row 127 of
        # every client. Its shared projections always cover the full width.
        tail_meta = m.meta if packed is None and self.tail_min is not None else None
        mesh = m.mesh
        x = m.embeddings[0]
        # Packed pages have no cross-client history. Their arithmetic
        # must match a single request even when traces have more rows.
        if continuation and (self.length != 128 or not self.isolated or packed is not None or not partial):
            raise ValueError("Only the counted 128-row trace can serve isolated continuations")
        page_math = (self.length == 128 and not continuation) or packed is not None
        layers = page_layers(m.layers, m.page_planes) if page_math else m.layers
        for i, layer in enumerate(layers):
            y = self.buffers[i % 2]
            embed = {} if i else dict(ids=self.ids, embeddings=m.embeddings)
            if layer["mode"] == "MOE":
                # Independent row buckets win for complete pages. For
                # partial pages the shared tail saves more weight traffic.
                separate = bool(
                    self.full_relay and not partial and layer.get("wide_expert") and "prompt_expert" not in layer
                )
                staged = self.length > 128 or separate
                page = not staged and self.shared_tail == 3
                run(
                    mesh,
                    32,
                    x=x,
                    output=y if self.fused_tp else self.partials,
                    prompt_groups=True,
                    prompt_tp=self.collective if self.fused_tp else None,
                    share_up=(3 if separate else self.share_up) if layer["aux"][0].dtype == ttnn.bfloat16 else 0,
                    shared_tail=0 if separate else self.shared_tail,
                    independent_rows=separate,
                    page_relay=self.full_relay if separate else 0,
                    page_pack=3 if page else 0,
                    local_moves=3 if separate else 1 if page else None,
                    row_offsets=3 if separate else self.row_offsets,
                    local_relay=2 if staged else 0,
                    reader_gather=3 if staged else 0,
                    early_scatter=int(staged),
                    overlap_prefix=int(staged),
                    packed_rank=True,
                    ring_finish=3,
                    relay_packet=2,
                    metadata=tail_meta,
                    **{k: v for k, v in layer.items() if k != "routes"},
                )
                if not self.fused_tp:
                    prompt_projection.post(mesh, x, self.partials, None, y, self.collective)
            else:
                z, mixed = self._operands(layer)
                folded = (self.ids, m.folded) if not i and m.folded is not None else None
                if folded is None:
                    prompt_projection.project(mesh, x, layer, z, **embed)
                if packed is not None:
                    packed.mix(z, mixed, layer, folded=folded)
                elif layer["mode"] == "MAMBA":
                    mamba_prefill.run(
                        mesh,
                        z,
                        mixed,
                        layer["aux"],
                        m.meta,
                        self.length,
                        folded=folded,
                        paired_output="prompt_down" in layer,
                    )
                else:
                    attention_prefill.run(
                        mesh, z, mixed, layer["aux"], m.meta, m.table, self.length, paired_output="prompt_down" in layer
                    )
                prompt_projection.post(mesh, x, mixed, layer, y, self.collective, **embed)
            x = y
            if observe is not None:
                observe(i, x)
        if head:
            run(
                mesh,
                32,
                "LM_HEAD",
                1024,
                x,
                m.norm,
                m.head,
                None,
                m.logits,
                metadata=tail_meta,
                logit_center=m.logit_center,
                packed_head_clients=0 if packed is None else packed.clients,
            )

    def forward(self, head, observe=None, *, partial=False, continuation=False):
        if self.length >= 128:
            return self.wide_forward(head, observe, partial=partial, continuation=continuation)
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
                z, mixed = self._operands(layer)
                embed = {} if i else dict(ids=self.ids, embeddings=m.embeddings)
                folded = (self.ids, m.folded) if not i and m.folded is not None else None
                if folded is None:
                    run(mesh, 32, "PROJECTION_ONLY", width, x, layer["gamma"], layer["up"], None, z, **embed)
                if mode == "MAMBA":
                    mamba_prefill.run(mesh, z, mixed, layer["aux"], m.meta, 32, folded=folded)
                else:
                    attention_prefill.run(mesh, z, mixed, layer["aux"], m.meta, m.table, 32)
                run(mesh, 32, "POST_ONLY", 84, x, None, mixed, layer["down"], y, **tp, **embed)
            x = y
            if observe is not None:
                observe(i, x)
        if head:
            run(mesh, 32, "LM_HEAD", 1024, x, m.norm, m.head, None, m.logits, logit_center=m.logit_center)

    def guard_table(self):
        first = self.model.pages
        return torch.arange(first, first + max(1, self.length // 128), dtype=torch.int32).view(1, -1)

    def warmup(self):
        if self.bulk is not None:
            self.bulk.warmup()
        for group in self.intermediate:
            group.warmup()
        if self.wide is not None:
            self.wide.warmup()
            if self.wide.full_relay and self.wide.tail_min:
                self.wide.forward(True, partial=True)
                ttnn.synchronize_device(self.model.mesh)
            if self.isolated:
                self.wide.forward(True, partial=True, continuation=True)
                ttnn.synchronize_device(self.model.mesh)
        m = self.model
        m._table(self.guard_table())
        self.inputs(torch.zeros(self.length, dtype=torch.int32), 0, m.capacity)
        self.forward(True)
        ttnn.synchronize_device(m.mesh)

    def trace(self, head, *, partial=False, continuation=False):
        m = self.model
        if continuation:
            if self.length != 128 or not self.isolated:
                raise ValueError("Unexpected isolated continuation trace")
            # Always use the counted schedule for continuations. This
            # covers every suffix from 1 through 128 with the same weights.
            partial = True
            key = (128, head, "continuation")
        else:
            partial = bool(partial and self.full_relay)
            key = (self.length, head, "partial") if partial else (self.length, head)
        if key not in m.traces:
            # Warmup can occur between chunks of a live request. Use the
            # reserved KV pages and Mamba slot beyond the admitted pool.
            m._table(self.guard_table())
            self.inputs(torch.zeros(self.length, dtype=torch.int32), 0, m.capacity)
            self.forward(head, partial=partial, continuation=continuation)
            ttnn.synchronize_device(m.mesh)
            trace = ttnn.begin_trace_capture(m.mesh, cq_id=0)
            try:
                self.forward(head, partial=partial, continuation=continuation)
            finally:
                ttnn.end_trace_capture(m.mesh, trace, cq_id=0)
            m.traces[key] = trace
        return m.traces[key]

    def prefill(
        self,
        tokens,
        pos,
        slot,
        table,
        *,
        restore=0,
        save=0,
        save_at=0,
        readout=None,
        project=True,
        original_length=None,
    ):
        m = self.model
        if not project and readout is None:
            raise ValueError("An unprojected chunk has no logits to read")
        n = tokens.numel()
        first = m.capacity + 2
        if any(index and not first <= index < first + m.prefix_slots for index in (restore, save)):
            raise ValueError("Prefix slot is outside reserved Mamba storage")
        if restore and (pos <= 0 or pos % 128):
            raise ValueError("Can only restore a positive multiple of 128 tokens")
        if save and (save_at % 128 or not pos < save_at <= pos + n or (save_at - pos) % 32):
            raise ValueError("Snapshot requires a completed, aligned prompt page")
        standalone = pos == 0 and n <= 128 and not save and project and original_length in (None, n)
        for group in (self.bulk, *self.intermediate, self.wide):
            if group is None or pos % 128:
                continue
            continuation = self.isolated and not standalone and group.length == 128
            if n < group.length:
                if not continuation and (group.tail_min is None or n < group.tail_min):
                    continue
                trace = group.trace(project, partial=True, continuation=continuation)
                m._table(table.reshape(1, -1))
                group.inputs(
                    tokens,
                    pos,
                    slot,
                    restore=restore,
                    save=save,
                    through=save_at - pos if save else 0,
                    continuation=continuation,
                )
                ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=False)
                index = (n - 1) % 32
                return m.read(1, first=index)[0] if readout is None else readout(index)
            size = group.length
            stop = n - n % size
            middle = group.trace(False, continuation=continuation) if n > size else None
            last = group.trace(project, continuation=continuation) if stop == n else None
            m._table(table.reshape(1, -1))
            for start in range(0, stop, size):
                through = save_at - pos - start
                take = save and 0 < through <= size
                group.inputs(
                    tokens[start : start + size],
                    pos + start,
                    slot,
                    restore=restore if not start else 0,
                    save=save if take else 0,
                    through=through if take else 0,
                )
                ttnn.execute_trace(m.mesh, last if start + size == n else middle, cq_id=0, blocking=False)
            if n == stop:
                return m.read(1, first=31)[0] if readout is None else readout(31)
            return self.prefill(
                tokens[stop:],
                pos + stop,
                slot,
                table,
                save=save if save_at > pos + stop else 0,
                save_at=save_at,
                readout=readout,
                project=project,
            )
        middle = self.trace(False) if n > 32 else None
        last = self.trace(project)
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
        index = (n - 1) % 32
        return m.read(1, first=index)[0] if readout is None else readout(index)
