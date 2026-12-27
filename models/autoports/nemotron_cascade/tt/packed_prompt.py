# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pack independent, complete one-page prompts for shared projection and MoE work."""

import torch

from .token_ids import validate_ids


def eligible(width, i, chunks, positions, slots, table, histories, lengths, readouts):
    """Only group cold complete prompts, never a resumable chunk or shared KV page."""
    if histories is None or lengths is None or i + width > len(chunks) or not table.shape[1]:
        return False
    rows = slice(i, i + width)
    if len(set(slots[rows])) != width or len(set(table[rows, 0].tolist())) != width:
        return False
    for j in range(i, i + width):
        if int(positions[j]) != 0 or int(lengths[j]) != 128 or chunks[j].shape != (128,):
            return False
    if readouts is not None:
        selected = readouts[rows]
        if not (all(x is None for x in selected) or all(x is not None and x[0] for x in selected)):
            return False
    return True


class PackedPrompt:
    def __init__(self, prompt):
        import ttnn

        from .model import host_tensor

        self.model = m = prompt.model
        self.prompt = prompt
        self.clients = prompt.length // 128
        if m.residual_dtype != ttnn.float32 or self.clients not in (2, 4, 8) or not m.bulk:
            raise ValueError("Packed prompts require FP32 residuals and multi-page traces")
        self.key = ("packed_128", self.clients)

        def rows(n):
            host = host_tensor(m.mesh, torch.zeros(1, n, dtype=torch.int32))
            return [ttnn.to_device(host, m.mesh) for _ in range(self.clients)]

        self.meta = rows(32)
        self.tables = rows(8192)
        self.calls = self.active = 0

    def inputs(self, tokens, slots, pages):
        m = self.model
        m._copy(tokens.reshape(-1, 32).int(), self.prompt.ids)
        for slot, page, meta, table in zip(slots, pages, self.meta, self.tables, strict=True):
            state = torch.zeros(1, 32, dtype=torch.int32)
            state[0, 0] = slot
            state[0, 2] = 128
            m._copy(state, meta)
            mapping = torch.zeros(1, 8192, dtype=torch.int32)
            mapping[0, 0] = page
            m._copy(mapping, table)

    def mix(self, z, mixed, layer, *, folded=None):
        from . import attention_prefill, mamba_prefill

        for i, (meta, table) in enumerate(zip(self.meta, self.tables, strict=True)):
            args = (self.model.mesh, z, mixed, layer["aux"], meta)
            paired = "prompt_down" in layer
            if layer["mode"] == "MAMBA":
                mamba_prefill.run(*args, 128, packed_start=i * 128, folded=folded, paired_output=paired)
            else:
                attention_prefill.run(*args, table, 128, packed_start=i * 128, paired_output=paired)

    def warmup(self):
        import ttnn

        # Only guard slots are writable here. All rows start from zero,
        # so independent warmup scans may overwrite the same guard state.
        m = self.model
        self.inputs(
            torch.zeros(self.clients, 128, dtype=torch.int32),
            [m.capacity] * self.clients,
            range(m.pages, m.pages + self.clients),
        )
        self.prompt.wide_forward(True, None, packed=self)
        ttnn.synchronize_device(m.mesh)

    def capture(self):
        import ttnn

        m = self.model
        trace = ttnn.begin_trace_capture(m.mesh, cq_id=0)
        try:
            self.prompt.wide_forward(True, None, packed=self)
        finally:
            ttnn.end_trace_capture(m.mesh, trace, cq_id=0)
        m.traces[self.key] = trace

    def prefill(self, prefix, histories, slots, pages, readouts):
        import ttnn

        m = self.model
        if min(slots) < 0 or max(slots) >= m.capacity or min(pages) < 0 or max(pages) >= m.pages:
            raise ValueError("Packed slot or page outside the active cache")
        validate_ids(histories[:, :128])
        tokens = histories[:, :128].contiguous().int()
        live = len(slots)
        if tokens.shape != (live, 128) or len(pages) != live or not self.clients // 2 < live <= self.clients:
            raise ValueError("Expected complete, independent prompt pages")
        # Unused segments read constant token zero. Their state is reset at
        # position 0 independently, then discarded. Only the active prefix
        # of the result supplies sampler rows, logits or user accounting.
        missing = self.clients - live
        if missing:
            padded = tokens.new_zeros(self.clients, 128)
            padded[:live] = tokens
            self.inputs(padded, [*slots, *([m.capacity] * missing)], [*pages, *range(m.pages, m.pages + missing)])
        else:
            self.inputs(tokens, slots, pages)
        ttnn.execute_trace(m.mesh, m.traces[self.key], cq_id=0, blocking=False)
        if readouts is None or readouts[0] is None:
            result = m.read(live).unbind()
        else:
            result = [readout(index) for index, (_, readout) in enumerate(readouts)]
        # Complete 128-token prompts have no snapshot boundary strictly
        # before their final token. Preserve only their active slot state.
        with prefix.lock:
            for slot, row in zip(slots, tokens, strict=True):
                prefix.live[slot] = row.numpy().tobytes()
                prefix.original_lengths[slot] = 128
        self.calls += 1
        self.active += live
        return result
