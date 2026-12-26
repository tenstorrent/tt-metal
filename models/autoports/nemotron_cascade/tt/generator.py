# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Own model state across prefills and decode on the same mesh and KV allocation."""

import torch


class Generator:
    def __init__(self, model, batch_size, context):
        self.model = model
        self.batch_size = batch_size
        self.context = context
        self.cache = None
        self.block = None
        self.ends = [0] * batch_size

    def allocate_cache(self, pages, block):
        if self.block is not None:
            raise RuntimeError("Cannot replace a live KV pool")
        self.model.allocate_cache(pages, block)
        self.block = block
        # vLLM treats this handle as opaque. Hold the model and all state together.
        self.cache = self.model
        return self.cache

    def prefill(self, chunks, positions, slots, page_table):
        logits = []
        for i, (tokens, pos, slot) in enumerate(zip(chunks, positions, slots, strict=True)):
            if pos != 0 and pos != self.ends[slot]:
                raise ValueError(f"Slot {slot} holds {self.ends[slot]} tokens, cannot resume at {pos}")
            end = pos + tokens.numel()
            if tokens.ndim != 1 or not pos < end <= self.context or end > page_table.shape[1] * self.block:
                raise ValueError("Invalid prefill range or short page table")
            # Position zero resets the model's convolution and SSM state for just this slot.
            logits.append(self.model.prefill(tokens, pos, slot, page_table[i]))
            self.ends[slot] = end
        return torch.stack(logits).unsqueeze(1)

    def decode(self, tokens, start_pos, slots, page_table):
        positions = start_pos.tolist()
        for slot, pos in zip(slots, positions, strict=True):
            if pos == -1:
                continue
            if pos != self.ends[slot] or not 0 <= pos < min(self.context, page_table.shape[1] * self.block):
                raise ValueError(f"Invalid decode at {pos} for slot {slot} with {self.ends[slot]} tokens")
        output = self.model.decode(tokens, start_pos, slots, page_table)
        for slot, pos in zip(slots, positions, strict=True):
            if pos != -1:
                self.ends[slot] = pos + 1
        return output.unsqueeze(1)

    def prepare_traces(self, batches, sample):
        """The host stand-in needs no device allocations."""

    def warmup_prefill(self):
        table = torch.tensor([1], dtype=torch.int32)
        self.model.prefill(torch.ones(self.block, dtype=torch.int32), 0, 0, table)

    def warmup_decode(self, batches):
        for batch in batches:
            # Use independent physical blocks for all active warmup rows. Reserve page 0.
            table = torch.arange(1, batch + 1, dtype=torch.int32).reshape(batch, 1)
            tokens = torch.ones((batch, 1), dtype=torch.int32)
            for slot in range(batch):
                self.model.prefill(tokens[slot], 0, slot, table[slot])
            self.model.decode(tokens, tokens[:, 0], list(range(batch)), table)

    def close(self):
        if hasattr(self.model, "close"):
            self.model.close()


class DeviceGenerator(Generator):
    def prepare_traces(self, batches, sample):
        # A new GenericOp shape can allocate permanent program-cache buffers.
        # Populate every shape and the sampler before the very first capture.
        if self.model.traces:
            raise RuntimeError("Eager preparation must precede capture")
        for batch in batches:
            self.model.warmup(batch, sample=sample)
        self.model.prompt.warmup()


def build_generator(mesh_device, hf_config, batch_size, context):
    from .model import Model

    return DeviceGenerator(Model(mesh_device, batch_size, context), batch_size, context)
