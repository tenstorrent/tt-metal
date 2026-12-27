# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Own model state across prefills and decode on the same mesh and KV allocation."""

import os

import torch


class Generator:
    def __init__(self, model, batch_size, context):
        self.model = model
        self.batch_size = batch_size
        self.context = context
        self.cache = None
        self.block = None
        self.ends = [0] * batch_size
        self.prefix = None
        self.packed = {}
        self.pack_padding = set()

    def allocate_cache(self, pages, block):
        if self.block is not None:
            raise RuntimeError("Cannot replace a live KV pool")
        self.model.allocate_cache(pages, block)
        self.block = block
        # vLLM treats this handle as opaque. Hold the model and all state together.
        self.cache = self.model
        return self.cache

    def prefill(self, chunks, positions, slots, page_table, *, histories=None, original_lens=None, readouts=None):
        logits = []
        consumed = 0
        for i, (tokens, pos, slot) in enumerate(zip(chunks, positions, slots, strict=True)):
            if i < consumed:
                continue
            if self.packed and i + 1 < len(chunks):
                from .packed_prompt import eligible

                for width, pack in self.packed.items():
                    for live in range(width, width // 2, -1):
                        if live != width and live not in self.pack_padding:
                            continue
                        if eligible(live, i, chunks, positions, slots, page_table, histories, original_lens, readouts):
                            consumed = i + live
                            rows = slice(i, consumed)
                            selected = None if readouts is None else readouts[rows]
                            logits.extend(
                                pack.prefill(
                                    self.prefix, histories[rows], slots[rows], page_table[rows, 0].tolist(), selected
                                )
                            )
                            for dest in slots[rows]:
                                self.ends[dest] = 128
                            break
                    if consumed > i:
                        break
                if consumed > i:
                    continue
            if self.prefix is None and pos != 0 and pos != self.ends[slot]:
                raise ValueError(f"Slot {slot} holds {self.ends[slot]} tokens, cannot resume at {pos}")
            end = pos + tokens.numel()
            if tokens.ndim != 1 or not pos < end <= self.context or end > page_table.shape[1] * self.block:
                raise ValueError("Invalid prefill range or short page table")
            # Position zero resets the model's convolution and SSM state for just this slot.
            if self.prefix is None:
                output = self.model.prefill(tokens, pos, slot, page_table[i])
            else:
                if histories is None or original_lens is None:
                    raise ValueError("Prompt snapshots require full history and original prompt sizes")
                output = self.prefix.prefill(
                    self.model.prompt,
                    histories[i],
                    int(original_lens[i]),
                    pos,
                    end,
                    self.ends[slot],
                    slot,
                    page_table[i],
                    readout=None if readouts is None else readouts[i],
                )
            logits.append(output)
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
        if self.packed:
            print(
                "Cascade packed prompts",
                {
                    k: dict(calls=p.calls, clients=p.active, guard_rows=k * p.calls - p.active)
                    for k, p in self.packed.items()
                },
                flush=True,
            )
        if self.prefix is not None:
            import vllm_tt_plugin

            if getattr(vllm_tt_plugin, "prefix_hit_clip", None) == self.prefix.claim:
                del vllm_tt_plugin.prefix_hit_clip
            print("Cascade Mamba snapshots", self.prefix.stats(), flush=True)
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
        prompt = self.model.prompt
        if self.prefix is not None and os.getenv("CASCADE_PACK_PROMPTS", "1") == "1":
            from .packed_prompt import PackedPrompt

            self.pack_padding = {int(n) for n in os.getenv("CASCADE_PACK_PADDING", "3,6,7").split(",") if n}
            if not self.pack_padding.issubset((3, 5, 6, 7)):
                raise ValueError("CASCADE_PACK_PADDING expects client counts from 3,5,6,7")
            for variant in (prompt.bulk, *prompt.intermediate):
                if variant is not None and variant.length // 128 <= self.batch_size and self.context >= 128:
                    self.packed[variant.length // 128] = PackedPrompt(variant)
        prompt.warmup()
        for pack in self.packed.values():
            pack.warmup()
        # Every decode and prefill kernel is now compiled and its backing
        # storage allocated. Capture both chunk endings before live traffic.
        for variant in (prompt, prompt.wide, getattr(prompt, "bulk", None), *getattr(prompt, "intermediate", ())):
            if variant is not None:
                print(f"Cascade capturing prompt length {variant.length}", flush=True)
                for head in (False, True):
                    variant.trace(head)
                    if variant.full_relay and variant.tail_min:
                        variant.trace(head, partial=True)
                    if variant.length == 128 and variant.isolated:
                        variant.trace(head, continuation=True)
        for pack in self.packed.values():
            print(f"Cascade capturing {pack.clients} independent 128-token prompts", flush=True)
            pack.capture()


def build_generator(mesh_device, hf_config, batch_size, context):
    from .model import Model

    return DeviceGenerator(Model(mesh_device, batch_size, context), batch_size, context)


def build_cached_generator(mesh_device, hf_config, batch_size, context):
    import vllm_tt_plugin

    from .model import Model
    from .prefix import PromptCache

    slots = 128
    model = Model(mesh_device, batch_size, context, prefix_slots=slots)
    generator = DeviceGenerator(model, batch_size, context)
    generator.prefix = PromptCache(batch_size, slots)
    vllm_tt_plugin.prefix_hit_clip = generator.prefix.claim
    return generator
