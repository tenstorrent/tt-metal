# SPDX-License-Identifier: Apache-2.0
"""CPU-only random language model for TT adapter and scheduler integration.

A modular running sum models recurrent state. The previous token is retrieved
through the paged cache. Both influence the logits, so stale pages and stale
state are visible in the output. ASCII tokens make the HTTP outputs lossless.
"""

import secrets
from dataclasses import dataclass

import torch


@dataclass
class Slot:
    position: int = 0
    state: int = 0
    token: int = 0
    seed: int = 0
    active: bool = False
    table: torch.Tensor | None = None
    params: tuple | None = None


class Generator:
    FIRST = 1033  # '!' in this checkpoint's byte fallback vocabulary
    COUNT = 94
    VOCAB = 262144

    def __init__(self, *, mesh_device, model_path, max_batch_size, max_seq_len):
        rng = torch.Generator().manual_seed(173)
        self.embedding = torch.randint(4096, (self.VOCAB,), generator=rng)
        self.head = torch.randn((4096, self.COUNT), generator=rng)
        self.slots = [Slot() for _ in range(max_batch_size)]
        self.max_seq_len = max_seq_len
        self.warmed = set()
        self.captured = set()

    def allocate_kv_cache(self, num_blocks, block_size):
        return torch.full((num_blocks, block_size), -1, dtype=torch.int32)

    def warmup_prefill(self, kv_cache):
        self.warmed.add("prefill")

    def warmup_decode(self, kv_cache, buckets, table_width, capture):
        if table_width * kv_cache.shape[1] < self.max_seq_len:
            raise ValueError("Page table too narrow for the context")
        if capture and not {*buckets, "prefill"} <= self.warmed:
            raise RuntimeError("Capture before warmup")
        (self.captured if capture else self.warmed).update(buckets)

    def _forward(self, slot, chunk, table, cache, final):
        pos = slot.position
        end = pos + len(chunk)
        if end > self.max_seq_len:
            raise ValueError("Sequence exceeds the configured context")
        block = cache.shape[1]
        offsets = torch.arange(pos, end)
        pages = table[offsets // block].long()
        if (pages <= 0).any() or (pages >= len(cache)).any():
            raise ValueError("Scheduled token has no valid KV page")
        cache[pages, offsets % block] = chunk.int()
        slot.state = (slot.state + int((self.embedding[chunk.long()] * (offsets + 1)).sum())) % len(self.head)
        slot.position = end
        if final:
            prev = end - 2
            previous = int(cache[table[prev // block], prev % block]) if prev >= 0 else 0
            if previous == -1:
                raise RuntimeError("Cache read before write")
            return self.head[(slot.state + previous) % len(self.head)]

    def _output(self, batch):
        return torch.full((batch, 1, self.VOCAB), -1000.0)

    def prefill(self, chunks, starts, page_table, slots, kv_cache, final):
        output = self._output(len(chunks)) if any(final) else None
        for row, dest in enumerate(slots):
            if starts[row] == 0:
                self.slots[dest] = Slot()
            slot = self.slots[dest]
            if slot.position != starts[row]:
                raise ValueError("Missing recurrent state at absolute prefill start")
            scores = self._forward(slot, chunks[row], page_table[row], kv_cache, final[row])
            if final[row]:
                output[row, 0, self.FIRST : self.FIRST + self.COUNT] = scores
        return output

    def _sample(self, slot, scores):
        temperature, k, p = slot.params
        if temperature == 0:
            return self.FIRST + int(scores.argmax())
        if not 1 <= k <= 32:
            raise ValueError("Stochastic top_k outside device sampler range")
        values, ids = scores.topk(k)
        weights = (values / temperature).softmax(dim=0)
        weights[weights.cumsum(0) - weights >= p] = 0
        rng = torch.Generator().manual_seed((slot.seed + slot.position) % (1 << 64))
        return self.FIRST + int(ids[torch.multinomial(weights, 1, generator=rng)])

    def decode(
        self,
        tokens,
        positions,
        page_table,
        kv_cache,
        sampling,
        *,
        enable_trace,
        slot_remap,
        reload_inputs,
        reload_page_table,
        reload_sampling_params,
        reset_sampling_state,
    ):
        batch = len(tokens)
        if enable_trace and batch not in self.captured:
            raise ValueError("Decode bucket has no capture")
        if slot_remap is not None:
            if sorted(map(int, slot_remap)) != list(range(len(self.slots))):
                raise ValueError("Expected a full state slot permutation")
            self.slots = [self.slots[int(i)] for i in slot_remap]
        output = self._output(batch) if sampling is None else torch.zeros((batch, 1), dtype=torch.int32)
        for i in range(batch):
            slot = self.slots[i]
            if reload_inputs:
                slot.active = int(positions[i]) >= 0
                if slot.active:
                    if slot.position != int(positions[i]):
                        raise ValueError("Decode position disagrees with recurrent state")
                    slot.token = int(tokens[i, 0])
            if not slot.active:
                continue
            if reload_inputs or reload_page_table:
                slot.table = page_table[i].clone()
            if reload_sampling_params:
                slot.params = sampling.temperature[i], sampling.top_k[i], sampling.top_p[i]
            if reset_sampling_state:
                seed = sampling.seed[i]
                slot.seed = secrets.randbits(64) if seed is None else int(seed)
            scores = self._forward(slot, torch.tensor([slot.token]), slot.table, kv_cache, True)
            if sampling is None:
                output[i, 0, self.FIRST : self.FIRST + self.COUNT] = scores
            else:
                slot.token = self._sample(slot, scores)
                output[i, 0] = slot.token
        return output

    def read_decode_output(self, output, async_read):
        # Each call owns a distinct CPU tensor, with no pending device events.
        return output, []

    def process_decode_output_host(self, handles, is_tokens):
        return handles

    def release_request(self, slot):
        self.slots[slot] = Slot()

    def release_persistent_capture(self):
        self.captured.clear()
