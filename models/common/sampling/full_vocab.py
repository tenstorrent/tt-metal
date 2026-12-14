# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent sampling controls shared by Llama prefill and decode."""

from __future__ import annotations

import secrets

import ttnn


class FullVocabSampler:
    """Stage controls before the caller captures or replays a sampling trace.

    SeedManager supplies a fresh position-specific seed for explicit requests.
    For unseeded requests TTNN advances the counter on device until the next
    reset. A reload without new seeds starts independent unseeded streams.
    """

    def __init__(self, device, vocab_size, padded_vocab_size):
        self.states = {
            short: ttnn.SamplingState(
                device, vocab_size=vocab_size, shard_width=padded_vocab_size // device.get_num_devices(), short=short
            )
            for short in (False, True)
        }
        self.warmup = {short: state.for_warmup() for short, state in self.states.items()}
        self.state = self.states[False]
        self.set_params([1] * 32, [1.0] * 32, [1.0] * 32)

        # Both TTNN states start with all rows active and greedy controls.
        self.dirty = False
        self.active = [True] * 32

    def set_params(self, k, p, inverse_temperature):
        # The common model formatter encodes greedy as k=1, p=0, inverse temperature=1.
        self.k = [int(value) for value in k]
        self.p = [1.0 if limit == 1 else float(value) for limit, value in zip(self.k, p, strict=True)]
        self.temperature = [
            0.0 if limit == 1 or inv == 0 else 1.0 / float(inv)
            for limit, inv in zip(self.k, inverse_temperature, strict=True)
        ]
        self.dirty = True

    def prepare(self, seeds, active_slots, *, prefill=False):
        """Populate the persistent buffer before an outer prefill trace or a decode trace."""
        # MAX_UINT32 asks the old sampler to stop reseeding. TTNN already advances
        # its own counters, so that transition needs no host-to-device upload.
        fresh = seeds is not None and any(seed != 0xFFFFFFFF for seed in seeds)
        active = [True] * 32 if active_slots is None else [False] * 32
        if active_slots is not None:
            for slot in active_slots:
                active[slot] = True
        # Prefill is itself captured outside SamplingGenerator. Use one fixed
        # program even when a later request changes its k on the same trace.
        short = not prefill and ttnn.SamplingState.short_eligible(top_k=self.k, temperature=self.temperature)
        if not self.dirty and not fresh and self.active == active and self.state.short == short:
            return
        self.state = self.states[short]
        self.state.update(
            top_k=self.k,
            top_p=self.p,
            temperature=self.temperature,
            min_p=[0.0] * 32,
            seeds=list(seeds) if fresh else [secrets.randbits(32) for _ in range(32)],
            counters=[0] * 32,
            active=active,
        )
        self.active = active
        self.dirty = False

    def sample(self, logits, output):
        if logits.dtype != ttnn.bfloat16:
            logits = ttnn.typecast(logits, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            logits = ttnn.to_memory_config(logits, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.sample_full_vocab(logits, self.state, output_tensor=output)
