# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only dispatch checks for independent complete prompts."""

from types import SimpleNamespace

import torch

from ..tt.generator import Generator
from ..tt.packed_prompt import eligible


class Serial:
    def __init__(self):
        self.calls = []

    def prefill(self, prompt, history, original, pos, end, prior_end, slot, table, readout):
        self.calls.append((slot,))
        return history[:end].sum() + table[0] + slot


class Packed:
    def __init__(self, n):
        self.n = n

    def prefill(self, prefix, histories, slots, pages, readouts):
        assert self.n // 2 < len(slots) <= self.n
        prefix.calls.append(tuple(slots))
        return [x[:128].sum() + p + s for x, s, p in zip(histories, slots, pages, strict=True)]


def check():
    g = Generator(SimpleNamespace(prompt=None), 16, 1048576)
    g.block = 128
    g.prefix = Serial()
    packs = {n: Packed(n) for n in (8, 4, 2)}
    generator = torch.Generator().manual_seed(227)
    for trial in range(640):
        n = trial % 16 + 1
        g.pack_padding = {3, 5, 6, 7} if trial % 32 >= 16 else set()
        histories = torch.randint(0, 131072, (n, 256), generator=generator)
        table = torch.randperm(2 * n, generator=generator).view(n, 2).int() + 1
        slots = torch.randperm(16, generator=generator).tolist()[:n]
        if trial < 32:
            ends = [128] * n
        else:
            choice = [127, 128, 128, 128, 128, 129, 256]
            ends = [choice[i] for i in torch.randint(0, len(choice), (n,), generator=generator)]
        pos = [128 if end > 128 else 0 for end in ends]
        chunks = [row[start:end] for row, start, end in zip(histories, pos, ends, strict=True)]

        def call(enabled):
            g.prefix.calls.clear()
            g.packed = packs if enabled else {}
            return g.prefill(chunks, pos, slots, table, histories=histories, original_lens=ends)

        expected = call(False)
        actual = call(True)
        assert torch.equal(actual, expected)
        assert [s for batch in g.prefix.calls for s in batch] == slots
        assert [g.ends[s] for s in slots] == ends
        if trial < 16:
            assert len(g.prefix.calls) == n // 8 + (n % 8).bit_count()
        elif trial < 32:
            assert len(g.prefix.calls) == (n + 7) // 8
        for group in g.prefix.calls:
            assert len(group) == 1 or all(ends[slots.index(slot)] == 128 for slot in group)

    table = torch.tensor([[5], [6]])

    def can(table=table, slots=(1, 3), pos=(0, 0), lengths=(128, 128), reads=None):
        return eligible(2, 0, torch.zeros(2, 128), pos, slots, table, histories, lengths, reads)

    assert can() and can(reads=[(True, None)] * 2)
    assert not can(table=torch.tensor([[1], [1]]))
    assert not can(slots=(2, 2))
    assert not can(pos=(0, 128))
    assert not can(lengths=(129, 128))
    assert not can(reads=[(True, None), (False, None)])
    assert not can(reads=[None, (True, None)])
    print("640 mixed schedules exact, eligibility checks passed")


if __name__ == "__main__":
    check()
