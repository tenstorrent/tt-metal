# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tests/test_blocks.py's own procedure, host only: its plain run and its block runs (the prompt as forced blocks, the
oracle and the mixed drafts, blocks of 4 and of 2, store slots that hold another conversation's rows) against a
model that keeps a store the way the device does (test_plan_host.py's ``Toy``: every row of a pass appends, then
reads; nothing is erased). The block runs must give the plain run's tokens with logits equal in every bit, and a
store slot's old rows must never be read.
"""

import types

import torch

from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp.blocks import Blocks
from models.experimental.hy4_preview.fused.mtp.tests import test_blocks as T
from models.experimental.hy4_preview.fused.mtp.tests.test_plan_host import VOCAB, Toy


class HostBlocks:
    """fused/mtp/blocks.py Blocks' interface on the Toy: a row's store slot is the conversation key it is bound to."""

    framed = True
    bind_layout = Blocks.bind_layout
    check = Blocks.check

    def __init__(self, toy):
        self.toy, self.slots = toy, list(range(8))
        toy.reset(range(8))
        self.model = types.SimpleNamespace(
            rows=8,
            vocab=VOCAB,
            status=lambda: {},
            reset_row=lambda row, keep=0: None,
            st=types.SimpleNamespace(canary_summary=lambda: {}),
        )

    def bind(self, slots):
        self.slots = list(slots)

    def step(self, plan, probe=None, want_logits=False):
        self.check(plan)
        ids, hidden = self.toy.run_pass(self.slots, plan.rows)
        if not want_logits:
            return ids
        logits = torch.stack([torch.zeros(VOCAB).double() if h is None else self.toy.head @ h for h in hidden])
        return ids, logits.float()


def test_procedure_on_the_toy(monkeypatch):
    monkeypatch.setattr(T, "PROMPT", 13)
    monkeypatch.setattr(T, "GEN", 22)
    g = torch.Generator().manual_seed(9)
    seqs = [torch.randint(0, VOCAB, (13,), generator=g).tolist() for _ in range(8)]
    blocks = HostBlocks(Toy())
    truth, kept = T.run_plain(blocks, seqs, "host")
    assert all(len(t) == 13 + 22 for t in truth) and all(len(k) == 22 for k in kept)
    mixed = lambda c, p, k: ((p + 3 * c) * 2654435761 >> 9) % (k + 1)
    runs = [
        ("B4 ORACLE", P.Layout.uniform(8, 4), [0, 4], [1, 5], lambda c, p, k: k),
        ("B4 MIXED", P.Layout.uniform(8, 4), [0, 4], [2, 6], mixed),
        ("B2 MIXED", P.Layout.uniform(8, 2), [0, 2, 4, 6], [3, 7, 1, 5], mixed),
        ("B3 WRONG", P.Layout(8, (3, 3)), [1, 5], [0, 4], lambda c, p, k: 0),
    ]
    for name, layout, conv_ids, slots, right in runs:
        passes = blocks.toy.passes
        same, diverged, low = T.run_blocks(blocks, name, layout, conv_ids, slots, truth, kept, right, "host")
        assert not diverged and all(v == 22 for v in same.values()) and low > 0.999999, (name, same, diverged, low)
        used = blocks.toy.passes - passes
        if name == "B4 ORACLE":  # the prompt 4 positions a pass, then 4 tokens a pass
            assert used == 3 + 6, used
