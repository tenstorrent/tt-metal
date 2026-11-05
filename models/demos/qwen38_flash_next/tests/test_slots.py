# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/slots.py on the host: slot <-> chip mapping and the per-chip write positions of prefill chunks and decode."""

import torch

from models.demos.qwen38_flash_next.tt.slots import SKIP, SlotTable


def test_slot_is_row_major_over_the_mesh():
    t = SlotTable(8, 4)
    assert t.n_slots == 32
    assert [t.chip(s) for s in (0, 3, 4, 31)] == [(0, 0), (0, 3), (1, 0), (7, 3)]


def test_prefill_chunks_write_only_the_new_users_with_prompt_left():
    """New users of different lengths prefill together: a slot stops writing after its own prompt, and the users
    already there (decoding before this prefill) never write."""
    t = SlotTable(2, 4)
    t.start([0, 1])
    t.position[0, 0], t.position[0, 1] = 100, 7  # their own prompts, already done
    t.start([2, 5])
    lengths = {2: 300, 5: 130}
    first = t.chunk_writers(lengths, 0)
    assert first.nonzero().tolist() == [[0, 2], [1, 1]]
    second = t.chunk_writers(lengths, 256)
    assert second.nonzero().tolist() == [[0, 2]]  # slot 5 (130 tokens) has no tokens at 256..
    positions = t.chunk_positions(second, 256)
    assert positions[0, 2] == 256 and (positions[positions != 256] == SKIP).all()
    assert t.live[0, 0] and t.position[0, 0] == 100, "an earlier user is untouched by the prefill"


def test_decode_writes_each_live_slot_at_its_own_position():
    t = SlotTable(2, 2)
    t.start([0, 1, 3])
    t.position[0, 0], t.position[0, 1], t.position[1, 1] = 5, 9, 2
    t.free(1)
    active = torch.ones(2, 2, dtype=torch.bool)
    assert t.decode_positions(active).tolist() == [[5, SKIP], [SKIP, 2]]
    assert t.grid({3: 11}, -1).tolist() == [[-1, -1], [-1, 11]]
