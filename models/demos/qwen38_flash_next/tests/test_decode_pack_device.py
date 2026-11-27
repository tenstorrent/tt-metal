# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The position pack built on device (tt/decode_pack_device.py) against the host's (Qwen38FlashNextModel.decode_fields
+ DecodePack.host), bit for bit: host tests of the op sequence (TorchOps emulation), no device. The device run of the
same ops is test_galaxy_decode_pack_device."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tests.test_decode_pack import _indexer
from models.demos.qwen38_flash_next.tt.decode_pack_device import PackLayout, emulate, state_rows
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.slots import SlotTable

ROWS, COLS = 2, 4
BUDGET, RATIO = 2048, 4  # Qwen3.8-Flash-Next's indexer


def _model(rope_offset=0, indexer=True):
    model = SimpleNamespace(rows=ROWS, cols=COLS, slots=SlotTable(ROWS, COLS), _decode_pack=None)
    model.slots.live[:] = True
    qsa = _indexer(BUDGET, RATIO, rope_offset) if indexer else None
    model._indexer = lambda: qsa
    model._rope_table = torch.zeros(1, 1, 1 << 20, 1)
    model.decode_pack = Qwen38FlashNextModel.decode_pack.__get__(model)
    model.decode_fields = Qwen38FlashNextModel.decode_fields.__get__(model)
    model.args = SimpleNamespace(rope_tables=qsa.cfg.rope if qsa else None)
    return model


def _check(model, positions, active):
    positions, active = torch.as_tensor(positions), torch.as_tensor(active, dtype=torch.bool)
    want = model.decode_pack().host(model.decode_fields(positions, active))
    got = emulate(state_rows(positions, active), PackLayout.of(model))
    bad = (got != want).nonzero()
    assert not len(bad), f"{len(bad)} pack values differ, first at {bad[0].tolist()}"


# Block starts / completions (p % 4), the last dense query (dense_rows - 1 = 2050) and the first sparse one, the
# first sparse-row query (n > block_topk = 512 blocks: p >= 2051), p = 0, and long positions.
EDGES = [0, 1, 2, 3, 4, 7, 8, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 4095, 4096, 131071, 262143]


@pytest.mark.parametrize("rope_offset", [0, 4096])
def test_the_device_pack_equals_the_host_pack_at_the_edges(rope_offset):
    model = _model(rope_offset)
    for start in range(0, len(EDGES), ROWS * COLS):
        chunk = EDGES[start : start + ROWS * COLS]
        chunk = chunk + [5] * (ROWS * COLS - len(chunk))
        _check(model, torch.tensor(chunk).reshape(ROWS, COLS), torch.ones(ROWS, COLS))


def test_the_device_pack_equals_the_host_pack_with_held_users():
    g = torch.Generator().manual_seed(3)
    model = _model(rope_offset=0)
    for _ in range(20):
        positions = torch.randint(0, 6000, (ROWS, COLS), generator=g)
        active = torch.rand(ROWS, COLS, generator=g) > 0.3
        _check(model, positions, active)
    _check(model, torch.full((ROWS, COLS), 77), torch.zeros(ROWS, COLS))  # nobody takes the step


def test_the_device_pack_without_an_indexer():
    _check(_model(indexer=False), torch.tensor([[3, 9, 0, 12], [1, 2, 3, 4]]), torch.ones(ROWS, COLS))


def test_state_rows_go_to_the_device_as_integers(expect_error):
    """state_row_ints: the state rows' values as int32 (the device tilizes and typecasts them, exact below 2^24),
    not their fp32 bit patterns (a uint32 -> float32 bitcast on the device keeps the top 19 bits, 2026-11-27); the
    accept columns are non-negative too (drafts + 1, limits clamped at 0)."""
    from models.demos.qwen38_flash_next.tt.accept_device import DRAFTS_AT, LIMITS_AT, accept_state
    from models.demos.qwen38_flash_next.tt.decode_pack_device import FLOAT_FIELDS, state_row_ints, state_rows

    positions = torch.tensor([[538235, 2049, 0, (1 << 24) - 1]])
    state = accept_state(
        state_rows(positions, torch.tensor([[True, True, False, True]])),
        torch.tensor([[2, 0, -1, 3]]),
        torch.tensor([[5, -1, 0, 7]]),
    )
    ints = state_row_ints(state)
    assert ints.dtype == torch.int32 and torch.equal(ints.double(), state.double())
    assert int(ints[0, 0, 0]) == 538235  # the position itself, not its bits
    assert ints[0, 0, DRAFTS_AT : DRAFTS_AT + 4].tolist() == [3, 1, 0, 4]
    assert ints[0, 0, LIMITS_AT : LIMITS_AT + 4].tolist() == [5, 0, 0, 7]
    with expect_error(AssertionError, "outside"):
        state_row_ints(torch.tensor([[-1.0]]))
    with expect_error(AssertionError, "non-integer"):
        state_row_ints(torch.tensor([[0.5]]))
    assert "qsa.query" not in FLOAT_FIELDS  # an integer field: typecast on the device, not bitcast
