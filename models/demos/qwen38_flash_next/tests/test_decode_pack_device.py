# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The position pack built on device (tt/decode_pack_device.py) against the host's (Qwen38FlashNextModel.decode_fields
+ DecodePack.host), bit for bit: host tests of the op sequence (TorchOps emulation), no device. The device run of the
same ops is test_galaxy_decode_pack_device."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tests.test_decode_pack import _indexer
from models.demos.qwen38_flash_next.tt.decode_pack_device import (
    STATE_WIDTH,
    PackLayout,
    TorchOps,
    build_pack,
    emulate,
    state_rows,
)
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


# ------------------------------------------------------------------ TEN-152: the lean build against the reference
class _ReferenceOps(TorchOps):
    lean = False


def _random_states(seed, rows, cols, top=6000):
    g = torch.Generator().manual_seed(seed)
    positions = torch.randint(0, top, (rows, cols), generator=g)
    active = torch.rand(rows, cols, generator=g) > 0.3
    return state_rows(positions, active)


@pytest.mark.parametrize("rope_offset", [0, 4096])
@pytest.mark.parametrize("indexer", [True, False])
def test_the_lean_build_equals_the_reference_build_bit_for_bit(rope_offset, indexer):
    """build_pack_lean (QWEN38_PACK_BUILD_LEAN, on) against build_pack_reference (the build before TEN-152) on the
    edge positions, held users and random states, several input sets per call (the verify and chain stacks)."""
    layout = PackLayout.of(_model(rope_offset, indexer=indexer))
    edges = torch.tensor(EDGES + [5] * (-len(EDGES) % COLS)).reshape(-1, COLS)
    cases = [state_rows(edges, torch.ones_like(edges, dtype=torch.bool)), state_rows(edges, edges % 3 == 0)]
    cases += [_random_states(seed, 3, COLS, top=1 << 20 if seed % 2 else 6000) for seed in range(12)]
    for state in cases:
        stacked = state.reshape(1, 1, -1, STATE_WIDTH)
        lean = build_pack(TorchOps, stacked, layout)
        reference = build_pack(_ReferenceOps, stacked, layout)
        assert lean.dtype == reference.dtype == torch.int32
        bad = (lean != reference).nonzero()
        assert not len(bad), f"{len(bad)} values differ, first at {bad[0].tolist()}"


def test_the_lean_conversion_refuses_a_float_field_outside_0_1(expect_error):
    layout = PackLayout.of(_model(0))
    scale = layout.bits_scale()
    v = torch.zeros(1, 1, 1, layout.width)
    flags_at = dict((name, off) for name, off, _ in layout.fields)["flags"]
    v[..., flags_at] = 2.0
    with expect_error(AssertionError, "outside 0 / 1"):
        TorchOps.scaled_bits(v, scale)


class _FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)


class _FakeTtnn:
    """The ttnn calls TtnnOps makes, recording each device op (shape-only tensors; constants are not counted)."""

    TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG = "tile", "rm", "dram"
    float32, int32, uint32 = "f32", "i32", "u32"

    def __init__(self):
        self.ops = []

    def _op(self, name, *tensors):
        self.ops.append(name)
        shapes = [t.shape for t in tensors if isinstance(t, _FakeTensor)]
        return _FakeTensor(torch.broadcast_shapes(*shapes))

    def __getattr__(self, name):
        if name in ("add", "subtract", "multiply", "neg", "floor", "relu", "le", "lt", "gt", "eq", "bitwise_or"):
            return lambda *args, **kw: self._op(name, *args)
        if name in ("typecast", "bitcast", "to_layout"):
            return lambda t, *args, **kw: self._op(name, t)
        raise AttributeError(name)

    def slice(self, t, begins, ends):
        self.ops.append("slice")
        return _FakeTensor(tuple(e - b for b, e in zip(begins, ends)))

    def concat(self, parts, dim):
        self.ops.append("concat")
        shape = list(parts[0].shape)
        shape[dim] = sum(p.shape[dim] for p in parts)
        return _FakeTensor(shape)

    def from_torch(self, host, **kw):
        return _FakeTensor(host.shape)

    def deallocate(self, t):
        pass

    @staticmethod
    def ReplicateTensorToMesh(mesh):
        return None


def _device_ops(lean):
    from models.demos.qwen38_flash_next.tt.decode_pack_device import TtnnOps

    layout = PackLayout.of(_model(4096))
    ops = TtnnOps.__new__(TtnnOps)
    fake = _FakeTtnn()
    ops.ttnn, ops.mesh, ops.lean, ops.owned, ops._consts = fake, None, lean, [], {}
    ops.prepare(layout)
    out = build_pack(ops, _FakeTensor((1, 1, 2, STATE_WIDTH)), layout)
    assert out.shape == (1, 1, 2, layout.width)
    return fake.ops


def test_the_lean_build_runs_fewer_device_ops():
    """The device op count of one pack build (the chain depth's and the verify step's): 64 before TEN-152, 46 lean,
    and no op of the lean build makes a constant (prepare made them all)."""
    reference, lean = _device_ops(False), _device_ops(True)
    assert len(reference) == 64, reference
    assert len(lean) == 46, lean
    assert "bitwise_or" not in lean and "relu" in lean  # one relu: store_pos
