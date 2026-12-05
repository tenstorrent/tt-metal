# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_tril (immutable spec for the implementer).

Cases are limited to the production cases of the spec and the cases its rules
require (BB-22):
  c1 (1,1,512,512)   d=0     c2 (1,1,2048,2048) d=0
  c3 (1,1,32,32)     d=0     c4 (1,1,512,512)   d=-1
  plus: special bit patterns (rules 2, 3), a diagonal sequence on one program
  (rule 4, BB-06, BB-07), off-tile and out-of-range diagonals (rules 5, 6),
  a rectangular plane (shape handling), malformed calls (rule 7).
Grading is bit equality of the bfloat16 patterns (helpers.TOLERANCES =
("exact", None)): torch.equal on the int16 views.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_tril import g6_tril

# NaN, signed NaN with payload, +inf, -inf, -0.0, smallest subnormal.
_SPECIAL_BITS = [0x7FC0, 0xFF81, 0x7F80, 0xFF80, 0x8000, 0x0001]


def reference(x, diagonal=0):
    """torch.tril as a select (never a product): kept bits unchanged, +0.0 elsewhere."""
    h, w = x.shape[-2:]
    keep = (torch.arange(w).unsqueeze(0) - torch.arange(h).unsqueeze(-1)) <= diagonal
    return torch.where(keep, x, torch.zeros((), dtype=x.dtype))


def make_input(shape, *, special=False):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    if special:
        flat = x.view(torch.int16).clone().reshape(-1)
        pos = torch.arange(0, flat.numel(), 5)
        pats = torch.tensor([v - (1 << 16) if v >= (1 << 15) else v for v in _SPECIAL_BITS], dtype=torch.int16)
        flat[pos] = pats[torch.arange(pos.numel()) % len(pats)]
        x = flat.reshape(shape).view(torch.bfloat16)
    return x


def to_device(x, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def assert_bits_equal(actual, expected, what):
    assert list(actual.shape) == list(expected.shape), f"{what}: shape {list(actual.shape)} != {list(expected.shape)}"
    a = actual.contiguous().view(torch.int16)
    e = expected.contiguous().view(torch.int16)
    if not torch.equal(a, e):
        diff = a != e
        first = tuple(int(i) for i in diff.nonzero()[0])
        raise AssertionError(
            f"{what}: {int(diff.sum())} elements differ; first at {first}: "
            f"got 0x{int(a[first]) & 0xFFFF:04X} expected 0x{int(e[first]) & 0xFFFF:04X}"
        )


def check_call(x, x_dev, d, what, *, positional=True):
    out = g6_tril(x_dev, d) if positional else g6_tril(x_dev, diagonal=d)
    assert isinstance(out, ttnn.Tensor), what
    assert out.dtype == ttnn.bfloat16, what
    assert out.layout == ttnn.TILE_LAYOUT, what
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM, what
    assert out.buffer_address() != x_dev.buffer_address(), f"{what}: result aliases the input"
    assert_bits_equal(ttnn.to_torch(out), reference(x, d), what)
    assert_bits_equal(ttnn.to_torch(x_dev), x, f"input after {what}")
    return out


# --- Production cases c1..c4 -------------------------------------------------


@pytest.mark.parametrize(
    "shape, diagonal",
    [
        ((1, 1, 512, 512), 0),  # c1
        ((1, 1, 2048, 2048), 0),  # c2
        ((1, 1, 32, 32), 0),  # c3
        ((1, 1, 512, 512), -1),  # c4
    ],
    ids=["c1", "c2", "c3", "c4"],
)
def test_cases(device, shape, diagonal):
    x = make_input(shape)
    check_call(x, to_device(x, device), diagonal, f"{shape} d={diagonal}")


def test_default_diagonal(device):
    x = make_input((1, 1, 512, 512))
    x_dev = to_device(x, device)
    out = g6_tril(x_dev)
    assert_bits_equal(ttnn.to_torch(out), reference(x, 0), "default diagonal")


# --- Rules 2 and 3: special bit patterns on both sides of the diagonal ------


@pytest.mark.parametrize("shape", [(1, 1, 32, 32), (1, 1, 512, 512)], ids=["c3", "c1"])
def test_special_values(device, shape):
    x = make_input(shape, special=True)
    x_dev = to_device(x, device)
    assert_bits_equal(ttnn.to_torch(x_dev), x, "host conversion of special values")
    check_call(x, x_dev, 0, f"special {shape}")


# --- Rule 4, BB-06, BB-07: diagonals on one cached program ------------------


def test_diagonal_sequence_reuses_program(device):
    x = make_input((1, 1, 512, 512))
    x_dev = to_device(x, device)
    results = []
    entries = None
    for k, d in enumerate([0, -1, 5, 0]):
        results.append((d, check_call(x, x_dev, d, f"sequence call {k} d={d}", positional=(k != 2))))
        if k == 0:
            entries = device.num_program_cache_entries()
    assert device.num_program_cache_entries() == entries, "a new diagonal added a program-cache entry (BB-07)"
    assert_bits_equal(ttnn.to_torch(results[3][1]), ttnn.to_torch(results[0][1]), "repeat of d=0 (BB-06)")
    for k, (d, out) in enumerate(results):
        assert_bits_equal(ttnn.to_torch(out), reference(x, d), f"call {k} d={d} after later calls")


# --- Rules 5 and 6: off-tile and out-of-range diagonals ---------------------


def test_off_tile_and_extreme_diagonals(device):
    x = make_input((1, 1, 512, 512))
    x_dev = to_device(x, device)
    for d in [5, 33, 47, 31, 32, -33, 511, 4096, 2**40, -512, -100000, -(2**40)]:
        check_call(x, x_dev, d, f"d={d}")


def test_every_partial_tile_offset(device):
    """Refinement 1: every in-tile offset t in [-31, 31] crosses each face class (kept / NoC-zeroed /
    RISC-masked) and each face-class boundary of the mask; a 64x64 plane puts d in both cut tiles."""
    x = make_input((1, 1, 64, 64))
    x_dev = to_device(x, device)
    for d in range(-34, 35):
        check_call(x, x_dev, d, f"d={d}")


# --- Shape handling: rectangular plane, H and W kept apart ------------------


def test_rectangular(device):
    x = make_input((1, 1, 64, 96))
    x_dev = to_device(x, device)
    for d in [5, -40]:
        check_call(x, x_dev, d, f"rectangular d={d}")


# --- Rule 7: malformed calls refused before any device work ----------------


def test_refusals(device, expect_error):
    x_dev = to_device(make_input((1, 1, 64, 64)), device)
    bad_calls = {
        "diagonal_bool": lambda: g6_tril(x_dev, True),
        "diagonal_float": lambda: g6_tril(x_dev, 1.0),
        "rank3": lambda: g6_tril(to_device(make_input((1, 64, 64)), device), 0),
        "batch2": lambda: g6_tril(to_device(make_input((2, 1, 64, 64)), device), 0),
        "l1": lambda: g6_tril(to_device(make_input((1, 1, 64, 64)), device, ttnn.L1_MEMORY_CONFIG), 0),
        "not_a_tensor": lambda: g6_tril(make_input((1, 1, 64, 64)), 0),
    }
    for name, call in bad_calls.items():
        with expect_error((ValueError, RuntimeError), ""):
            call()


# --- Refinement 2: cross-RISC knobs (mask split, reader zero share, per-tile read trids) -----


@pytest.fixture
def plan_knobs(monkeypatch):
    """Set G6TrilPlan knobs for one test (the plan cache is cleared so the knobs take effect)."""
    import ttnn.operations.g6_tril.g6_tril_program_descriptor as pd

    def apply(**knobs):
        for name, value in knobs.items():
            monkeypatch.setattr(pd, name, value)
        pd.compute_plan.cache_clear()

    yield apply
    pd.compute_plan.cache_clear()


@pytest.mark.parametrize(
    "mask_split, reader_zero_pct, read_trid",
    [(False, 0, False), (True, 0, False), (False, 50, False), (False, 0, True), (True, 50, True), (True, 100, False)],
    ids=["all_off", "split", "zeros50", "trid", "split_zeros50_trid", "split_zeros100"],
)
def test_cross_risc_knobs(device, plan_knobs, mask_split, reader_zero_pct, read_trid):
    """Every partial-tile offset, c1, c4, c2 and a rectangular plane under each knob combination."""
    plan_knobs(MASK_SPLIT=mask_split, READER_ZERO_PCT=reader_zero_pct, READ_TRID=read_trid)
    x = make_input((1, 1, 64, 64))
    x_dev = to_device(x, device)
    for d in range(-34, 35):
        check_call(x, x_dev, d, f"64x64 d={d}")
    for shape, ds in [((1, 1, 512, 512), [0, -1, 5]), ((1, 1, 2048, 2048), [0]), ((1, 1, 64, 96), [5, -40])]:
        x = make_input(shape)
        x_dev = to_device(x, device)
        for d in ds:
            check_call(x, x_dev, d, f"{shape} d={d}")
