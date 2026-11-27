# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The routing-weight sum of the decode glue (tt/moe.py weight_selector_constants / weighted_sum_over_k) in its
slot-per-tile-row layout: host tests, no device. The Galaxy side (verify rows bitwise vs the plain step's, and the
time) is test_galaxy_moe_verify_rows (test_moe_rows_bitwise_by_stage, test_moe_rows_bitwise_vs_plain)."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt import moe as moe_module
from models.demos.qwen38_flash_next.tt.moe import weight_selector_constants, weighted_sum_over_k

T, K, H = 32, 10, 64


def _selector(weights, n):
    expand, mask = weight_selector_constants(K, n)
    return (weights.double() @ expand[0, 0].double()) * mask[0, 0].double()  # [n, K * T]


@pytest.mark.parametrize("n", [1, 4, 8, 12, 16, 32])
def test_the_selector_sums_each_tokens_slots(n):
    g = torch.Generator().manual_seed(n)
    weights = torch.rand(n, K, generator=g)
    combined = torch.randn(K, n, H, generator=g, dtype=torch.float64)
    flat = torch.zeros(K, T, H, dtype=torch.float64)
    flat[:, :n] = combined  # each slot zero-padded to one tile row
    got = _selector(weights, n) @ flat.reshape(K * T, H)
    want = torch.einsum("tj,jth->th", weights.double(), combined)
    assert torch.allclose(got, want)


def test_a_tokens_terms_sit_one_per_tile_at_its_row_for_any_token_count():
    """The property behind plain == verify rounding: token t's K terms are in K tiles j = 0 .. K - 1, at in-tile row
    t, whatever the call's token count (4 for a plain step's row, 8 .. 16 for a verify step's)."""
    weights = torch.rand(T, K) + 0.1
    pattern = {}
    for n in (4, 8, 12, 16, 32):
        sel = _selector(weights[:n], n)
        for t in range(n):
            cols = torch.nonzero(sel[t]).flatten().tolist()
            assert cols == [j * T + t for j in range(K)], f"n={n}, token {t}"
            pattern.setdefault(t, cols)
            assert cols == pattern[t]


def test_more_tokens_than_a_tile_row_are_refused(expect_error):
    with expect_error(AssertionError, "up to 32 tokens"):
        weight_selector_constants(K, T + 1)


@pytest.mark.parametrize("n, padded", [(4, True), (T, False)])
def test_the_sum_pads_each_slot_to_a_tile_row(monkeypatch, n, padded):
    """flat_slot_rows: below one tile row of tokens, a row-major pad of each slot to [K, 1, T, H] (zeros), a reshape to
    [1, 1, K * T, H] and a tilize. The fake reshape checks the logical volume as ttnn does (TT_FATAL new_volume ==
    old_volume): tilize_with_val_padding + a reshape of its tiles failed there on the Galaxy (2026-11-27), its
    output keeps the logical shape [K, 1, N, H]."""
    log = []

    class Fake:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def volume(shape):
        out = 1
        for d in shape:
            out *= d
        return out

    def reshape(x, shape):
        assert volume(x.shape) == volume(shape), f"reshape {x.shape} -> {shape}: new_volume == old_volume"
        log.append(("reshape", x.name, shape))
        return Fake(f"{x.name}_view", shape)

    def pad(x, padding, value, memory_config=None):
        log.append(("pad", x.name, tuple(map(tuple, padding)), value))
        return Fake("padded", tuple(d + lo + hi for d, (lo, hi) in zip(x.shape, padding)))

    tt = moe_module.ttnn
    monkeypatch.setattr(tt, "pad", pad)
    monkeypatch.setattr(tt, "reshape", reshape)
    monkeypatch.setattr(
        tt, "to_layout", lambda x, layout, memory_config=None: log.append(("tilize", x.name)) or Fake("flat", x.shape)
    )
    monkeypatch.setattr(
        tt,
        "matmul",
        lambda a, b, **kw: log.append(("matmul", a.name, b.name)) or Fake(f"{a.name}@{b.name}", None),
    )
    monkeypatch.setattr(tt, "mul", lambda a, b, **kw: log.append(("mul", a.name, b.name)) or Fake("selector", None))
    monkeypatch.setattr(tt, "deallocate", lambda x: log.append(("free", x.name)))
    combined = Fake("combined", (K, 1, n, H))
    out = weighted_sum_over_k(combined, Fake("weights", None), Fake("expand", None), Fake("mask", None), "L1")
    assert out.name == "selector@flat"
    flat = (
        [
            ("pad", "combined", ((0, 0), (0, 0), (0, T - n), (0, 0)), 0.0),
            ("reshape", "padded", (1, 1, K * T, H)),
            ("tilize", "padded_view"),
            ("free", "padded"),
        ]
        if padded
        else [("reshape", "combined", (1, 1, K * T, H)), ("tilize", "combined_view")]
    )
    assert log == flat + [
        ("matmul", "weights", "expand"),
        ("mul", "weights@expand", "mask"),
        ("free", "weights@expand"),
        ("matmul", "selector", "flat"),
        ("free", "selector"),
        ("free", "flat"),
    ]
