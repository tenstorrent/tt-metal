# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device tests of B2-EMBHEAD: geometry from the config, LM-head shard slicing, and the CPU emulation of the exact algorithms
the device programs implement (find.cpp / resolve.cpp tie rules, the PLE ring-slot algebra, the lean gate), against torch oracles.
The device checks live in ``tests/perf/embhead/bench_*.py`` (run through chips.sh)."""

import math

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import causal_depthwise_conv1d

CFG = Qwen4Config.from_json(
    __import__("pathlib").Path(
        __import__("os").environ.get(
            "QWEN4_CHECKPOINT",
            "/home/ttuser/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920",
        )
    )
    / "config.json"
)


def test_geometry():
    per = CFG.per_chip(4).vocab_per_chip
    assert per * 4 == CFG.vocab_size and per == 62080 and per % 32 == 0
    tiles = per // 32
    assert tiles == 1940
    # the transposed-reduce tail groups the 1940 tile rows into 97 groups of 20 tiles (a divisor <= 128, >= 16)
    divisors = [g for g in range(1, 129) if tiles % g == 0]
    assert max(divisors) == 97 and tiles // 97 == 20
    assert CFG.hidden_size == 2048 and CFG.residual_branches == 4
    assert (CFG.ple_conv_kernel - 1) * CFG.ple_conv_dilation == 9  # state slots
    assert CFG.residual_width + CFG.hidden_size == 10240  # key | value merged N: 320 tiles = 40 per DRAM bank
    assert 10240 // 32 % 8 == 0
    assert 62080 * 2048 * 1.0625 < 140e6  # bf8 head shard bytes


# ---- CPU emulation of find.cpp + resolve.cpp (the candidate format contract) ----------------------------------------------
def _canon(bits):
    return bits if (bits & 0x7FFF) else 0


def _key(bits):
    return (~bits & 0xFFFF) if (bits & 0x8000) else (bits | 0x8000)


def _bits(t):  # bf16 tensor -> python ints (uint16 patterns)
    return (t.view(torch.int16).to(torch.int32) & 0xFFFF).tolist()


def find_row(row_bits, groups, group_tiles):
    """find.cpp for one user: stage-1 group maxima (what ttnn.max produces: the max element of each group), the FIRST winning group,
    then the first element of that group equal to the maximum (zeros canonicalized). -> (max bits, id)"""
    size = group_tiles * 32
    gmax = []
    for g in range(groups):
        seg = [_canon(b) for b in row_bits[g * size : (g + 1) * size]]
        gmax.append(
            max(seg, key=_key)
        )  # any element with the maximal key (equal keys are equal bits after canonicalization)
    best_key, best_bits, best_group = 0, 0, 0
    for g, b in enumerate(gmax):
        k = _key(b)
        if g == 0 or k > best_key:
            best_key, best_bits, best_group = k, b, g
    base = best_group * size
    for i in range(size):
        if _canon(row_bits[base + i]) == best_bits:
            return best_bits, base + i
    raise AssertionError("maximum not found in its group")


def _logits(rng, rows, width, levels):
    """bf16 logits with many exact ties (few distinct levels), negatives, +0 and -0."""
    x = (torch.randint(-levels, levels + 1, (rows, width), generator=rng).float() * 0.25).bfloat16()
    x[:, ::977] = -0.0
    x[:, 5::1013] = 0.0
    return x


@pytest.mark.parametrize("levels", [1, 3, 40])
def test_find_matches_argmax_with_ties(levels):
    rng = torch.Generator().manual_seed(levels)
    width, groups, group_tiles = 32 * 20 * 9, 9, 20  # 5760 columns: 9 groups of 20 tiles
    x = _logits(rng, 6, width, levels)
    for u in range(6):
        value, idx = find_row(_bits(x[u]), groups, group_tiles)
        ref = int(x[u].float().argmax())  # first maximal element (torch): the lowest id among ties
        assert idx == ref, (u, idx, ref)
        assert x[u, idx].float() == x[u].float().max()


def test_find_all_negative_and_all_zero_rows():
    row = torch.full((32 * 20 * 3,), -2.0).bfloat16()
    row[1234] = -1.0
    assert find_row(_bits(row), 3, 20)[1] == 1234
    zeros = torch.zeros(32 * 20 * 3).bfloat16()
    zeros[::3] = -0.0  # -0.0 and +0.0 tie: the lowest id wins
    assert find_row(_bits(zeros), 3, 20)[1] == 0


def resolve_rows(packed, eps=2.0**-16, per=62080):
    """resolve.cpp: packed [4, rows, 16] fp32 ([value | float(id) | zeros]) -> global ids (first max of value - d * eps, owner order)."""
    devices, rows, _ = packed.shape
    out = []
    for r in range(rows):
        best, owner = packed[0, r, 0] - 0 * eps, 0
        for d in range(1, devices):
            ranked = packed[d, r, 0] - d * eps
            if ranked > best:
                best, owner = ranked, d
        out.append(int(packed[owner, r, 1]) + owner * per)
    return torch.tensor(out)


@pytest.mark.parametrize("levels", [1, 2, 30])
def test_resolve_equals_global_argmax_with_ties(levels):
    per, rows = 62080, 8
    rng = torch.Generator().manual_seed(100 + levels)
    full = _logits(rng, rows, 4 * per, levels)
    packed = torch.zeros(4, rows, 16)
    for d in range(4):
        shard = full[:, d * per : (d + 1) * per]
        v, i = shard.float().max(1)
        packed[d, :, 0], packed[d, :, 1] = v, i.float()
    assert torch.equal(resolve_rows(packed), full.float().argmax(1))


def test_resolve_float_ids_are_exact():
    assert all(float(i) == i for i in range(0, 4 * 62080, 997)) and 4 * 62080 < 2**24


# ---- PLE: ring slots == shift register; lean gate ----------------------------------------------------------------------------
def test_ring_slots_equal_shift_register():
    """x_tau in slot tau mod 9: taps x_{t-9}, x_{t-6}, x_{t-3} are slots p, p+3, p+6 (p = t mod 9), written after the read; the same
    taps as the oracle's causal_depthwise_conv1d over a [B, C, 9] rolling state, from empty state, over 40 steps."""
    rng = torch.Generator().manual_seed(1)
    channels, steps = 24, 40
    xs = torch.randn(steps, 1, channels, generator=rng)
    weight = torch.randn(channels, 4, generator=rng)
    state, ring, got, ref = None, [torch.zeros(1, channels) for _ in range(9)], [], []
    for t in range(steps):
        p = t % 9
        taps = [ring[(p + 3 * j) % 9] for j in range(3)]
        got.append(sum(weight[:, j] * taps[j] for j in range(3)) + weight[:, 3] * xs[t])
        ring[p] = xs[t]
        out, state = causal_depthwise_conv1d(xs[t][:, :, None], weight, state, dilation=3)
        ref.append(out[:, :, 0])
    assert torch.allclose(torch.stack(got), torch.stack(ref), atol=1e-5)


def test_lean_gate_equals_oracle_gate():
    g = torch.randn(100000) * torch.logspace(-8, 1, 100000)
    oracle = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    lean = g * g.abs().clamp_min(1e-6).rsqrt()
    big = g.abs() >= 1e-6
    assert torch.allclose(lean[big], oracle[big], rtol=1e-5, atol=1e-7)
    # below the clamp both gates are |g| / 1e-3 <= 1e-3 vs 1e-3: sigmoid is 0.5 to 5e-4
    assert (torch.sigmoid(lean[~big]) - torch.sigmoid(oracle[~big])).abs().max() < 6e-4
    assert math.isclose(1.0 / math.sqrt(2048) * math.sqrt(2048), 1.0)


@pytest.mark.skipif(
    not __import__("pathlib").Path("/home/ttuser/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B").exists(),
    reason="real checkpoint absent",
)
def test_lm_head_shard_rows_and_ple_weight_shapes(checkpoint_dir):
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
    from models.demos.blackhole.qwen4_35b_a3b.tt.ple import PleWeights
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.embedding_head import LM_HEAD_NAME, VOCAB_PER_CHIP, lm_head_shard

    ck = Qwen4Checkpoint(checkpoint_dir)
    w = lm_head_shard(ck, 3)
    assert w.shape == (2048, VOCAB_PER_CHIP) and w.dtype == torch.bfloat16
    rows = torch.tensor([3 * VOCAB_PER_CHIP, 3 * VOCAB_PER_CHIP + 7, CFG.vocab_size - 1])
    assert torch.equal(w[:, [0, 7, VOCAB_PER_CHIP - 1]].t(), ck.tensor_rows(LM_HEAD_NAME, rows))
    p = PleWeights.load(ck, CFG)
    assert p.key.shape == (8192, 2048) and p.value.shape == (2048, 2048) and p.conv.shape == (8192, 1, 4)
