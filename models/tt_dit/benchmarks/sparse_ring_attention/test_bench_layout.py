# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Rows per device of the benchmark's backends on the packed order (bench_tt.py: fa, sol_attn, subblock, dba). No
device is opened.

A block-scoring backend means what its name says only on the blocks of the whole sequence, and the structured inputs
compare methods only when their runs are whole blocks of every backend. Both fail silently on other rows: at the 10 s
and 15 s working points (9,184 and 13,664 rows per device, 32 modulo 64) subblock kept the same share of the blocks
with a PCC against dense attention of 0.42 and 0.40, against 0.91 on whole blocks.

Also the CPU reference mask a dba or subblock record is compared with (`reference_block_mask`, `mask_difference`):
it is the reference module's pre-pass where every token is real, and leaves padding out where the sequence ends
inside a shard, a block or a cell.

Run: pytest models/tt_dit/benchmarks/sparse_ring_attention/test_bench_layout.py
"""

import math

import pytest
import torch

from models.tt_dit.benchmarks.sparse_ring_attention import bench_tt
from models.tt_dit.layers.block_cell_prepass import SCORING, real_blocks
from models.tt_dit.layers.block_cell_score import CELL
from models.tt_dit.layers.block_scoring_reference import DBA, SUBBLOCK, block_scores, expand_block_mask, select_blocks
from models.tt_dit.layers.block_select import TOP_K, TOP_P

SP = 8
SECONDS = sorted(bench_tt.WORKING_ROWS)
RANDN = {"generator": "randn"}
STRUCTURED = {"generator": "structured", "run_tokens": str(bench_tt.STRUCTURED_RUN)}
# Rows per device of the block-scoring backends at 5, 10 and 15 s: whole 128-token blocks.
WHOLE_BLOCK_ROWS = {5: 4736, 10: 9216, 15: 13696}


def _tokens(seconds: int) -> int:
    return sum(bench_tt.h3_t2va_shape(seconds)[0].values())


def _rows(backend: str, seconds: int, meta: dict, user_cfg: dict | None = None) -> int:
    """Rows per device of a backend's run, as main() and Bench derive them."""
    rows = bench_tt.rows_for(_tokens(seconds), bench_tt.run_tokens(meta), SP)
    return bench_tt.backend_rows(backend, bench_tt.backend_config(backend, user_cfg or {}), rows)


@pytest.mark.parametrize("meta", [RANDN, STRUCTURED], ids=["randn", "structured"])
@pytest.mark.parametrize("seconds", SECONDS)
@pytest.mark.parametrize("backend", bench_tt.CELL_BACKENDS)
def test_scored_blocks_are_the_blocks_of_the_sequence(backend, seconds, meta):
    """At its defaults a block-scoring backend holds whole scored blocks per device, so that block ``v`` of shard
    ``s`` is block ``s * rows / B + v`` of the sequence and the real blocks are SGLang's and the paper's
    ``ceil(T / B)``."""
    block = SCORING[backend][1]
    total, rows = _tokens(seconds), _rows(backend, seconds, meta)
    assert rows == WHOLE_BLOCK_ROWS[seconds]
    assert rows % block == 0
    tokens = bench_tt.shard_tokens(total, rows, SP)
    assert sum(tokens) == total
    assert real_blocks(tokens, block) == math.ceil(total / block)


@pytest.mark.parametrize("seconds", SECONDS)
def test_structured_runs_are_whole_blocks(seconds):
    """On structured inputs every packed-order backend runs at the same rows per device, a multiple of the run, and
    the run is a multiple of every block size: each run is whole blocks of each of them, on every shard."""
    rows = {backend: _rows(backend, seconds, STRUCTURED) for backend in bench_tt.PACKED_BACKENDS}
    assert len(set(rows.values())) == 1, rows
    run = bench_tt.run_tokens(STRUCTURED)
    assert run == bench_tt.STRUCTURED_RUN
    assert all(r % run == 0 for r in rows.values()), rows
    assert run % bench_tt.BLOCK == 0 and all(run % SCORING[b][1] == 0 for b in bench_tt.CELL_BACKENDS)


@pytest.mark.parametrize("seconds", SECONDS)
def test_other_inputs_keep_the_working_point(seconds):
    """Inputs without runs: fa and sol_attn stay at the working point, and take row_multiple from the config."""
    for backend in ("fa", "sol_attn"):
        assert _rows(backend, seconds, RANDN) == bench_tt.WORKING_ROWS[seconds]
        assert _rows(backend, seconds, RANDN, {"row_multiple": 128}) == WHOLE_BLOCK_ROWS[seconds]


def test_partial_blocks_are_refused():
    """A row_multiple that leaves a partial scored block per device raises instead of scoring other blocks."""
    with pytest.raises(AssertionError, match="whole 64-token blocks"):
        bench_tt.backend_rows("subblock", bench_tt.backend_config("subblock", {"row_multiple": 32}), 9184)
    with pytest.raises(AssertionError, match="whole 128-token blocks"):
        bench_tt.backend_rows("dba", bench_tt.backend_config("dba", {"row_multiple": 64}), 4800)
    assert bench_tt.backend_rows("subblock", bench_tt.backend_config("subblock", {"row_multiple": 128}), 9184) == 9216


def test_run_tokens_metadata():
    assert bench_tt.run_tokens(RANDN) == 1 and bench_tt.run_tokens({}) == 1
    assert bench_tt.run_tokens({"generator": "structured"}) == bench_tt.STRUCTURED_RUN  # written before the key
    assert bench_tt.run_tokens({"generator": "structured", "run_tokens": "256"}) == 256


def test_structured_generator_starts_a_run_every_run_tokens(monkeypatch):
    """The generator's runs start at the multiples of its `run_tokens` metadata, which the rows per device follow:
    the direction of Q (its mean over the heads) changes only there."""
    segments = {"text": 39, "condition": 0, "audio": 61, "video": 2000}
    monkeypatch.setattr(bench_tt, "h3_t2va_shape", lambda seconds: (segments, (2, 25, 40)))
    qkv, meta = bench_tt.structured_inputs(5, seed=0, gain=0.72)
    run = bench_tt.run_tokens(meta)
    assert meta["generator"] == "structured" and run == bench_tt.STRUCTURED_RUN
    direction = torch.nn.functional.normalize(qkv["q"][0].float().mean(dim=1), dim=-1)  # [T, D]
    same = (direction[:-1] * direction[1:]).sum(-1)  # token t against token t + 1
    changes = (same < 0.3).nonzero().flatten() + 1
    assert changes.numel() >= 8 and bool((changes % run == 0).all()), changes.tolist()


# ----------------------------------------------------------------------------- the CPU reference mask of a record

MASK_HEADS, MASK_SHARDS, MASK_ROWS, MASK_DIM = 3, 4, 256, 32
MASK_CASES = [
    pytest.param(DBA, TOP_P, 0.9, id="dba-top_p"),
    pytest.param(DBA, TOP_K, 2, id="dba-top_k"),
    pytest.param(SUBBLOCK, TOP_K, 3, id="subblock-top_k"),
    pytest.param(SUBBLOCK, TOP_P, 0.9, id="subblock-top_p"),
]


def _mask_inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded Q and K [1, H, S * rows, D] as bf16 values, runs of 64 tokens sharing a direction."""
    g = torch.Generator().manual_seed(seed)
    n = MASK_SHARDS * MASK_ROWS
    topics = torch.randn(5, MASK_DIM, generator=g)
    shared = topics[torch.randint(0, 5, (n // 64,), generator=g).repeat_interleave(64)]
    q, k = (shared + 0.7 * torch.randn(MASK_HEADS, n, MASK_DIM, generator=g) for _ in range(2))
    return q.bfloat16().float()[None], k.bfloat16().float()[None]


def _literal_mask(q: torch.Tensor, k: torch.Tensor, mode: str, rule: str, value) -> torch.Tensor:
    """The reference module's pre-pass on a sequence of whole blocks with every token real, as 64-token blocks:
    bool [H, N / 64, N / 64]. top-p of subblock runs on the weights its log scores stand for."""
    block = SCORING[mode][1]
    scores = block_scores(q[0], k[0], mode, block, CELL)
    if mode == SUBBLOCK and rule == TOP_P:
        scores = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    kept, _ = select_blocks(scores, **{"tau" if rule == TOP_P else "top_k": value})
    return expand_block_mask(kept, block // bench_tt.BLOCK)


def _embedded(literal: torch.Tensor, shards: list[int]) -> torch.Tensor:
    """A mask [H, n, n] on the first n 64-token blocks of the sequence as [H, len(shards), nb64, S, nb64]."""
    nb64 = MASK_ROWS // bench_tt.BLOCK
    full = torch.zeros(literal.shape[0], MASK_SHARDS * nb64, MASK_SHARDS * nb64, dtype=torch.bool)
    n = literal.shape[-1]
    full[:, :n, :n] = literal
    return full.reshape(-1, MASK_SHARDS, nb64, MASK_SHARDS, nb64)[:, shards]


@pytest.mark.parametrize(("mode", "rule", "value"), MASK_CASES)
def test_reference_mask_is_the_reference_prepass(mode, rule, value):
    """Every token real: `reference_block_mask` is `block_scores` and `select_blocks` (`block_mask_prepass`) with
    `expand_block_mask`, on the rows of the asked shards and heads."""
    q, k = _mask_inputs(seed=3)
    heads, shards = [0, MASK_HEADS - 1], [0, MASK_SHARDS - 1]
    full = (MASK_ROWS,) * MASK_SHARDS
    got = bench_tt.reference_block_mask(q, k, mode, rule, value, full, MASK_ROWS, heads, shards)
    expected = _embedded(_literal_mask(q, k, mode, rule, value), shards)[heads]
    assert got.dtype == torch.bool and got.shape == expected.shape
    assert torch.equal(got, expected)
    assert bool(got.any(dim=-1).any(dim=-1).all()), "a real query block keeps no block"


@pytest.mark.parametrize(("mode", "rule", "value"), MASK_CASES)
@pytest.mark.parametrize("cut", [0, 3], ids=["whole_blocks", "ragged_cell"])
def test_reference_mask_leaves_padding_out(mode, rule, value, cut):
    """The sequence ends inside shard 2 and shard 3 is empty: the mask is the reference pre-pass of the real tokens
    alone, whatever the padding holds. With `cut` the last cell has 13 real tokens: a fold over them (dba), their
    mean (subblock)."""
    q, k = _mask_inputs(seed=4)
    real = 2 * MASK_ROWS + 128 - cut
    tokens = (MASK_ROWS, MASK_ROWS, 128 - cut, 0)
    shards = [0, 2, 3]
    heads = list(range(MASK_HEADS))
    got = bench_tt.reference_block_mask(q, k, mode, rule, value, tokens, MASK_ROWS, heads, shards)

    def truncated(x: torch.Tensor) -> torch.Tensor:
        x = x[:, :, : real + cut].double()
        x[:, :, real:] = 0.0  # a fold adds nothing for a missing token
        if mode == SUBBLOCK and cut:  # the mean over 16 of the real tokens times 16 / n is their mean
            x[:, :, real + cut - CELL : real] *= CELL / (CELL - cut)
        return x

    expected = _embedded(_literal_mask(truncated(q), truncated(k), mode, rule, value), shards)
    assert torch.equal(got, expected)
    assert not bool(got[:, 2].any()), "the empty shard keeps a block"
    assert not bool(got[:, :, :, 3].any()), "a block of the empty shard is kept"
    # The padding takes no part: other values there give the same mask.
    junk = [x.clone() for x in (q, k)]
    for x in junk:
        x[:, :, real:] = 7.0
    assert torch.equal(bench_tt.reference_block_mask(*junk, mode, rule, value, tokens, MASK_ROWS, heads, shards), got)


def test_mask_difference_counts_every_wrong_bit():
    """`mask_difference` on a device-layout mask [S, H, nb_pad, S * nb_pad]: zero for the reference itself, and one
    bit for every entry that differs, an entry set on a block without a real token included."""
    q, k = _mask_inputs(seed=5)
    tokens = (MASK_ROWS, MASK_ROWS, 125, 0)
    heads, shards = [0, MASK_HEADS - 1], [0, 2]
    every = list(range(MASK_SHARDS))
    nb64, nb_pad = MASK_ROWS // bench_tt.BLOCK, 32
    reference = bench_tt.reference_block_mask(q, k, SUBBLOCK, TOP_K, 3, tokens, MASK_ROWS, heads, shards)
    whole = bench_tt.reference_block_mask(q, k, SUBBLOCK, TOP_K, 3, tokens, MASK_ROWS, list(range(MASK_HEADS)), every)
    device = torch.zeros(MASK_SHARDS, MASK_HEADS, nb_pad, MASK_SHARDS, nb_pad, dtype=torch.int64)
    device[:, :, :nb64, :, :nb64] = whole.permute(1, 0, 2, 3, 4)
    device = device.reshape(MASK_SHARDS, MASK_HEADS, nb_pad, MASK_SHARDS * nb_pad)
    same = bench_tt.mask_difference(device, reference, tokens, heads, shards)
    real64 = [4, 4, 2, 0]
    assert same["mask_bits_compared"] == len(heads) * (real64[0] + real64[2]) * sum(real64)
    assert same["mask_diff_bits"] == 0 and same["mask_diff_fraction_vs_cpu_reference"] == 0.0
    assert same["reference_kept_fraction_on_slice"] == int(reference.sum()) / same["mask_bits_compared"]
    assert same["mask_kept_fraction_on_slice"] == same["reference_kept_fraction_on_slice"]

    wrong = device.clone()
    wrong[0, 0, 1, 0] ^= 1  # a real block pair of the slice
    wrong[2, MASK_HEADS - 1, 0, 3 * nb_pad + 1] = 1  # a key block of the empty shard
    wrong[2, 0, nb64 + 5, 0] = 1  # a pad query block
    wrong[1, 0, 0, 0] ^= 1  # outside the slice (shard 1): not counted
    wrong[0, 1, 0, 0] ^= 1  # outside the slice (head 1): not counted
    differs = bench_tt.mask_difference(wrong, reference, tokens, heads, shards)
    assert differs["mask_diff_bits"] == 3
    assert differs["mask_diff_fraction_vs_cpu_reference"] == 3 / same["mask_bits_compared"]
    # Of the three, only the flipped pair of real blocks moves the device's kept share of the real pairs.
    assert differs["reference_kept_fraction_on_slice"] == same["reference_kept_fraction_on_slice"]
    step = 1 / same["mask_bits_compared"]
    moved = differs["mask_kept_fraction_on_slice"] - same["mask_kept_fraction_on_slice"]
    assert abs(abs(moved) - step) < 1e-12
