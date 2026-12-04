# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Rows per device of the benchmark's backends on the packed order (bench_tt.py: fa, sol_attn, subblock, dba). No
device is opened.

A block-scoring backend means what its name says only on the blocks of the whole sequence, and the structured inputs
compare methods only when their runs are whole blocks of every backend. Both fail silently on other rows: at the 10 s
and 15 s working points (9,184 and 13,664 rows per device, 32 modulo 64) subblock kept the same share of the blocks
with a PCC against dense attention of 0.42 and 0.40, against 0.91 on whole blocks.

Run: pytest models/tt_dit/benchmarks/sparse_ring_attention/test_bench_layout.py
"""

import math

import pytest
import torch

from models.tt_dit.benchmarks.sparse_ring_attention import bench_tt
from models.tt_dit.layers.block_cell_prepass import SCORING, real_blocks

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
