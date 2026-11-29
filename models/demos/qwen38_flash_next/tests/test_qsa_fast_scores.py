# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The QSA decode / verify block scores as two width-split matmuls (TEN-149, SlotQSAIndexer._fast_block_scores,
QWEN38_QSA_FAST_SCORES) against the stacked scores (_block_scores: one matmul, relu, a reshape to [1, n_heads, n,
width] and ttnn.sum over the heads), on the host.

1. A torch emulation of both pipelines with the device's arithmetic where they differ: the fp32 scores enter the head
   sum through the FPU, which reads them as TF32 (the stacked path's reduce, the fast path's head-sum matmul); the head
   sum adds them in fp32, heads in order; the scale in fp32, -inf on unseen blocks, the bf16 cast (round to nearest
   even), then top-k (ties to the lower block) and the ratio expansion. The selection is the same, bitwise, for n = 1
   .. 4 at widths up to 131,072 (top-512), with ties (small-integer keys), rows that see fewer than block_topk blocks
   (SENTINEL) and blocks past the query.
2. The real _index_rows on the torch stand-in (tests/slot_attention_standin.py) with fast_scores on and off: the same
   index rows, bitwise, at n = 1 .. 4; the fast path runs two matmuls and no relu / sum / transpose pass.
3. The program configs (tt/matmul_configs.py qsa_score_configs) pass the host checks (K blocks, output coverage, dest
   subblocks, estimated L1) at every decode width up to 262,144 (1M context) for n = 1 .. 8.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import slot_attention_standin as st
from models.demos.qwen38_flash_next.tests.slot_attention_standin import COLS, MAX_SEQ, RATIO, Dist
from models.demos.qwen38_flash_next.tt import matmul_configs as mc
from models.demos.qwen38_flash_next.tt.qsa_indexer import SENTINEL, IndexerConfig, head_sum_rows
from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows

GALAXY_GRID = ttnn.CoreCoord(12, 10)  # the Galaxy's compute grid with two command queues
N_HEADS, HEAD_DIM = 4, 128  # the checkpoint's indexer heads and head dim
TILE = 32
TOPK, EMU_RATIO = 512, 4  # the served block_topk (budget 2048 / ratio 4) and compress_ratio


# ---------------------------------------------------------------------------------------- 1. torch emulation


def _tf32(x, truncate):
    """fp32 -> TF32 (10 mantissa bits) as the FPU reads an fp32 operand: truncated, or rounded to nearest even."""
    bits = x.contiguous().view(torch.int32)
    drop = 13
    if not truncate:
        lsb = (bits >> drop) & 1
        bits = bits + ((1 << (drop - 1)) - 1) + lsb
    return (bits & ~((1 << drop) - 1)).view(torch.float32)


def _scores(q, keys, n):
    """The stacked-heads scores both paths compute first: relu(q_h . key) per stacked row h * n + i, fp32
    [32, width] (rows past n_heads * n zero, as the fast path's zero padding rows give)."""
    stacked = q.reshape(N_HEADS * n, HEAD_DIM).double()
    s = torch.relu(stacked @ keys.double().T).float()
    return torch.cat([s, s.new_zeros(TILE - N_HEADS * n, s.shape[-1])])


def _stacked_head_sum(s, n, truncate):
    """_block_scores: reshape to [n_heads, n, width], ttnn.sum over the heads (an FPU reduce of the transposed copy:
    TF32 operands, fp32 sum, heads in order)."""
    heads = _tf32(s[: N_HEADS * n], truncate).reshape(N_HEADS, n, -1)
    acc = torch.zeros_like(heads[0])
    for h in range(N_HEADS):
        acc = acc + heads[h]
    return acc


def _matmul_head_sum(s, n, truncate):
    """_fast_block_scores step 2: head_sum_rows [n, 32] times the scores, an FPU matmul over K = 32 (TF32 operands,
    fp32 accumulation in K order); the zero columns add exact zeros."""
    rows = head_sum_rows(n, N_HEADS)
    operand = _tf32(s, truncate)
    acc = torch.zeros(n, s.shape[-1])
    for j in range(TILE):
        acc = acc + rows[:, j : j + 1] * operand[j]
    return acc


def _select(head_sum, last, query):
    """scale (fp32), -inf past the query, bf16 cast, top-k with ties to the lower block, ratio expansion."""
    scaled = head_sum * HEAD_DIM**-0.5
    candidates = torch.where(last > query, torch.tensor(float("-inf")), scaled).to(torch.bfloat16).float()
    order = torch.sort(candidates, dim=-1, descending=True, stable=True).indices[..., :TOPK]
    finite = torch.gather(candidates, -1, order) > float("-inf")
    blocks = torch.where(finite, order, torch.tensor(SENTINEL))
    sentinel = blocks == SENTINEL
    return torch.cat([torch.where(sentinel, blocks, blocks * EMU_RATIO + o) for o in range(EMU_RATIO)], dim=-1)


@pytest.mark.parametrize("truncate", [True, False], ids=["tf32_truncate", "tf32_round"])
@pytest.mark.parametrize("keys", ["ties", "normal"])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [2 * TOPK, 8192, 131072])
def test_emulated_selection_same_blocks(width, n, keys, truncate):
    """The fast and the stacked pipelines select the same tokens, bitwise. Rows: the last near the end of the width
    (the latest blocks unseen by the earlier rows), one early (fewer than block_topk blocks seen: SENTINEL in its
    sparse part). keys "ties": small integers (many equal scores, many relu zeros, as bf16 top-k inputs have them);
    "normal": bf16-rounded Gaussians (full-mantissa fp32 scores, the TF32 and bf16 roundings matter)."""
    g = torch.Generator().manual_seed(width + 10 * n + (keys == "ties"))
    if keys == "ties":
        q = torch.randint(-2, 3, (N_HEADS, n, HEAD_DIM), generator=g).float()
        k = torch.randint(-1, 2, (width, HEAD_DIM), generator=g).float()
    else:
        q = torch.randn(N_HEADS, n, HEAD_DIM, generator=g).to(torch.bfloat16).float()
        k = torch.randn(width, HEAD_DIM, generator=g).to(torch.bfloat16).float()
    end = EMU_RATIO * width
    query = (end - n + torch.arange(n)).float().reshape(n, 1)
    query[0, 0] = EMU_RATIO * (TOPK // 2) + 1  # sees block_topk / 2 blocks
    last = (EMU_RATIO * torch.arange(width) + EMU_RATIO - 1).float().reshape(1, width)
    s = _scores(q, k, n)
    want = _select(_stacked_head_sum(s, n, truncate), last, query)
    got = _select(_matmul_head_sum(s, n, truncate), last, query)
    assert torch.equal(got, want)
    assert int((got[0] == SENTINEL).sum()) == EMU_RATIO * (TOPK - TOPK // 2), "the early row's missing blocks"
    if n > 1:  # the latest row never picks a block past its own position
        assert int(got[-1].max()) <= int(query[-1, 0]) + EMU_RATIO - 1


def test_head_sum_rows(expect_error):
    """Row i of head_sum_rows is 1 at the stacked rows of query i (h * n + i, ttnn.reshape of [1, n_heads, n, D] to
    [1, 1, n_heads * n, D]) and 0 elsewhere, the padding columns included."""
    for n in (1, 3, 8):
        rows = head_sum_rows(n, N_HEADS)
        assert rows.shape == (n, TILE)
        heads = torch.arange(N_HEADS * n).reshape(N_HEADS, n)  # stacked row of (head, query)
        for i in range(n):
            assert rows[i].nonzero().flatten().tolist() == heads[:, i].tolist()
        assert rows.sum() == N_HEADS * n and set(rows.unique().tolist()) <= {0.0, 1.0}
    with expect_error(AssertionError, "exceed"):
        head_sum_rows(9, N_HEADS)


# ------------------------------------------------------------------------------ 2. the real code on the stand-in


def _indexer(monkeypatch, seed):
    tt = st.TorchTT()
    st.patch_modules(monkeypatch, tt)
    idx = st.make_attention(seed).indexer
    g = torch.Generator().manual_seed(seed + 1)
    idx._block_cache.data.copy_(torch.randint(-4, 5, idx._block_cache.data.shape, generator=g).float() / 4)
    return tt, idx


def _rows(idx, n, width):
    end = RATIO * width
    positions = torch.tensor([end - n, end - n - 5, st.BUDGET + 4, 9])
    active = torch.ones(COLS, dtype=torch.bool)
    steps = [st.decode_step(idx, positions + t, active, width) for t in range(n)]
    return steps[0].qsa if n == 1 else verify_attention_rows(steps, [], MAX_SEQ).qsa


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [16, MAX_SEQ // RATIO])
def test_index_rows_fast_equals_stacked(n, width, monkeypatch):
    """_index_rows with fast_scores on and off: the same index rows, bitwise (scores of small dyadic values: exact in
    both); the fast path runs the two matmuls, a pad of the stacked rows and no relu / sum / transpose pass."""
    tt, idx = _indexer(monkeypatch, seed=n * 10 + width)
    qsa = _rows(idx, n, width)
    g = torch.Generator().manual_seed(width + n)
    q = torch.randint(-4, 5, (COLS, 1, st.NHI, n, st.HDI), generator=g).float() / 4
    out = {}
    for fast in (True, False):
        idx.cfg = replace(idx.cfg, fast_scores=fast)
        tt.ops, tt.counts = 0, {}
        out[fast] = (idx._index_rows(Dist(q.clone()), qsa).data, dict(tt.counts))
    assert torch.equal(out[True][0], out[False][0])
    fast_counts, stacked_counts = out[True][1], out[False][1]
    assert fast_counts["matmul"] == 2 and stacked_counts["matmul"] == 1
    assert fast_counts.get("pad") == 1  # n * NHI < 32 stacked rows
    for op in ("relu", "sum", "transpose"):
        assert op not in fast_counts, fast_counts
    assert "relu" in stacked_counts and "sum" in stacked_counts


def test_score_plan_falls_back(monkeypatch):
    """No plan (the stacked scores) with fast_scores off, or when the stacked heads exceed one tile row; the plans are
    kept per (n, width)."""
    _, idx = _indexer(monkeypatch, seed=3)
    plan = idx._score_plan(2, 32)
    assert plan is not None and idx._score_plan(2, 32) is plan
    assert plan[0].fused_activation.op_type == ttnn.UnaryOpType.RELU and plan[1].fused_activation is None
    assert idx._score_plan(TILE // st.NHI + 1, 32) is None  # 17 queries x 2 heads > 32 rows
    idx.cfg = replace(idx.cfg, fast_scores=False)
    assert idx._score_plan(2, 32) is None


def test_the_switch_reaches_the_indexer():
    """args.qsa_fast_scores (RunConfig.apply_to_args) -> IndexerConfig.fast_scores; on when the args lack it."""
    text = SimpleNamespace(
        indexer_kv_heads=1,
        indexer_n_heads=N_HEADS,
        indexer_head_dim=HEAD_DIM,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    args = SimpleNamespace(
        dim=2560,
        hf_config=SimpleNamespace(get_text_config=lambda: text),
        rope_tables=SimpleNamespace(dim=64),
        qsa_tail_rows={},
    )
    assert IndexerConfig.from_args(args).fast_scores
    args.qsa_fast_scores = False
    assert not IndexerConfig.from_args(args).fast_scores


# ------------------------------------------------------------------------------------------- 3. program configs

WIDTHS = [1 << e for e in range(9, 19)]  # 512 .. 262,144 blocks: every decode trace width up to 1M context


@pytest.mark.parametrize("n", range(1, 9))
@pytest.mark.parametrize("width", WIDTHS)
def test_score_configs_pass_the_checks(width, n):
    """Both configs pass check() (K blocks, coverage, dest subblocks, output blocks, estimated L1 under the budget) on
    the Galaxy grid; whole K per block; the output blocks at most QSA_SCORES_MAX_OUT_BLOCK_W tiles; every column
    covered and no more than one block's worth of idle columns per core."""
    configs, problems = mc.qsa_score_configs(width, n, N_HEADS, HEAD_DIM, GALAXY_GRID)
    assert problems == []
    cores = GALAXY_GRID.x * GALAXY_GRID.y
    for mm, config in zip(mc.qsa_score_matmuls(width, n, N_HEADS, HEAD_DIM), configs):
        mt, kt, nt = mm.tiles
        assert mt == 1 and config.in0_block_w == kt
        assert config.out_block_w <= mc.QSA_SCORES_MAX_OUT_BLOCK_W
        assert config.per_core_N % config.out_block_w == 0
        assert config.per_core_N * cores >= nt
        assert config.per_core_N - config.out_block_w < -(-nt // cores)  # blocks round the share up by < one block
        l1 = mc.l1_estimate(config, mm.weight_dtype, out_dtype=mm.output_dtype)
        assert l1 <= mc.L1_CB_BUDGET_BYTES, (mm.name, l1)


def test_score_configs_shapes():
    """qsa_scores: the stacked heads (one tile row) x head_dim against the width, bf16 keys, relu fused, fp32 out;
    qsa_head_sum: n rows x the 32 stacked rows against the fp32 scores. More than one tile row of stacked heads: no
    configs."""
    scores, head_sum = mc.qsa_score_matmuls(131072, 4, N_HEADS, HEAD_DIM)
    assert scores.tiles == (1, 4, 4096) and scores.activation == "relu" and scores.weight_dtype == ttnn.bfloat16
    assert head_sum.tiles == (1, 1, 4096) and head_sum.activation is None and head_sum.weight_dtype == ttnn.float32
    assert scores.output_dtype == head_sum.output_dtype == ttnn.float32
    configs, problems = mc.qsa_score_configs(131072, 9, N_HEADS, HEAD_DIM, GALAXY_GRID)
    assert configs is None and problems
    configs, _ = mc.qsa_score_configs(262144, 4, N_HEADS, HEAD_DIM, GALAXY_GRID)
    assert [(c.per_core_N, c.out_block_w) for c in configs] == [(70, 14), (70, 14)]  # 8,192 tiles over 118 cores
