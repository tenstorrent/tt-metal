# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38SlotAttention (gated attention + QSA indexer, one user per chip) on Galaxy (8, 4) with Flash-Next dims
(random weights), against the official HF Qwen4ExpTextAttention run on each user's own sequence.

The users of a case have different prompt lengths; they are prefilled together in chunks (a user drops out after its
prompt), then every user decodes at its own position. Each user's outputs must match HF (PCC >= 0.99). A decode row
whose top-k boundary falls on tied block scores (relu zeroes many with random weights; the device scores are bf16)
may legitimately keep a different block than HF: such rows are gated at TIED_PCC instead (README [^sel]).

Cases: the QSA budget lowered to 256 on both sides (all 32 chips, short prompts), the real 2048 budget (8 users,
prompts above it), and the served YaRN RoPE at positions up to 1,048,575 (RoPE offset: the caches are indexed from 0)
with a plain-RoPE control that must fail. KV caches in fp8 (the served format) and bf16. Hardware only (sparse_sdpa).
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.rope import RopeConfig, RopeTables
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk, Qwen38SlotAttention
from models.demos.qwen38_flash_next.tt.slots import per_chip, per_chip_positions
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99
# Block scores closer than this (relative to the query's top score) count as tied (as in test_qsa_indexer.py).
SCORE_TOL = 0.01
# A tied row may keep other blocks than HF: its output is close, not equal. With random weights most decode rows above
# the budget are tied at SCORE_TOL, so they are gated loosely rather than skipped.
TIED_PCC = 0.98
ONE_M = 1 << 20
pytestmark = pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")


def _build(mesh_device, budget, max_seq_len, kv_dtype, yarn=False, device_rope=None):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    overrides = {"rope_parameters": ref.YARN_ROPE_PARAMETERS} if yarn else {}
    cfg = ref.text_config(indexer_budget=budget, **overrides)
    args = Qwen38FlashNextModelArgs(
        mesh_device, max_batch_size=1, max_seq_len=max_seq_len, **({"hf_config": cfg} if yarn else {})
    )
    tables = device_rope or args.rope_tables
    hf_attn = ref.attention(cfg)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget, rope=tables)
    attn = Qwen38SlotAttention(
        mesh_device, args, ref.state_dict(hf_attn), TT_CCL(mesh_device), indexer_cfg=indexer_cfg, kv_dtype=kv_dtype
    )
    return cfg, hf_attn, attn, tables, indexer_cfg


def _run(mesh_device, attn, tables, x, lengths, chunk, steps, ratio, offset=0):
    """x [rows, cols, total, dim]: each chip's user's tokens. Prefill the first lengths[r, c] (0: no user) together in
    chunks, then `steps` decode steps of every user. -> ({(r, c): prefill output [L, dim]}, {(r, c): [steps, dim]})."""
    rows, cols, total, dim = x.shape
    users = (lengths > 0).nonzero().tolist()
    pre = {tuple(u): [] for u in users}
    attn.set_rope_offset(offset)
    longest = int(lengths.max())
    for start in range(0, longest, chunk):
        n = min(chunk, -(-(longest - start) // 128) * 128)
        valid = (lengths - start).clamp(0, n)
        ends = (lengths > start) & (lengths <= start + n)
        xs = torch.zeros(rows, 1, cols * n, dim)
        for r, c in users:
            v = int(valid[r, c])
            xs[r, 0, c * n : c * n + v] = x[r, c, start : start + v]
        piece = PrefillChunk.build(mesh_device, start, n, valid, ends, ratio)
        cos, sin = tables.prefill(mesh_device, n, start=offset + start)
        y = per_device(
            mesh_device, attn.forward_prefill_slots(to_rows(mesh_device, xs.to(torch.bfloat16)), cos, sin, piece)
        )
        piece.free()
        for r, c in users:
            pre[(r, c)].append(y[r, c, c * n : c * n + int(valid[r, c])])
    pre = {u: torch.cat(p) for u, p in pre.items()}

    active = lengths > 0
    dec = {tuple(u): [] for u in users}
    for step in range(steps):
        positions = torch.where(active, lengths + step, torch.zeros_like(lengths))
        xs = torch.zeros(rows, 1, cols, dim)
        for r, c in users:
            xs[r, 0, c] = x[r, c, int(positions[r, c])]
        cos_h, sin_h = tables.host((positions + offset).flatten())
        shape = (rows, cols, 1, cos_h.shape[-1])
        cos, sin = (
            per_chip(mesh_device, t.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for t in (cos_h, sin_h)
        )
        write = per_chip_positions(mesh_device, torch.where(active, positions, torch.tensor(0xFFFFFFFF)))
        y = per_device(
            mesh_device,
            attn.forward_decode_slots(to_rows(mesh_device, xs.to(torch.bfloat16)), cos, sin, write, positions, active),
        )
        for r, c in users:
            dec[(r, c)].append(y[r, c, c])
    return pre, {u: torch.stack(d) for u, d in dec.items()}


def _check(mesh_device, cfg, hf_attn, indexer_cfg, x, lengths, steps, pre, dec, offset=0):
    """Each user against HF on its own sequence. Returns the failed checks."""
    failed = []
    k = indexer_cfg.block_topk
    for (r, c), out in pre.items():
        L = int(lengths[r, c])
        seq = x[r, c : c + 1, : L + steps]
        hf = ref.run_attention(hf_attn, cfg, seq, offset)[0]  # [L + steps, dim]
        p = pcc(out, hf[:L])
        print(f"user ({r}, {c}) prefill {L}: PCC {p:.6f}")
        if p < PCC:
            failed.append(f"user ({r}, {c}) prefill {L}: PCC {p:.6f}")
        scores = ref.qsa_block_scores(hf_attn.indexer, cfg, seq, offset)[0]
        for i in range(steps):
            t = L + i
            p = pcc(dec[(r, c)][i], hf[t])
            s = scores[t][torch.isfinite(scores[t])].sort(descending=True).values
            if s.numel() > k and s[k - 1] - s[k] <= SCORE_TOL * s[0]:
                print(f"user ({r}, {c}) decode at {offset + t}: tied blocks at the top-k boundary, PCC {p:.6f}")
                if p < TIED_PCC:
                    failed.append(f"user ({r}, {c}) decode at {offset + t} (tied): PCC {p:.6f}")
                continue
            print(f"user ({r}, {c}) decode at {offset + t}: PCC {p:.6f}")
            if p < PCC:
                failed.append(f"user ({r}, {c}) decode at {offset + t}: PCC {p:.6f}")
    return failed


def _case(mesh_device, budget, lengths, chunk, steps, kv_dtype, yarn=False, offset=0, device_rope=None, seed=2):
    rows, cols = mesh_device.shape
    longest = int(lengths.max()) + steps
    max_seq_len = ONE_M if offset else -(-longest // 128) * 128
    cfg, hf_attn, attn, tables, indexer_cfg = _build(mesh_device, budget, max_seq_len, kv_dtype, yarn, device_rope)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, longest, cfg.hidden_size, generator=g).to(torch.bfloat16)
    pre, dec = _run(mesh_device, attn, tables, x, lengths, chunk, steps, indexer_cfg.compress_ratio, offset)
    return _check(mesh_device, cfg, hf_attn, indexer_cfg, x, lengths, steps, pre, dec, offset)


def _lengths(mesh_device, low, high, users=None, seed=0):
    """A prompt length per chip in [low, high); users: only that many chips (spread over rows and columns)."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(low, high, (rows, cols), generator=g)
    if users is not None:
        keep = torch.zeros(rows, cols, dtype=torch.bool)
        for i in range(users):
            keep[i % rows, (i + i // rows) % cols] = True
        lengths = torch.where(keep, lengths, torch.zeros_like(lengths))
    return lengths


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("kv_dtype", [ttnn.fp8_e4m3, ttnn.bfloat16], ids=["fp8", "bf16"])
def test_slot_attention_budget256_matches_hf(mesh_device, kv_dtype):
    """32 users of 130..399 tokens (the indexer turns on above 259), chunks of 128, 4 decode steps."""
    failed = _case(mesh_device, 256, _lengths(mesh_device, 130, 400), 128, 4, kv_dtype)
    assert not failed, f"{len(failed)} checks failed, first: {failed[0]}"


@torch.no_grad()
@parametrize_galaxy()
def test_slot_attention_real_budget_matches_hf(mesh_device):
    """8 users of 2060..4199 tokens at the real 2048 budget, chunks of 1024 (the third chunk crosses the budget)."""
    failed = _case(mesh_device, 2048, _lengths(mesh_device, 2060, 4200, users=8), 1024, 3, ttnn.fp8_e4m3)
    assert not failed, f"{len(failed)} checks failed, first: {failed[0]}"


# Long positions: across the trained context's end (262143 -> 262144), the middle of the extension, and the last
# window, whose decode ends at position 1,048,575.
@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("kv_dtype", [ttnn.fp8_e4m3, ttnn.bfloat16], ids=["fp8", "bf16"])
@pytest.mark.parametrize("offset", [0, 262016, 524288, ONE_M - 4096 - 8], ids=["0", "262016", "524288", "last"])
def test_slot_attention_yarn_matches_hf(mesh_device, offset, kv_dtype):
    """The served YaRN RoPE: 4 users of ~4K tokens at positions offset.., 8 decode steps."""
    lengths = _lengths(mesh_device, 4000, 4097, users=4)
    failed = _case(mesh_device, 2048, lengths, 1024, 8, kv_dtype, yarn=True, offset=offset)
    assert not failed, f"{len(failed)} checks failed, first: {failed[0]}"


@torch.no_grad()
@parametrize_galaxy()
def test_slot_attention_plain_rope_fails_the_yarn_reference(mesh_device):
    """Control: plain RoPE tables on device against the YaRN reference must fail the checks above."""
    cfg = ref.text_config(rope_parameters={**ref.YARN_ROPE_PARAMETERS, "rope_type": "default"})
    plain = RopeTables(RopeConfig.from_text_config(cfg), ONE_M)
    lengths = _lengths(mesh_device, 4000, 4097, users=4)
    failed = _case(mesh_device, 2048, lengths, 1024, 8, ttnn.fp8_e4m3, yarn=True, offset=524288, device_rope=plain)
    assert failed, "plain RoPE tables passed the YaRN checks: the test cannot detect a missing YaRN"
    print(f"control: {len(failed)} checks failed with plain RoPE, as expected")
