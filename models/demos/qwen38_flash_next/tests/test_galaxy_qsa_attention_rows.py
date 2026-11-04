# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38Attention (gated full attention + QSA indexer, 2D TP) prefill on Galaxy (8, 4) with Flash-Next dims
(random weights), against the official HF Qwen4ExpTextAttention. This is the one-user-per-mesh-row layout
(Qwen38FlashNextModel without slot_users); test_galaxy_qsa_attention.py covers Qwen38SlotAttention.

Each mesh row prefills its own sequence; every chip's output (full all-reduce over the row) must match its row's
reference. Below the budget the indexer is off and attention is plain causal. Above it, two references:
- the HF attention given the device indexer's selection: checks that the block applies the mask,
- the HF attention with its own indexer: the end-to-end result (the two indexers may keep different tied blocks).

On the simulator the attention core runs from plain ops instead of SDPA (see tt/attention.py). Attention over the
real budget (T > 2051) does not finish within hours on the 32-chip simulator, so the budget-256 cases shrink the
indexer budget on both sides (HF and device): the same code paths at a few hundred tokens. The real-budget cases
(budget 2048) run on hardware only.
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tests.test_qsa_indexer import _device_kept, _selection_errors
from models.demos.qwen38_flash_next.tt.attention import Qwen38Attention
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig, Qwen38QSAIndexer
from models.demos.qwen38_flash_next.tt.rope import RopeConfig, RopeTables
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99
# Block scores closer than this (relative to the query's top score) are treated as tied: the bf16 device scores
# cannot order them reliably. The same tolerance as in test_qsa_indexer.py.
SCORE_TOL = 0.01


def _real_budget(*values, id):
    """A case at the real 2048-token budget: hardware only, it does not finish on the 32-chip simulator."""
    reason = "attention over the real QSA budget takes hours on the 32-chip simulator"
    return pytest.param(*values, id=id, marks=pytest.mark.skipif(ON_SIMULATOR, reason=reason))


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, seq_len",
    [
        pytest.param(256, 64, id="budget256-64"),  # below the budget: indexer off
        pytest.param(256, 384, id="budget256-384"),  # above it: 96 blocks, 64 kept per query
        # The real budget, at the lengths of the single-chip indexer tests: padded (2070), just above it (2176: 544
        # blocks, 512 kept), and half of the blocks dropped (4096).
        _real_budget(2048, 2070, id="budget2048-2070"),
        _real_budget(2048, 2176, id="budget2048-2176"),
        _real_budget(2048, 4096, id="budget2048-4096"),
    ],
)
def test_qsa_attention_prefill_matches_hf(mesh_device, budget, seq_len):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=-(-seq_len // 128) * 128)
    cfg = ref.text_config(indexer_budget=budget)
    hf_attn = ref.attention(cfg)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget)
    attn = Qwen38Attention(mesh_device, args, ref.state_dict(hf_attn), TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(rows, seq_len, args.dim, generator=g).to(torch.bfloat16)
    cos, sin = args.rope_tables.prefill(mesh_device, seq_len)
    x_tt = to_rows(mesh_device, x[:, None])
    out = per_device(mesh_device, attn.forward_prefill(x_tt, cos, sin))  # [rows, cols, T, H]

    what = f"budget={budget} T={seq_len}"
    hf = ref.run_attention(hf_attn, cfg, x)  # the HF indexer selects per row (keeps everything below the budget)
    worst = assert_rows_match(out, hf, PCC, f"attention vs HF {what}")
    print(f"QSA attention {what}: device vs HF (its own indexer), worst chip PCC {worst:.6f}")

    if seq_len // indexer_cfg.compress_ratio > indexer_cfg.block_topk:
        # Same selection on both sides: run the device indexer alone and feed its selection to the HF attention.
        kept = _device_kept(mesh_device, attn.indexer.forward_prefill(x_tt, cos, sin), seq_len, what)  # [r, c, T, T]
        same = torch.stack(
            [ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], kept[r, 0])[0] for r in range(rows)]
        )
        worst = assert_rows_match(out, same, PCC, f"attention vs HF with the device selection {what}")
        print(f"QSA attention {what}: device vs HF with the device selection, worst chip PCC {worst:.6f}")
        # With random weights, dense attention is itself close to the sparse result, so the PCC gate alone would not
        # notice an ignored mask: on the queries that drop blocks, the device must also be clearly closer to sparse
        # than dense is. (Over all queries the mask changes too little at the real budget: at T=2176 only 125 of
        # 2176 queries drop 32 of their blocks.) Each mesh row has its own sequence, so each row is compared with its
        # own dense reference.
        sparse = (torch.arange(seq_len) + 1) // indexer_cfg.compress_ratio > indexer_cfg.block_topk
        causal = torch.ones(seq_len, seq_len).tril().bool()
        for r in range(rows):
            dense = ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], causal)[0]
            dense_pcc = pcc(same[r][sparse], dense[sparse])
            device_pcc = min(pcc(out[r, c][sparse], same[r][sparse]) for c in range(out.shape[1]))
            print(
                f"QSA attention {what}, row {r}, the {int(sparse.sum())} queries that drop blocks: device vs HF with "
                f"the device selection {device_pcc:.6f} (worst chip), HF dense vs HF sparse {dense_pcc:.6f}"
            )
            assert device_pcc > dense_pcc, (
                f"{what}, row {r}: on the sparse queries the device ({device_pcc:.6f}) is no closer to sparse "
                f"attention than dense is ({dense_pcc:.6f})"
            )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, seq_len, chunk",
    [
        # 384 by 128: the indexer turns on in the third chunk (query 259 is the first above the budget).
        pytest.param(256, 384, 128, id="budget256-384-by-128"),
        # The real budget: the third chunk crosses it, the fourth is all sparse; a short padded last chunk.
        _real_budget(2048, 4096, 1024, id="budget2048-4096-by-1024"),
        _real_budget(2048, 2070, 1024, id="budget2048-2070-by-1024"),
    ],
)
def test_qsa_attention_chunked_prefill_matches_hf(mesh_device, budget, seq_len, chunk):
    """Chunked prefill: each chunk writes its KV rows at its start and attends to every earlier row its indexer
    selects. The chunks' outputs together must match the HF attention over the whole prompt, with its own selection
    and with the device indexer's (a standalone indexer fed the same chunks)."""
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    max_seq_len = -(-seq_len // 128) * 128
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    cfg = ref.text_config(indexer_budget=budget)
    hf_attn = ref.attention(cfg)
    sd = ref.state_dict(hf_attn)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget)
    attn = Qwen38Attention(mesh_device, args, sd, TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()
    indexer_sd = {name.removeprefix("indexer."): w for name, w in sd.items() if name.startswith("indexer.")}
    probe = Qwen38QSAIndexer(mesh_device, indexer_cfg, indexer_sd)
    probe.reset_state(max_seq_len)

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(rows, seq_len, args.dim, generator=g).to(torch.bfloat16)
    what = f"budget={budget} T={seq_len} in chunks of {chunk}"
    outs, kept = [], []
    for start in range(0, seq_len, chunk):
        end = min(start + chunk, seq_len)
        cos, sin = args.rope_tables.prefill(mesh_device, end - start, start=start)
        x_tt = to_rows(mesh_device, x[:, None, start:end])
        outs.append(per_device(mesh_device, attn.forward_prefill(x_tt, cos, sin, start=start)))
        indices = probe.forward_prefill(x_tt, cos, sin, start=start)
        kept.append(_device_kept(mesh_device, indices, seq_len, f"{what}, chunk {start}")[:, 0])  # [rows, N, T]
    out = torch.cat(outs, dim=2)  # [rows, cols, T, H]
    kept = torch.cat(kept, dim=1)  # [rows, T, T]

    hf = ref.run_attention(hf_attn, cfg, x)
    worst = assert_rows_match(out, hf, PCC, f"attention vs HF {what}")
    print(f"QSA attention {what}: device vs HF (its own indexer), worst chip PCC {worst:.6f}")
    same = torch.stack([ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], kept[r])[0] for r in range(rows)])
    worst = assert_rows_match(out, same, PCC, f"attention vs HF with the device selection {what}")
    print(f"QSA attention {what}: device vs HF with the device selection, worst chip PCC {worst:.6f}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, prefill_len, steps, max_seq_len",
    [
        # The indexer turns on during decode: position 259 is the first to see 65 > 64 complete blocks.
        pytest.param(256, 256, 5, None, id="budget256-256+5"),
        # Above the budget from the first step; position 387 completes a block.
        pytest.param(256, 384, 4, None, id="budget256-384+4"),
        # The real budget, as in the single-chip indexer decode tests: the indexer turns on at position 2051; sparse
        # from the first step (2179 completes a block); padded prefill (2071 completes the half-padded block).
        _real_budget(2048, 2048, 5, None, id="budget2048-2048+5"),
        _real_budget(2048, 2176, 4, None, id="budget2048-2176+4"),
        _real_budget(2048, 2070, 4, None, id="budget2048-2070+4"),
        # A long prompt where half of the blocks are dropped; position 4099 completes a block.
        _real_budget(2048, 4096, 4, None, id="budget2048-4096+4"),
        # The KV cache much longer than the sequence (a server's max_seq_len): whole masked k-chunks past the
        # position, which SDPA decode turns into zeros when masked with -inf (test_qsa_indexer.py).
        _real_budget(2048, 2176, 4, 4096, id="budget2048-2176+4-cache4096"),
    ],
)
def test_qsa_attention_decode_matches_hf(mesh_device, budget, prefill_len, steps, max_seq_len):
    """Prefill, then decode one token at a time (the indexer budget is lowered on both sides for the simulator, as in
    the prefill test). Attention is causal, so the reference for decode position t is row t of one full-sequence HF
    pass. A second, standalone device indexer with the same weights and inputs gives the selection the attention
    used, for the same-selection reference (row t of the HF attention depends only on row t of the selection)."""
    total = prefill_len + steps
    max_seq_len = max_seq_len or -(-total // 128) * 128
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    cfg = ref.text_config(indexer_budget=budget)
    hf_attn = ref.attention(cfg)
    sd = ref.state_dict(hf_attn)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget)
    attn = Qwen38Attention(mesh_device, args, sd, TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()
    indexer_sd = {name.removeprefix("indexer."): w for name, w in sd.items() if name.startswith("indexer.")}
    probe = Qwen38QSAIndexer(mesh_device, indexer_cfg, indexer_sd)
    probe.reset_state(max_seq_len)

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(3)
    x = torch.randn(rows, total, args.dim, generator=g).to(torch.bfloat16)
    hf = ref.run_attention(hf_attn, cfg, x)  # [rows, total, H]

    cos, sin = args.rope_tables.prefill(mesh_device, prefill_len)
    prompt = to_rows(mesh_device, x[:, None, :prefill_len])
    attn.forward_prefill(prompt, cos, sin)
    probe.forward_prefill(prompt, cos, sin)

    causal = torch.ones(total, total).tril().bool()
    block_scores = torch.stack([ref.qsa_block_scores(hf_attn.indexer, cfg, x[r : r + 1])[0] for r in range(rows)])
    for t in range(prefill_len, total):
        what = f"budget={budget} decode position {t}"
        pos = torch.tensor([t], dtype=torch.int32)
        cos_d, sin_d = args.rope_tables.decode(mesh_device, pos)
        cur = ttnn.from_torch(
            pos, dtype=ttnn.int32, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
        )
        x_t = to_rows(mesh_device, x[:, None, t : t + 1])
        out = per_device(mesh_device, attn.forward_decode(x_t, cur, cos_d, sin_d, pos=t))  # [rows, cols, 1, H]
        indices = probe.forward_decode(x_t, pos=t)

        if (t + 1) // indexer_cfg.compress_ratio <= indexer_cfg.block_topk:  # every token kept: causal on both sides
            worst = assert_rows_match(out, hf[:, t : t + 1], PCC, f"attention vs HF {what}")
            print(f"QSA attention {what}: device vs HF, worst chip PCC {worst:.6f}")
            continue

        # 1. Same selection on both sides: checks that the block applies the mask (ties cannot matter here).
        kept = _device_kept(mesh_device, indices, max_seq_len, what)[
            :, 0, 0, : t + 1
        ]  # [rows, t + 1], one chip per row
        same = []
        for r in range(rows):
            selection = causal.clone()
            selection[t, : t + 1] = kept[r]
            same.append(ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], selection)[0, t : t + 1])
        worst = assert_rows_match(out, torch.stack(same), PCC, f"attention vs HF with the device selection {what}")
        print(f"QSA attention {what}: device vs HF with the device selection, worst chip PCC {worst:.6f}")

        # 2. HF's own selection. A single decode row is sensitive to which block is dropped, and when the top-k
        # boundary falls on tied or near-tied scores (relu zeroes many with random weights; the device scores are
        # bf16) HF and the device may legitimately drop different blocks. As in the indexer tests, scores within
        # SCORE_TOL of the query's top score count as tied: such rows are reported, the others must match.
        k = indexer_cfg.block_topk
        for r in range(rows):
            s = block_scores[r, t][torch.isfinite(block_scores[r, t])].sort(descending=True).values
            tied = bool(s[k - 1] - s[k] <= SCORE_TOL * s[0])
            for c in range(out.shape[1]):
                p = pcc(out[r, c], hf[r, t : t + 1])
                if tied:
                    if c == 0:
                        print(f"QSA attention {what}: row {r} has tied blocks at the boundary, PCC vs HF {p:.6f}")
                    continue
                assert p >= PCC, f"attention vs HF {what}: PCC {p:.6f} < {PCC} on chip (row {r}, col {c})"


# ------------------------------------------------------------------------------------------------ YaRN
ONE_M = 1 << 20
YARN_DECODE_STEPS = 8


def _yarn_case(start, prefill_len):
    """A YaRN case at the real budget (hardware only). start > 0: the sequence sits at positions start.. with a 1M
    max_seq_len; the last case ends its decode steps at the last served position, 1,048,575."""
    return _real_budget(start, prefill_len, id=f"start{start}-{prefill_len}+{YARN_DECODE_STEPS}")


def _last_window(prefill_len):
    return ONE_M - prefill_len - YARN_DECODE_STEPS


def _run_yarn_attention(mesh_device, start, prefill_len, device_rope=None):
    """Prefill + YARN_DECODE_STEPS decode steps of one attention layer with the served YaRN config, at positions
    start .. on device and in HF (RoPE offset: the caches are indexed from 0, as HF with offset position ids and no
    earlier tokens). device_rope: the device's tables (default: the YaRN ones of the ModelArgs).
    Returns the failed checks (attention PCC on every chip, indexer selection against the HF scores)."""
    total = prefill_len + YARN_DECODE_STEPS
    max_seq_len = ONE_M if start else -(-total // 128) * 128
    cfg = ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len, hf_config=cfg)
    assert args.rope.rope_type == "yarn"
    tables = device_rope or args.rope_tables
    hf_attn = ref.attention(cfg)
    sd = ref.state_dict(hf_attn)
    indexer_cfg = replace(IndexerConfig.from_args(args), rope=tables)
    attn = Qwen38Attention(mesh_device, args, sd, TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()
    indexer_sd = {name.removeprefix("indexer."): w for name, w in sd.items() if name.startswith("indexer.")}
    probe = Qwen38QSAIndexer(mesh_device, indexer_cfg, indexer_sd)
    probe.reset_state(max_seq_len)

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(4)
    x = torch.randn(rows, total, args.dim, generator=g).to(torch.bfloat16)
    hf = ref.run_attention(hf_attn, cfg, x, start)  # [rows, total, H]
    # Block scores of every query, -inf for blocks it does not see complete (top-k over a row = HF's selection).
    scores = torch.stack([ref.qsa_block_scores(hf_attn.indexer, cfg, x[r : r + 1], start)[0] for r in range(rows)])
    k = indexer_cfg.block_topk
    failed = []

    def check(ok, what):
        print(("" if ok else "FAILED ") + what)
        if not ok:
            failed.append(what)

    def check_selection(kept_blocks, row_scores, what):
        """kept_blocks bool [Q, n_blocks] vs the HF scores [Q, n_blocks] of the same queries, up to ties."""
        errors, queries = _selection_errors(kept_blocks, row_scores, k, SCORE_TOL)
        check(errors == 0, f"{what}: indexer selection, {errors} blocks against HF's beyond ties ({queries} queries)")

    where = f"start={start} T={prefill_len}"
    cos, sin = tables.prefill(mesh_device, prefill_len, start=start)
    prompt = to_rows(mesh_device, x[:, None, :prefill_len])
    out = per_device(mesh_device, attn.forward_prefill(prompt, cos, sin, rope_offset=start))
    indices = probe.forward_prefill(prompt, cos, sin, rope_offset=start)
    # The indexer has no CCL: the chips of a row compute the same selection; the row's first chip is checked.
    sparse = prefill_len // indexer_cfg.compress_ratio > k
    kept = _device_kept(mesh_device, indices, prefill_len, where)[:, 0] if sparse else None  # [rows, T, T]
    for r in range(rows):
        p = min(pcc(out[r, c], hf[r, :prefill_len]) for c in range(out.shape[1]))
        check(p >= PCC, f"{where} prefill row {r}: worst chip PCC {p:.6f} vs HF")
        if kept is not None:
            n = prefill_len // indexer_cfg.compress_ratio
            blocks = kept[r].view(prefill_len, n, indexer_cfg.compress_ratio)[..., 0]
            check_selection(blocks, scores[r, :prefill_len, :n], f"{where} prefill row {r}")

    for t in range(prefill_len, total):
        cos_d, sin_d = tables.decode(mesh_device, torch.tensor([start + t]))
        cur = ttnn.from_torch(
            torch.tensor([t], dtype=torch.int32),
            dtype=ttnn.int32,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        x_t = to_rows(mesh_device, x[:, None, t : t + 1])
        out = per_device(mesh_device, attn.forward_decode(x_t, cur, cos_d, sin_d, pos=t))  # [rows, cols, 1, H]
        indices = probe.forward_decode(x_t, pos=t)
        n = (t + 1) // indexer_cfg.compress_ratio
        rows_kept = _device_kept(mesh_device, indices, t + 1, f"{where} decode {t}")[:, 0, 0] if n > k else None
        for r in range(rows):
            what = f"{where} decode position {start + t} row {r}"
            p = min(pcc(out[r, c], hf[r, t : t + 1]) for c in range(out.shape[1]))
            if rows_kept is None:
                check(p >= PCC, f"{what}: worst chip PCC {p:.6f} vs HF")
                continue
            kept = rows_kept[r, : n * indexer_cfg.compress_ratio]
            check_selection(kept.view(n, -1)[:, 0][None], scores[r, t : t + 1, :n], what)
            # A single decode row is sensitive to which tied block is dropped (see test_qsa_attention_decode_matches_hf).
            s = scores[r, t][torch.isfinite(scores[r, t])].sort(descending=True).values
            if s[k - 1] - s[k] <= SCORE_TOL * s[0]:
                print(f"{what}: tied blocks at the top-k boundary, PCC vs HF {p:.6f} (not gated)")
                continue
            check(p >= PCC, f"{what}: worst chip PCC {p:.6f} vs HF")
    return failed


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "start, prefill_len",
    [
        # Short prompts: YaRN changes every position, not only those past the trained context. 4096: QSA active.
        _yarn_case(0, 128),
        _yarn_case(0, 2048),
        _yarn_case(0, 4096),
        # Long positions: across the trained context's end (262143 -> 262144), the middle of the extension, and the
        # last window, whose decode ends at position 1,048,575.
        _yarn_case(262016, 128),
        _yarn_case(262016, 4096),
        _yarn_case(524288, 128),
        _yarn_case(524288, 4096),
        _yarn_case(_last_window(128), 128),
        _yarn_case(_last_window(4096), 4096),
    ],
)
def test_qsa_attention_yarn_matches_hf(mesh_device, start, prefill_len):
    """One attention layer (QSA indexer included) with the served YaRN RoPE vs HF Qwen4ExpTextAttention with the same
    config: prefill + 8 decode steps, PCC on every chip and the indexer's block selection."""
    failed = _run_yarn_attention(mesh_device, start, prefill_len)
    assert not failed, f"{len(failed)} checks failed, first: {failed[0]}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("start, prefill_len", [_yarn_case(524288, 128), _yarn_case(_last_window(4096), 4096)])
def test_qsa_attention_plain_rope_fails_the_yarn_reference(mesh_device, start, prefill_len):
    """Control: the same long case with plain RoPE tables on device must fail the checks above, so they can tell a
    missing or wrong YaRN from a correct one."""
    cfg = ref.text_config(rope_parameters={**ref.YARN_ROPE_PARAMETERS, "rope_type": "default"})
    plain = RopeTables(RopeConfig.from_text_config(cfg), ONE_M)
    assert plain.rope.attention_scaling == 1.0
    failed = _run_yarn_attention(mesh_device, start, prefill_len, device_rope=plain)
    assert failed, "plain RoPE tables passed the YaRN checks: the test cannot detect a missing YaRN"
    print(f"control: {len(failed)} checks failed with plain RoPE, as expected")
