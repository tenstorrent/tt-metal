# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (ported from the TEN-104 diagnostics for TEN-149): the cost of ONE attention (QSA) layer's decode step and k = 3
verify step against the context width, on the Galaxy (8, 4), as trace replays, with the QSA block scores of the
switch QWEN38_QSA_FAST_SCORES (tt/run_config.py: on = SlotQSAIndexer._fast_block_scores, off = the stacked
_block_scores). Run it once per switch value to compare the two.

Why: at ISL 1024 the QSA indexer is skipped (every row dense); from ~2K context each attention layer scores every
complete key block (context / 4 blocks, 4 heads, fp32, padded to a tile row) and runs a top-512 per row. A trace
replay's time does not depend on the cache contents, so no long prefill is needed: a short prefill allocates every
state, then each user's position is set near the end of the context (the KV rows, block cache and running sums it
reads are garbage: timing only).

The stack: perf/bench.py's random-weight stack at real Flash-Next dims (4 layers: GDN, GDN + PLE, GDN, attention;
64 experts, the real QSA indexer: budget 2048, top-512 blocks of 4), one user per chip (32 users), every verify-row
path on (attention P4: forward_verify_slots, as the e2e spec run). Only the attention layer is timed.

Per context C (the step's last input at position C - 1, so the indexer scores decode_width(C / 4) block columns):
  decode_ms         the attention block (Qwen38FlashNextDecoderLayer._attend_slots: projections, KV write, indexer,
                    sparse SDPA, output projection) of a plain decode step (1 row per user)
  verify_ms         the same block of a verify pass of k + 1 = 4 rows per user (forward_verify_slots)
  indexer_ms        the indexer's scoring part alone (SlotQSAIndexer._index_rows: query norm + RoPE, block scores,
                    causal mask, top-k, the sparse / dense select) of the verify pass (indexer_decode_ms: of the decode
                    step)
  scores_ms         queries + block-cache slice + block scores (the switch's path) of the verify rows: the TEN-104
                    diagnostics' scores_ms
  candidates_ms     SlotQSAIndexer._candidates of the verify rows: scores_ms plus the unseen mask, the bf16 cast and the
                    row-major layout (the top-k input)
  topk_ms           topk_large_indices alone on fixed bf16 row-major verify-row candidates
  topk_cast_ms      _block_tokens_keep_sentinels on fixed fp32 TILE candidates (bf16 cast + layout + top-k): the TEN-104 diagnostics'
                    topk_ms
Each part is its own trace, replayed REPLAYS_PER_ROUND times back to back per round, ROUNDS rounds: the median of the
rounds' mean replay time. At C <= 2K the width is block_topk and the indexer is skipped (every row dense): its parts
print 0.

Cases: upto256k (contexts 2K .. 256K on a 256K-token model) and 1m (512K and 1M on a 1M-token model: the YaRN factor 4
RoPE of the run config's default overrides allows 1,048,576 positions). Run them as separate pytest calls: if the 1M
caches do not fit, the first case's numbers stand. Prints one line per context:

  WIDTH_COST fast_scores=<on|off> width=<blocks> ctx=<C> decode_ms=.. verify_ms=.. indexer_ms=.. ...

    QWEN38_QSA_FAST_SCORES=0 pytest models/demos/qwen38_flash_next/tests/test_galaxy_attention_width_cost.py \
        -k upto256k -s | grep WIDTH_COST
"""

import statistics
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

K = 3  # drafts of the verify pass (k + 1 rows per user), the e2e spec run's
ROUNDS, REPLAYS_PER_ROUND = 5, 10
PREFILL_TOKENS = 128  # one PREFILL_CHUNK per user: allocates every state, nothing more is needed for timing
COMPRESS_RATIO, BLOCK_TOPK = 4, 512  # the checkpoint's indexer_compress_ratio and the QSA top-k blocks
CASES = {
    "upto256k": (1 << 18, [1 << 11, 1 << 12, 1 << 13, 1 << 15, 1 << 17, 1 << 18]),
    "1m": (1 << 20, [1 << 19, 1 << 20]),
}


def width_points(contexts, max_seq_len, k, compress_ratio=COMPRESS_RATIO, block_topk=BLOCK_TOPK):
    """Per context C: (C, start, width): a verify step from position start = C - 1 - k (its last input at C - 1, the
    plain decode step at start), and the block columns the indexer scores for it (slot_attention.decode_width of the
    blocks complete at position C - 1, within a cache of max_seq_len / ratio rows). Contexts past max_seq_len are
    an error (the caches hold max_seq_len positions)."""
    cache_rows = -(-max_seq_len // compress_ratio)
    out = []
    for c in contexts:
        assert k + 1 <= c <= max_seq_len, f"context {c} outside {k + 1} .. {max_seq_len}"
        n_blocks = c // compress_ratio  # (position C - 1 + 1) // ratio
        width = max(block_topk, 32)
        while width < n_blocks:
            width *= 2
        out.append((c, c - 1 - k, min(width, cache_rows)))
    return out


def median_replay_ms(mesh, fn, rounds=ROUNDS, per_round=REPLAYS_PER_ROUND):
    """fn (returns the tensors it made) run once eagerly (compiles), then captured in a trace -> the median over
    rounds of the mean ms per replay of per_round back-to-back replays. Every output is freed."""
    for t in fn():
        ttnn.deallocate(t)
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = fn()
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        means = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(per_round):
                ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            means.append(1e3 * (time.perf_counter() - t0) / per_round)
        return statistics.median(means)
    finally:
        ttnn.release_trace(mesh, trace_id)
        for t in outs:
            ttnn.deallocate(t)


PARTS = (
    "decode_ms",
    "verify_ms",
    "indexer_ms",
    "indexer_decode_ms",
    "scores_ms",
    "candidates_ms",
    "topk_ms",
    "topk_cast_ms",
)


def width_cost_line(width, ctx, ms, fast_scores=True):
    """The WIDTH_COST line of one context (ms: {part: ms}; fast_scores: the indexer's IndexerConfig.fast_scores)."""
    head = f"WIDTH_COST fast_scores={'on' if fast_scores else 'off'} width={width} ctx={ctx} "
    return head + " ".join(f"{p}={ms.get(p, 0.0):.4f}" for p in PARTS)


def test_width_points_host(expect_error):
    """Host: the contexts map to the widths the model's traces use (a power of two >= the complete blocks, at least
    block_topk, capped by the cache)."""
    pts = width_points(CASES["upto256k"][1], CASES["upto256k"][0], K)
    assert [(c, w) for c, _, w in pts] == [
        (2048, 512),
        (4096, 1024),
        (8192, 2048),
        (32768, 8192),
        (131072, 32768),
        (262144, 65536),
    ]
    assert all(s + K == c - 1 for c, s, _ in pts)
    assert [w for _, _, w in width_points(CASES["1m"][1], CASES["1m"][0], K)] == [131072, 262144]
    with expect_error(AssertionError, "outside"):
        width_points([1 << 19], 1 << 18, K)
    line = width_cost_line(512, 2048, {"decode_ms": 1.0, "verify_ms": 2.5})
    assert line.startswith(
        "WIDTH_COST fast_scores=on width=512 ctx=2048 decode_ms=1.0000 verify_ms=2.5000 indexer_ms=0.0000"
    )
    assert line.endswith("topk_ms=0.0000 topk_cast_ms=0.0000")
    assert width_cost_line(512, 2048, {}, fast_scores=False).startswith("WIDTH_COST fast_scores=off ")


def _stack(mesh_device, max_seq_len):
    """perf/bench.py's random-weight stack (real dims, 64 experts, 4 layers) at max_seq_len, every slot live after a
    PREFILL_TOKENS prefill, every verify-row path on for K drafts -> (model, attention layer)."""
    from models.demos.qwen38_flash_next.perf import bench
    from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import _enable_verify_rows

    gen = bench.build_generator(
        mesh_device,
        SimpleNamespace(random_weights=True, n_layers=4, max_seq_len=max_seq_len, random_experts=64),
    )
    model = gen.model
    vocab = model.args.vocab_size
    g = torch.Generator().manual_seed(3)
    slots = range(model.rows * model.cols)
    model.prefill_slots({s: torch.randint(10, min(vocab, 2000), (PREFILL_TOKENS,), generator=g) for s in slots})
    _enable_verify_rows(model, K)
    layer = next(layer for layer in model.layers if not layer.is_linear)
    return model, layer


def _passes(model, start, width, owned):
    """The decode step and the verify pass of K + 1 inputs per user at `start`, every user active, at this QSA width
    -> (VerifyInputs, decode SlotPass, VerifyPass), as Qwen38FlashNextModel._verify_pass builds them."""
    from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows
    from models.demos.qwen38_flash_next.tt.slots import VerifyInputs
    from models.demos.qwen38_flash_next.tt.spec_verify import VerifyPass

    n = K + 1
    model.slots.position[:] = start
    active = torch.ones(model.rows, model.cols, dtype=torch.bool)
    tokens = torch.randint(10, 2000, (model.rows, model.cols, n), generator=torch.Generator().manual_seed(start))
    inputs = VerifyInputs(n)
    model.verify_inputs(tokens, active, inputs, width=width)
    steps = [model._decode_pass(s, owned) for s in model.verify_device_sets(inputs, owned)]
    ids = torch.stack([s.ids.reshape(model.rows, -1) for s in steps], dim=1).reshape(model.rows, -1)
    vpass = VerifyPass(steps, ids, ids_device=model._verify_ids(steps))
    if vpass.ids_device is not None:
        owned.append(vpass.ids_device)
    vpass.attention_rows = verify_attention_rows(steps, owned, model.args.max_seq_len)
    model._verify_slot_masks(vpass, owned)
    assert steps[0].mode == "decode" and steps[0].qsa.width == width, "the decode step's QSA width"
    assert vpass.attention_rows.qsa.width == width, "the verify pass's QSA width"
    return inputs, steps[0], vpass


def _random(mesh, shape, dtype=ttnn.bfloat16, seed=0):
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _width_costs(mesh, model, layer, start, width):
    """Every part's median replay ms at one context -> {part: ms}."""
    indexer = layer.attention.indexer
    cfg = indexer.cfg
    owned, ms = [], {}
    inputs, decode, vpass = _passes(model, start, width, owned)
    try:
        passes = {"decode": decode, "verify": vpass}
        dim, H4 = model.args.dim, model.args.dim * model.args.hc_count
        x = {}
        for m, p in passes.items():  # the block's input as a layer makes it: the attention HC's pre of a residual
            h = _random(mesh, (1, 1, p.n_tokens * model.cols if m == "verify" else model.cols, H4), seed=len(m))
            x[m], gains = layer.attn_hc.forward_pre(h)
            ttnn.deallocate(gains)
            ttnn.deallocate(h)
            owned.append(x[m])
            assert x[m].shape[-1] == dim
        for m in passes:  # the block frees its input: each call gets a copy (one clone in both modes)
            ms[f"{m}_ms"] = median_replay_ms(mesh, lambda: [layer._attend_slots(ttnn.clone(x[m]), passes[m])])
        sparse = width > cfg.block_topk  # else _index_rows returns the dense rows: no scores, no top-k
        q_raw = {
            "decode": _random(mesh, (1, cfg.n_heads, 1, cfg.head_dim), seed=11),
            "verify": _random(mesh, (1, cfg.n_heads, K + 1, cfg.head_dim), seed=12),
        }
        owned += list(q_raw.values())
        qsa = {"decode": decode.qsa, "verify": vpass.attention_rows.qsa}
        if sparse:
            for m, key in (("verify", "indexer_ms"), ("decode", "indexer_decode_ms")):
                ms[key] = median_replay_ms(mesh, lambda: [indexer._index_rows(ttnn.clone(q_raw[m]), qsa[m])])

            verify_qsa = qsa["verify"]

            def scores():
                q = indexer._queries(q_raw["verify"], verify_qsa.q_cos, verify_qsa.q_sin)
                blocks = ttnn.slice(indexer._block_cache, (0, 0, 0, 0), (1, 1, width, cfg.head_dim))
                plan = indexer._score_plan(q.shape[-2], width)  # None: the stacked scores (switch off)
                if plan is None:
                    out = indexer._block_scores(q, blocks)
                else:
                    out = indexer._fast_block_scores(q, blocks, plan)
                ttnn.deallocate(q)
                if width < indexer._block_cache.shape[-2]:
                    ttnn.deallocate(blocks)
                return [out]

            ms["scores_ms"] = median_replay_ms(mesh, scores)
            ms["candidates_ms"] = median_replay_ms(
                mesh, lambda: [indexer._candidates(ttnn.clone(q_raw["verify"]), verify_qsa)]
            )
            candidates = _random(mesh, (1, 1, K + 1, width), dtype=ttnn.float32, seed=13)
            owned.append(candidates)
            ms["topk_cast_ms"] = median_replay_ms(mesh, lambda: [indexer._block_tokens_keep_sentinels(candidates)])
            rows = indexer._row_major_bf16(candidates)
            owned.append(rows)
            ms["topk_ms"] = median_replay_ms(mesh, lambda: [indexer._topk_tokens(rows)])
        return ms
    finally:
        for t in owned:
            ttnn.deallocate(t)
        inputs.free()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("case", list(CASES))
def test_attention_width_cost(mesh_device, case):
    max_seq_len, contexts = CASES[case]
    t0 = time.perf_counter()
    model, layer = _stack(mesh_device, max_seq_len)
    fast = layer.attention.indexer.cfg.fast_scores
    print(
        f"WIDTH_COST_SETUP case={case} max_seq_len={max_seq_len} fast_scores={'on' if fast else 'off'} "
        f"built in {time.perf_counter() - t0:.0f} s"
    )
    for ctx, start, width in width_points(contexts, max_seq_len, K):
        everyone = torch.ones(model.rows, model.cols, dtype=torch.bool)
        model_width = model.decode_width(everyone, torch.full((model.rows, model.cols), ctx - 1))
        assert model_width == width, f"ctx {ctx}: the model's width {model_width}, expected {width}"
        t1 = time.perf_counter()
        ms = _width_costs(mesh_device, model, layer, start, width)
        fast = layer.attention.indexer.cfg.fast_scores
        print(width_cost_line(width, ctx, ms, fast) + f" seconds={time.perf_counter() - t1:.0f}", flush=True)
    model.slots.position[:] = PREFILL_TOKENS
