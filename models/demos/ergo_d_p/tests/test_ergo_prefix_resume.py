# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill on the shipped window-only cache, resumed mid-chunk, graded against a full-depth recompute.

Multi-turn prefix reuse keeps whole 64-token KV blocks, so a follow-up turn's first chunk starts inside a chunk.
A full-depth cache's slot 0 prefills the prompt ``[0, N)`` in one request; slot 1 of the adapter's window-only cache
(local layers in two-chunk circular slabs) prefills ``[0, P)`` and then resumes at ``P``. Both go through the
runtime's ``prefill_chunk``, the tokens of each chunk rotated by its start as the H2D connector sends them. Every
layer's output, the global layers' K/V over all ``N`` positions and the local layers' exported rings (the newest
``window`` positions, decode's format) are graded against slot 0; each ring must also equal its slab rows exactly.
Slot 1's teacher-forced top-1 / top-5 on the continuation must be at least slot 0's. The prompt is a prefix of the
TTFT document; the two slots run interleaved so only the not-yet-compared rows of each layer stay on host.
"""

import json

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens, rotated_chunk_positions
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    CHUNK_SIZE,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TOPOLOGY,
    TTFT_DOC,
)
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.kv_migration import ring_slab_rows
from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

# 26, 113 and 1026 KV blocks: inside chunk 0, chunk 1 and chunk 12, on SP rows 1, 1 and 3.
RESUME_STARTS = [1664, 7232, 65664]
CONTINUATION = 6000
PCC_GATE = 0.999
FULL, RESUMED = 0, 1


def _host_rows(mesh_device, t: ttnn.Tensor, tp_sharded: bool = False) -> torch.Tensor:
    """Chip-major rows ``[chunk, H]`` of an SP-sharded tensor; columns concatenated if TP-sharded."""
    rows, cols = tuple(mesh_device.shape)
    shards = ttnn.get_device_tensors(t)
    return torch.cat(
        [
            torch.cat([ttnn.to_torch(shards[r * cols + c]) for c in range(cols if tp_sharded else 1)], dim=-1).reshape(
                -1, t.shape[-1] * (cols if tp_sharded else 1)
            )
            for r in range(rows)
        ]
    )


def _accumulate(stats: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
    """Add ``x`` vs ``y`` to running ``[n, sx, sy, sxx, syy, sxy, max_abs_err]`` sums."""
    x, y = x.double().flatten(), y.double().flatten()
    stats[:6] += torch.stack(
        [torch.tensor(float(x.numel()), dtype=torch.float64), x.sum(), y.sum(), x @ x, y @ y, x @ y]
    )
    stats[6] = torch.maximum(stats[6], (x - y).abs().max())


def _pcc(stats: torch.Tensor) -> float:
    n, sx, sy, sxx, syy, sxy, _ = stats.tolist()
    return (n * sxy - sx * sy) / ((n * sxx - sx * sx) * (n * syy - sy * sy)) ** 0.5


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("resume_at", RESUME_STARTS, ids=[f"resume-{p}" for p in RESUME_STARTS])
@pytest.mark.timeout(3600)
def test_resume_mid_chunk(mesh_device, device_params, resume_at):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    rows, cols = tuple(mesh_device.shape)
    n = resume_at + CONTINUATION
    ids = json.loads(TTFT_DOC.read_text())["ids"][:n]
    assert len(ids) == n, f"document has only {len(ids)} tokens"
    max_seq_len = (-(-n // CHUNK_SIZE) + 2) * CHUNK_SIZE
    padded = ids + [0] * (max_seq_len - n)
    runtime = ErgoPrefillRuntime(
        mesh_device,
        config,
        {},
        TtPrefillRuntimeConfig(
            num_layers=config.num_hidden_layers,
            max_seq_len=max_seq_len,
            mesh_shape=MESH_SHAPE,
            default_chunk_size=CHUNK_SIZE,
            num_users=1,
            topology=TOPOLOGY,
            weight_cache_path=CACHE_ROOT,
        ),
    )
    num_layers = len(runtime.model.layers)
    adapter = get_adapter("ergo_d_p")
    params = PrefillRunParams(
        mesh_shape=MESH_SHAPE,
        num_layers=num_layers,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=max_seq_len,
        chunk_size=CHUNK_SIZE,
        num_users=2,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=CACHE_ROOT,
    )
    window_kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)
    caches = {FULL: runtime.kv_cache, RESUMED: window_kv}

    captured = []

    def capture(layer):
        def run(*args):
            out = layer(*args)
            captured.append(_host_rows(mesh_device, out))
            return out

        return run

    runtime.model.layers = [capture(layer) for layer in runtime.model.layers]

    def chunks(begin, end):
        return [(a, min(a + CHUNK_SIZE, end)) for a in range(begin, end, CHUNK_SIZE)]

    plans = {FULL: chunks(0, n), RESUMED: chunks(0, resume_at) + chunks(resume_at, n)}
    pending = {slot: [(torch.empty(0, dtype=torch.long), None)] * num_layers for slot in plans}
    hidden_stats = torch.zeros(num_layers, 7, dtype=torch.float64)
    top5 = {slot: torch.full((n - 1 - resume_at, 5), -1, dtype=torch.long) for slot in plans}

    def step(slot, start, end):
        window = padded[start : start + CHUNK_SIZE]
        inp = runtime.make_chunk_input(rotate_chunk_tokens(window, start, rows))
        logits = runtime.prefill_chunk(
            inp, caches[slot], slot_id=slot, actual_start=start, actual_end=end, skip_lm_head=end <= resume_at
        )
        positions = torch.tensor(rotated_chunk_positions(start, rows, CHUNK_SIZE // rows)).flatten()
        real = positions < end
        for layer, out in enumerate(captured):
            held_pos, held = pending[slot][layer]
            out = out[real]
            pending[slot][layer] = (
                torch.cat([held_pos, positions[real]]),
                out if held is None else torch.cat([held, out]),
            )
        captured.clear()
        if logits is not None:
            scored = real & (positions >= resume_at) & (positions < n - 1)
            vocab = _host_rows(mesh_device, logits, tp_sharded=True)[scored, : config.vocab_size]
            logits.deallocate(True)
            top5[slot][positions[scored] - resume_at] = torch.cat(
                [block.float().topk(5).indices for block in vocab.split(512)]
            )

    def compare_ready():
        for layer in range(num_layers):
            (full_pos, full), (resumed_pos, resumed) = pending[FULL][layer], pending[RESUMED][layer]
            in_resumed, in_full = torch.isin(full_pos, resumed_pos), torch.isin(resumed_pos, full_pos)
            if not in_resumed.any():
                continue
            x = full[in_resumed][torch.argsort(full_pos[in_resumed])]
            y = resumed[in_full][torch.argsort(resumed_pos[in_full])]
            _accumulate(hidden_stats[layer], x, y)
            pending[FULL][layer] = (full_pos[~in_resumed], full[~in_resumed])
            pending[RESUMED][layer] = (resumed_pos[~in_full], resumed[~in_full])

    covered = {slot: 0 for slot in plans}
    while plans[FULL] or plans[RESUMED]:
        slot = min((s for s in plans if plans[s]), key=lambda s: (covered[s], s))
        start, end = plans[slot].pop(0)
        step(slot, start, end)
        covered[slot] = end
        compare_ready()
    ttnn.synchronize_device(mesh_device)
    assert all(pending[s][layer][0].numel() == 0 for s in plans for layer in range(num_layers))

    kv_stats = {name: torch.zeros(num_layers, 7, dtype=torch.float64) for name in ("k", "v")}
    full_positions = blockcyclic_positions(rows, CHUNK_SIZE, max_seq_len)
    keep = full_positions < n
    bounded = window_kv[0]
    rings = window_kv.window
    ring_rows = ring_slab_rows(n, rows, CHUNK_SIZE, bounded.sliding_capacity, rings.window)
    ring_positions = n - 1 - torch.remainder(n - 1 - torch.arange(rings.window), rings.window)
    ring_full_rows = torch.argsort(full_positions)[ring_positions]
    ring_local = rings.window // rows
    ring_mismatch = []

    def head_shards(tensor, c):
        shards = ttnn.get_device_tensors(tensor)
        return [ttnn.to_torch(shards[r * cols + c])[:, 0].float() for r in range(rows)]

    for name in ("k", "v"):
        for c in range(cols):
            full_head = torch.cat(head_shards(getattr(runtime.kv_cache, name), c), dim=1)
            global_heads = head_shards(getattr(bounded, name), c)
            ring_head = torch.cat([shard[RESUMED] for shard in head_shards(getattr(rings, name), c)])
            slab_heads = head_shards(getattr(bounded, f"{name}_sliding"), c)
            for layer in range(num_layers):
                full = full_head[runtime.kv_cache.layer_view(FULL, layer)[2]]
                sliding, ordinal, n_type = bounded.layer_map[layer]
                batch = RESUMED * n_type + ordinal
                if not sliding:
                    resumed = torch.cat([shard[batch] for shard in global_heads])
                    _accumulate(kv_stats[name][layer], full[keep], resumed[keep])
                    continue
                ring = ring_head.reshape(rows, n_type, ring_local, -1)[:, ordinal].reshape(rings.window, -1)
                expected = torch.stack(
                    [
                        slab_heads[r][batch][ring_rows[r, i]]
                        for i, r in enumerate((ring_rows >= 0).int().argmax(0).tolist())
                    ]
                )
                if not torch.equal(ring, expected):
                    ring_mismatch.append((name, c, layer))
                _accumulate(kv_stats[name][layer], full[ring_full_rows], ring)
            del full_head, global_heads, ring_head, slab_heads
    assert not ring_mismatch, f"rings differ from their slab rows (K/V, head, layer): {ring_mismatch}"

    failed = []
    for layer in range(num_layers):
        scores = [_pcc(hidden_stats[layer]), _pcc(kv_stats["k"][layer]), _pcc(kv_stats["v"][layer])]
        logger.info(
            f"[ergo-pf] resume@{resume_at} L{layer} window-only vs full-depth recompute over {n} positions: "
            f"output pcc={scores[0]:.6f} k pcc={scores[1]:.6f} v pcc={scores[2]:.6f} "
            f"max_abs_err={hidden_stats[layer, 6]:.4g}/{kv_stats['k'][layer, 6]:.4g}/{kv_stats['v'][layer, 6]:.4g}"
        )
        if min(scores) < PCC_GATE:
            failed.append((layer, scores))

    target = torch.tensor(ids[resume_at + 1 : n])
    top1 = {slot: (top5[slot][:, 0] == target).float().mean().item() for slot in plans}
    top5_hit = {slot: (top5[slot] == target[:, None]).any(-1).float().mean().item() for slot in plans}
    agree = (top5[FULL][:, 0] == top5[RESUMED][:, 0]).float().mean().item()
    logger.info(
        f"[ergo-pf] resume@{resume_at} teacher-forced on [{resume_at}, {n - 1}): "
        f"full top1={top1[FULL]:.4f} top5={top5_hit[FULL]:.4f} | resumed top1={top1[RESUMED]:.4f} "
        f"top5={top5_hit[RESUMED]:.4f} | argmax agreement={agree:.4f}"
    )
    assert all((top5[slot] >= 0).all() for slot in plans), "a continuation position was not scored"
    assert not failed, f"layers below PCC {PCC_GATE} (output, K, V): {failed}"
    assert top1[RESUMED] >= top1[FULL] and top5_hit[RESUMED] >= top5_hit[FULL]
