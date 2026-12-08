# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill on the shipped window-only cache, resumed mid-chunk, graded against a full-depth recompute.

Multi-turn prefix reuse keeps whole 64-token KV blocks, so a follow-up turn's first chunk starts inside a chunk. A
full-depth cache's slot 0 prefills the prompt ``[0, N)`` in one request; slot 1 of the adapter's window-only cache
(local layers in two-chunk circular slabs) resumes it at ``P``. Its state at ``P`` is either its own (it prefilled ``[0,
P)``) or loaded: slot 0 of the window-only cache prefills ``[0, P)`` while slot 1 serves another session up to ``P`` (or
past it, at a chunk boundary ``P``), then slot 0's global KV and rings are copied into slot 1 as a KV-manager load does,
so the resume must rebuild the local slabs from the rings and see none of the other session's KV. A third start is a
move back: slot 1 prefills ``[0, P + 1024)``, other tokens past ``P``, and resumes at ``P`` below its own end, as
serving's last chunk clamped to end at the 2**20 position limit does, or a follow-up whose re-rendered history
diverges inside the last chunk, so the slabs (not the rings, which end at ``P + 1024``) must serve it. Every chunk
goes through the runtime's ``prefill_chunk``, its tokens rotated by its start as the H2D connector sends them.
Every layer's output, the global layers' K/V over all ``N`` positions and the local layers' exported rings (the newest
``window`` positions, decode's format) must equal slot 0's bit for bit; each ring must also equal its slab rows exactly,
and the teacher-forced argmax on the continuation must agree everywhere. The prompt is a prefix of the TTFT document
(of ERGO_DOC_1M for the 1M cases) and the other session reads the document's tail; the cache slots run interleaved
and layer outputs are compared from the chunk before the resume, so only the not-yet-compared rows stay on host.
"""

import json
from pathlib import Path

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
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import DOC, MAX_POSITIONS
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.kv_migration import SP_AXIS, ring_slab_rows
from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

# Resumes 26, 113, 1026 and 15617 KV blocks in: inside chunks 0, 1, 12 and 195.
CASES = [(mode, p) for mode in ("loaded", "own") for p in (1664, 7232, 65664, 999488)] + [
    ("loaded_below", 10240),
    ("clamped", 6208),
    ("clamped", 10240),
    ("clamped", 999488),
    ("clamped", MAX_POSITIONS - CHUNK_SIZE),
]
CLAMP_OVERHANG = 1024
CONTINUATION = 6000
FULL, RESUMED = 0, 1
DONOR = 0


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


def _slot_rows(mesh_device, cache: ttnn.Tensor, batch: int, lo: int = 0, hi: int = None) -> torch.Tensor:
    """``[cols, rows * (hi - lo), head_dim]`` of one packed cache slot: local rows ``[lo, hi)`` of each chip."""
    rows, cols = tuple(mesh_device.shape)
    shape = list(cache.shape)
    hi = shape[2] if hi is None else hi
    piece = ttnn.slice(
        cache, [batch, 0, lo, 0], [batch + 1, shape[1], hi, shape[3]], memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    shards = [ttnn.to_torch(shard)[0, 0].float() for shard in ttnn.get_device_tensors(piece)]
    piece.deallocate(True)
    return torch.stack([torch.cat([shards[r * cols + c] for r in range(rows)]) for c in range(cols)])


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
@pytest.mark.parametrize("mode, resume_at", CASES, ids=[f"{mode}-{p}" for mode, p in CASES])
@pytest.mark.timeout(7200)
def test_resume_mid_chunk(mesh_device, device_params, mode, resume_at):
    loaded = mode in ("loaded", "loaded_below")
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    rows, cols = tuple(mesh_device.shape)
    document = json.loads(TTFT_DOC.read_text())["ids"]
    if len(document) < resume_at + CONTINUATION:
        assert DOC, "ERGO_DOC_1M names the 1M prompt"
        document = json.loads(Path(DOC).read_text())["ids"]
    n = min(resume_at + CONTINUATION, len(document))
    compared_from = max(resume_at // CHUNK_SIZE - 1, 0) * CHUNK_SIZE
    other_end = resume_at + 2 * CHUNK_SIZE if mode == "loaded_below" else resume_at
    ids, other = document[:n], document[-other_end:]
    assert len(other) == other_end, f"document has only {len(document)} tokens"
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
            if capture.on:
                captured.append(_host_rows(mesh_device, out, tp_sharded=True))
            return out

        return run

    capture.on = False

    runtime.model.layers = [capture(layer) for layer in runtime.model.layers]

    def chunks(begin, end):
        return [(a, min(a + CHUNK_SIZE, end)) for a in range(begin, end, CHUNK_SIZE)]

    prefix_slot = DONOR if loaded else RESUMED
    prefix_end = resume_at + CLAMP_OVERHANG if mode == "clamped" else resume_at
    own_padded = padded[:resume_at] + document[len(document) - (prefix_end - resume_at) :] + padded[prefix_end:]
    plans = {
        FULL: [(FULL, a, b, b) for a, b in chunks(0, n)],
        RESUMED: [(prefix_slot, a, b, min(b, resume_at)) for a, b in chunks(0, prefix_end)]
        + [(RESUMED, a, b, b) for a, b in chunks(resume_at, n)],
    }
    pending = {slot: [(torch.empty(0, dtype=torch.long), None)] * num_layers for slot in plans}
    hidden_stats = torch.zeros(num_layers, 7, dtype=torch.float64)
    top5 = {slot: torch.full((n - 1 - resume_at, 5), -1, dtype=torch.long) for slot in plans}

    def step(slot, slot_id, start, end, recorded):
        window = (own_padded if slot == RESUMED and start < resume_at else padded)[start : start + CHUNK_SIZE]
        inp = runtime.make_chunk_input(rotate_chunk_tokens(window, start, rows))
        capture.on = recorded > compared_from
        logits = runtime.prefill_chunk(
            inp, caches[slot], slot_id=slot_id, actual_start=start, actual_end=end, skip_lm_head=end <= resume_at
        )
        positions = torch.tensor(rotated_chunk_positions(start, rows, CHUNK_SIZE // rows)).flatten()
        real = (positions < recorded) & (positions >= compared_from)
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

    bounded = window_kv[0]
    rings = window_kv.rings

    def load(source, target):
        """Copy slot ``source``'s global KV and rings over slot ``target``'s, as a KV-manager load does."""
        n_global = bounded.k.shape[0] // bounded.num_users
        for cache, per_slot in ((bounded.k, n_global), (bounded.v, n_global), (rings.k, 1), (rings.v, 1)):
            for i in range(per_slot):
                src = source * per_slot + i
                piece = ttnn.slice(
                    cache, [src, 0, 0, 0], [src + 1, *list(cache.shape)[1:]], memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    cache,
                    piece,
                    slot_idx=target * per_slot + i,
                    layer_idx=0,
                    num_layers=1,
                    kv_actual_global=0,
                    cluster_axis=SP_AXIS,
                )
                piece.deallocate(True)

    if loaded:
        other_padded = other + [0] * CHUNK_SIZE
        for start, end in chunks(0, len(other)):
            window = other_padded[start : start + CHUNK_SIZE]
            runtime.prefill_chunk(
                runtime.make_chunk_input(rotate_chunk_tokens(window, start, rows)),
                window_kv,
                slot_id=RESUMED,
                actual_start=start,
                actual_end=end,
            )
            captured.clear()

    covered = {slot: 0 for slot in plans}
    while plans[FULL] or plans[RESUMED]:
        slot = min((s for s in plans if plans[s]), key=lambda s: (covered[s], s))
        slot_id, start, end, recorded = plans[slot].pop(0)
        if loaded and slot == RESUMED and start == resume_at:
            load(DONOR, RESUMED)
        step(slot, slot_id, start, end, recorded)
        covered[slot] = end
        compare_ready()
    ttnn.synchronize_device(mesh_device)
    assert all(pending[s][layer][0].numel() == 0 for s in plans for layer in range(num_layers))

    kv_stats = {name: torch.zeros(num_layers, 7, dtype=torch.float64) for name in ("k", "v")}
    full_positions = blockcyclic_positions(rows, CHUNK_SIZE, max_seq_len)
    keep = full_positions < n
    ring_rows = ring_slab_rows(n, rows, CHUNK_SIZE, bounded.sliding_capacity, rings.window)
    ring_positions = n - 1 - torch.remainder(n - 1 - torch.arange(rings.window), rings.window)
    seq_local = max_seq_len // rows
    ring_full_rows = torch.argsort(full_positions)[ring_positions]
    ring_chip, ring_row = ring_full_rows // seq_local, ring_full_rows % seq_local
    lo = ring_row.min().item() // ttnn.TILE_SIZE * ttnn.TILE_SIZE
    hi = -(-(ring_row.max().item() + 1) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    ring_window_rows = ring_chip * (hi - lo) + ring_row - lo
    ring_local = rings.window // rows
    ring_mismatch = []

    def head_shards(tensor, c):
        shards = ttnn.get_device_tensors(tensor)
        return [ttnn.to_torch(shards[r * cols + c])[:, 0].float() for r in range(rows)]

    for name in ("k", "v"):
        full_cache = getattr(runtime.kv_cache, name)
        ring_heads = [
            torch.cat([shard[RESUMED] for shard in head_shards(getattr(rings, name), c)]) for c in range(cols)
        ]
        slab_heads = [head_shards(getattr(bounded, f"{name}_sliding"), c) for c in range(cols)]
        for layer in range(num_layers):
            logger.info(f"[ergo-pf] resume@{resume_at} {mode} comparing {name} L{layer}")
            full_batch = runtime.kv_cache.layer_view(FULL, layer)[2]
            sliding, ordinal, n_type = bounded.layer_map[layer]
            batch = RESUMED * n_type + ordinal
            if not sliding:
                full = _slot_rows(mesh_device, full_cache, full_batch)
                resumed = _slot_rows(mesh_device, getattr(bounded, name), batch)
                _accumulate(kv_stats[name][layer], full[:, keep], resumed[:, keep])
                continue
            full = _slot_rows(mesh_device, full_cache, full_batch, lo, hi)
            for c in range(cols):
                ring = ring_heads[c].reshape(rows, n_type, ring_local, -1)[:, ordinal].reshape(rings.window, -1)
                expected = torch.stack(
                    [
                        slab_heads[c][r][batch][ring_rows[r, i]]
                        for i, r in enumerate((ring_rows >= 0).int().argmax(0).tolist())
                    ]
                )
                if not torch.equal(ring, expected):
                    ring_mismatch.append((name, c, layer))
                _accumulate(kv_stats[name][layer], full[c, ring_window_rows], ring)
        del ring_heads, slab_heads
    assert not ring_mismatch, f"rings differ from their slab rows (K/V, head, layer): {ring_mismatch}"

    failed = []
    for layer in range(num_layers):
        scores = [_pcc(hidden_stats[layer]), _pcc(kv_stats["k"][layer]), _pcc(kv_stats["v"][layer])]
        errors = [hidden_stats[layer, 6].item(), kv_stats["k"][layer, 6].item(), kv_stats["v"][layer, 6].item()]
        logger.info(
            f"[ergo-pf] resume@{resume_at} {mode} L{layer} window-only vs full-depth recompute over {n} "
            f"positions (outputs from {compared_from}): output pcc={scores[0]:.6f} k pcc={scores[1]:.6f} "
            f"v pcc={scores[2]:.6f} "
            f"max_abs_err={errors[0]:.4g}/{errors[1]:.4g}/{errors[2]:.4g}"
        )
        if max(errors) > 0:
            failed.append((layer, errors))

    target = torch.tensor(ids[resume_at + 1 : n])
    top1 = {slot: (top5[slot][:, 0] == target).float().mean().item() for slot in plans}
    top5_hit = {slot: (top5[slot] == target[:, None]).any(-1).float().mean().item() for slot in plans}
    agree = (top5[FULL][:, 0] == top5[RESUMED][:, 0]).float().mean().item()
    logger.info(
        f"[ergo-pf] resume@{resume_at} {mode} teacher-forced on [{resume_at}, {n - 1}): "
        f"full top1={top1[FULL]:.4f} top5={top5_hit[FULL]:.4f} | resumed top1={top1[RESUMED]:.4f} "
        f"top5={top5_hit[RESUMED]:.4f} | argmax agreement={agree:.4f}"
    )
    assert all((top5[slot] >= 0).all() for slot in plans), "a continuation position was not scored"
    assert not failed, f"layers differing from the recompute (output, K, V max abs err): {failed}"
    assert agree == 1.0 and torch.equal(top5[FULL], top5[RESUMED])
