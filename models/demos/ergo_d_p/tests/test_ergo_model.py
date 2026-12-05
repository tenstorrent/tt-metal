# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full Ergo prefill model on a 4x8 galaxy: teacher-forced top-1 / top-5 and the weight cache.

The whole 218-token trace prompt is prefilled through all 64 layers; the logits at every position are graded
against HF's: top-1 is the share of positions whose device argmax is HF's argmax, top-5 the share whose device
argmax is in HF's top 5 (the decode bring-up's definition). The cache tests check that a warm build reads no
checkpoint tensor and that a fresh build writes the same bytes as the warm cache.
"""

import hashlib
import shutil

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TRACE_DIR,
    Prefill,
    num_tokens,
    trace_streams,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.model import ErgoModel

TOP1_GATE = 0.86
TOP5_GATE = 0.97
IDENTITY_LAYERS = [0, 1, 3]

pytestmark = [
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
    pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True),
]


@pytest.mark.timeout(2400)
def test_full_model_teacher_forced(mesh_device, device_params):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    n = num_tokens(TRACE_DIR)
    ref = trace_streams(TRACE_DIR, ["input_ids", "logits"])
    prefill = Prefill(mesh_device, config, n, cache_layers=config.num_hidden_layers)
    model = ErgoModel(mesh_device, config, ErgoCheckpoint(MODEL_DIR), prefill.ccl, prefill.chunk_size, CACHE_ROOT)
    hits = sum(hit for _, hit in model.cache_hits)
    logger.info(f"[ergo-pf] weight cache units hit {hits}/{len(model.cache_hits)}")
    logits = []
    for start, end in prefill.chunks(n):
        prefill.write_metadata(start, end)
        x = model.embed(prefill.shard_tokens(ref["input_ids"], start))
        y = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start, skip_lm_head=False)
        logits.append(prefill.gather_rows(y, tp_sharded=True))
        y.deallocate(True)
    logits = torch.cat(logits)[:n, : config.vocab_size]
    token = logits.argmax(-1)
    ref_top5 = ref["logits"].float().topk(5, dim=-1).indices
    top1 = (token == ref_top5[:, 0]).float().mean().item()
    top5 = (token[:, None] == ref_top5).any(-1).float().mean().item()
    logger.info(f"[ergo-pf] full model teacher-forced {n} positions: top1={top1:.4f} top5={top5:.4f}")
    assert top1 >= TOP1_GATE and top5 >= TOP5_GATE


@pytest.mark.timeout(2400)
def test_weight_cache_warm(mesh_device, device_params):
    """Every cache unit of the full model is complete, so the build reads nothing from the checkpoint."""
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    prefill = Prefill(mesh_device, config, num_tokens(TRACE_DIR), cache_layers=1)
    model = ErgoModel(mesh_device, config, ErgoCheckpoint(MODEL_DIR), prefill.ccl, prefill.chunk_size, CACHE_ROOT)
    misses = [name for name, hit in model.cache_hits if not hit]
    logger.info(f"[ergo-pf] warm build: {len(model.cache_hits) - len(misses)}/{len(model.cache_hits)} units hit")
    assert not misses, f"cache misses: {misses}"


def _digests(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*.tensorbin"))}


@pytest.mark.timeout(2400)
def test_weight_cache_byte_identity(mesh_device, device_params):
    """A fresh build into an empty cache root writes the same bytes as the warm cache (layers 0, 1, 3 + ends)."""
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    fresh_root = CACHE_ROOT.parent / f"{CACHE_ROOT.name}-identity-check"
    shutil.rmtree(fresh_root, ignore_errors=True)
    prefill = Prefill(mesh_device, config, num_tokens(TRACE_DIR), cache_layers=1)
    try:
        for root in (fresh_root, CACHE_ROOT):
            model = ErgoModel(
                mesh_device,
                config,
                ErgoCheckpoint(MODEL_DIR),
                prefill.ccl,
                prefill.chunk_size,
                root,
                layer_ids=IDENTITY_LAYERS,
            )
            cache_dir = model.cache_dir
            del model
        fresh_dir = fresh_root / cache_dir.name
        fresh, warm = _digests(fresh_dir), _digests(cache_dir)
        units = {p.parts[0] for p in fresh}
        warm = {p: d for p, d in warm.items() if p.parts[0] in units}
        same = sum(fresh.get(p) == d for p, d in warm.items())
        logger.info(f"[ergo-pf] byte identity: {same}/{len(warm)} tensorbin files identical across {sorted(units)}")
        assert fresh.keys() == warm.keys() and same == len(warm)
    finally:
        shutil.rmtree(fresh_root, ignore_errors=True)
        ttnn.synchronize_device(mesh_device)
