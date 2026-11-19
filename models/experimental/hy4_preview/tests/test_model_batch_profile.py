# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a decode step of 8 users at the end of a one-million-position cache spends its time, by
piece of a layer and by stage of the attention sublayer (TtHy4Model.decode_step ``profile``).

The model is the 5-layer cut tests/test_bench_decode.py times (layers 0 and 1 with a full indexer,
2 to 4 shared), with checkpoint weights from the decode weight cache over a zero-initialised
cache. Every piece is closed by a device synchronize, so the pieces are device-complete times and
add up to more than a step issued back to back; an idle synchronize is measured and taken off.
It also counts the ttnn calls of every layer of a plain step.

This file measures and checks nothing about the values. It runs alone (stripes of 32,768 rows).
"""

import gc
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.tests.common import GALAXY_MESH, HY4_HF_MODEL_ENV
from models.experimental.hy4_preview.tests.test_attention_decode_batch import OpCounter
from models.experimental.hy4_preview.tt import prefill_bridge as pb
from models.experimental.hy4_preview.tt.attention_decode import STAGES
from models.experimental.hy4_preview.tt.common import MeshPlan
from models.experimental.hy4_preview.tt.kv_cache import KvCacheConfig, TtHy4KvCache
from models.experimental.hy4_preview.tt.model import LAYER_STAGES, WEIGHT_CACHE_ENV, Checkpoint, ModelConfig, TtHy4Model

USERS = 8
CONTEXT = 1 << 20
DEPTH = 5
PROFILED_STEPS = 4

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(pb.device_params(), GALAXY_MESH)], indirect=True, ids=["8x4-torus"]
)


def _idle_sync_ms(mesh_device, repeats=20):
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(repeats):
        ttnn.synchronize_device(mesh_device)
    return 1e3 * (time.perf_counter() - start) / repeats


@galaxy
def test_profile_8_users_one_million(mesh_device):
    root = os.environ.get(HY4_HF_MODEL_ENV)
    weight_cache = os.environ.get(WEIGHT_CACHE_ENV)
    if not root or not weight_cache:
        pytest.skip(f"needs {HY4_HF_MODEL_ENV} and {WEIGHT_CACHE_ENV}")
    plan = MeshPlan(mesh_device)
    cfg = ModelConfig(num_layers=DEPTH)
    full = tuple(layer for layer in range(DEPTH) if cfg.is_full(layer))
    cache_cfg = KvCacheConfig(num_layers=DEPTH, indexer_layers=full, max_users=USERS, max_context=CONTEXT, dtype="bfp8")
    cache = TtHy4KvCache(mesh_device, cache_cfg)
    model = TtHy4Model(plan, cfg, cache, Checkpoint(root), weight_cache=weight_cache)
    first = cache_cfg.capacity - 64
    tokens = torch.arange(USERS) * 1009 + 17
    try:
        position = first
        for _ in range(3):  # compile, and build the tables that are made on first use
            tokens = model.greedy(model.decode_step(tokens, [position] * USERS))
            position += 1
        sync_ms = _idle_sync_ms(mesh_device)

        # ttnn calls of a plain step, per layer
        with OpCounter() as counter:
            attention = [layer.attention for layer in model.layers]
            calls = []
            for layer in model.layers:
                inner = layer.attention

                def counted(x, steps, inner=inner, calls=calls):
                    before = counter.count
                    out = inner(x, steps)
                    calls.append(counter.count - before)
                    return out

                layer.attention = counted
            counter.take()
            tokens = model.greedy(model.decode_step(tokens, [position] * USERS))
            total = counter.take()
            for layer, inner in zip(model.layers, attention):
                layer.attention = inner
        position += 1
        logger.info(
            f"MEASURED ttnn calls of a decode step, {USERS} users, {DEPTH} layers with the head and greedy: {total}; "
            f"in the attention sublayer of each layer: {calls} (full indexer on layers {list(full)})"
        )

        profiles = []
        for _ in range(PROFILED_STEPS):
            profile = {}
            model.decode_step(tokens, [position] * USERS, profile=profile)
            position += 1
            profiles.append(profile)
        for kind, layers in (("full, dense FFN", [0]), ("full, MoE", [1]), ("shared, MoE", [2, 3, 4])):
            mean = {}
            for profile in profiles:
                for layer in layers:
                    for stage, seconds in profile["layers"][layer].items():
                        mean[stage] = mean.get(stage, 0.0) + seconds / (len(profiles) * len(layers))
            # a shared layer runs no selection and no locate: those stages carry no time
            inner = {
                stage: 1e3 * mean[f"attention / {stage}"] - sync_ms
                for stage in STAGES
                if mean.get(f"attention / {stage}", 0.0) > 0
            }
            pieces = {}
            for stage in LAYER_STAGES:
                syncs = mean[f"laps / {stage}"] + (len(inner) + 1 if stage == "attention" else 0)
                pieces[stage] = 1e3 * mean[stage] - syncs * sync_ms
            logger.info(
                f"MEASURED profile {USERS} users x {CONTEXT}, {kind} layer (ms, staged, idle synchronize of "
                f"{sync_ms:.2f} ms taken off each piece): "
                + ", ".join(f"{stage} {ms:.2f}" for stage, ms in pieces.items())
                + "; inside attention: "
                + ", ".join(f"{stage} {ms:.2f}" for stage, ms in inner.items())
            )
        logger.info(
            f"MEASURED profile embedding {1e3 * sum(p['embedding'] for p in profiles) / len(profiles):.2f} ms, "
            f"head {1e3 * sum(p['head'] for p in profiles) / len(profiles):.2f} ms"
        )
    finally:
        del model
        cache.deallocate()
        gc.collect()
        ttnn.synchronize_device(mesh_device)
