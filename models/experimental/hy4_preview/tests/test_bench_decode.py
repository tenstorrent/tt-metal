# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode benchmark the optimisation work is judged by (tenstorrent/tt-metal#65884).

Target: one Galaxy, 8 users with 1M tokens of context each, 75 tokens per second per user, which
is one decode step of the batch of 8 in 13.3 ms.

What is timed is the model as a caller uses it: ``TtHy4Model.decode_step`` followed by
``TtHy4Model.greedy``, for 8 users at the end of a one-million-position cache, the greedy token
of one step fed to the next, the position advancing by one each step, a synchronize after every
step. Host work of a step (uploads, op dispatch) is inside the time. Nothing below that entry
point is named here, so the model is free to change how it runs a step.

A 78-layer step is computed from three cut models with checkpoint weights (the decode weight
cache), each over its own zero-initialised cache:

    2 layers   0 dense FFN + full indexer, 1 MoE + full indexer
    5 layers   ... + 2, 3, 4 MoE + shared indexer
    9 layers   ... + 5 MoE + full indexer, 6, 7, 8 MoE + shared indexer

With T2, T5, T9 the step times: a shared layer S = (T5 - T2) / 3, a period of one full and three
shared layers P = T9 - T5, a full layer F = P - 3 S. Layers 5 .. 76 of the model are 18 such
periods and layer 77 is one more full layer, so

    step78 = T5 + 18 P + F

with the embedding, the head, the LM head and greedy counted once, inside T5.

Prints (stdout, run with -s):
    HY4_BENCH_SAMPLE step78_ms=<per timed step>
    HY4_BENCH T2_ms=.. T5_ms=.. T9_ms=.. shared_ms=.. full_ms=.. tok_s_per_user=..
    HY4_BENCH step78_ms=<median>

Job (alone on the board; it allocates caches of 32,768 rows per chip):
    HY4_DECODE_WEIGHT_CACHE=<dir> run_in_tree.sh <tree> <log> models/experimental/hy4_preview/tests/test_bench_decode.py -s

This file measures; it checks nothing about the values. Accuracy is the business of the other
tests.
"""

import gc
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.experimental.hy4_preview.tests.common import GALAXY_MESH, HY4_HF_MODEL_ENV
from models.experimental.hy4_preview.tt import prefill_bridge as pb
from models.experimental.hy4_preview.tt.common import MeshPlan
from models.experimental.hy4_preview.tt.kv_cache import KvCacheConfig, TtHy4KvCache
from models.experimental.hy4_preview.tt.model import WEIGHT_CACHE_ENV, Checkpoint, ModelConfig, TtHy4Model

USERS = 8
CONTEXT = 1 << 20
DEPTHS = (2, 5, 9)
WARM_STEPS = 3
TIMED_STEPS = int(os.environ.get("HY4_BENCH_STEPS", "8"))
TARGET_STEP_MS = 1e3 / 75
TRACE_REGION_BYTES = 256 << 20

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION_BYTES), GALAXY_MESH)],
    indirect=True,
    ids=["8x4-torus"],
)


def _sync(mesh_device) -> float:
    ttnn.synchronize_device(mesh_device)
    return time.perf_counter()


def _step_times(mesh_device, plan, ckpt, weight_cache, depth: int) -> list:
    """ms of each timed step of a ``depth``-layer model for USERS users at the end of the cache."""
    cfg = ModelConfig(num_layers=depth)
    full = tuple(layer for layer in range(depth) if cfg.is_full(layer))
    cache_cfg = KvCacheConfig(num_layers=depth, indexer_layers=full, max_users=USERS, max_context=CONTEXT, dtype="bfp8")
    cache = TtHy4KvCache(mesh_device, cache_cfg)
    model = TtHy4Model(plan, cfg, cache, ckpt, weight_cache=weight_cache)
    first = cache_cfg.capacity - 64
    tokens = torch.arange(USERS) * 1009 + 17
    times = []
    try:
        for step in range(WARM_STEPS + TIMED_STEPS):
            start = _sync(mesh_device)
            logits = model.decode_step(tokens, [first + step] * USERS)
            tokens = model.greedy(logits)
            times.append(1e3 * (_sync(mesh_device) - start))
        picked = model.tokens_to_torch(tokens).tolist()
        assert len(picked) == USERS, picked
    finally:
        del model
        cache.deallocate()
        gc.collect()
        ttnn.synchronize_device(mesh_device)
    return times[WARM_STEPS:]


@galaxy
def test_decode_step_8_users_one_million(mesh_device):
    root = os.environ.get(HY4_HF_MODEL_ENV)
    if not root or not os.path.isfile(os.path.join(root, "model.safetensors.index.json")):
        pytest.skip(f"{HY4_HF_MODEL_ENV} does not point at the checkpoint")
    weight_cache = os.environ.get(WEIGHT_CACHE_ENV)
    if not weight_cache:
        pytest.skip(f"{WEIGHT_CACHE_ENV} does not name the decode weight cache")
    ckpt = Checkpoint(root)
    plan = MeshPlan(mesh_device)

    samples = {depth: _step_times(mesh_device, plan, ckpt, weight_cache, depth) for depth in DEPTHS}

    def step78(t2: float, t5: float, t9: float) -> float:
        shared = (t5 - t2) / 3
        period = t9 - t5
        return t5 + 18 * period + (period - 3 * shared)

    per_step = [step78(*(samples[depth][i] for depth in DEPTHS)) for i in range(TIMED_STEPS)]
    t2, t5, t9 = (statistics.median(samples[depth]) for depth in DEPTHS)
    shared = (t5 - t2) / 3
    full = (t9 - t5) - 3 * shared
    median = step78(t2, t5, t9)
    for value in per_step:
        print(f"HY4_BENCH_SAMPLE step78_ms={value:.3f}")
    print(
        f"HY4_BENCH T2_ms={t2:.3f} T5_ms={t5:.3f} T9_ms={t9:.3f} shared_ms={shared:.3f} full_ms={full:.3f} "
        f"tok_s_per_user={1e3 / median:.4f} target_step_ms={TARGET_STEP_MS:.3f} "
        f"x_target={median / TARGET_STEP_MS:.1f} users={USERS} context={CONTEXT} timed_steps={TIMED_STEPS}"
    )
    print(f"HY4_BENCH step78_ms={median:.3f}")
