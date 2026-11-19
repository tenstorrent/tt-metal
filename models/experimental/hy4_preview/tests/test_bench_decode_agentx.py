# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode benchmark at the AgentX shape (tenstorrent/tt-metal#65884): the same measurement as
test_bench_decode.py (read its docstring: `decode_step` + `greedy` for 8 users, a 78-layer step
computed from cut models of 2, 5 and 9 layers), with the users at the context lengths of a
production-like agentic workload instead of all at one million.

The contexts are the octile midpoints of "context length at decode time, weighted by output tokens"
of a full AgentX run (InferenceX AIPerf agentic traces, 16 client slots, one hour, 2101 requests,
2026-11-16): requests arrive with 37K (p10) / 94K (p50) / 225K (p90) / 756K (max) prompt tokens,
generate 310 (p50) / 2192 (p90) tokens, and 97 % of a prompt is the prefix of the conversation's
previous turn. The cache keeps a capacity of one million positions per user, because the longest
requests need it.

Prints HY4_BENCH_AGENTX lines in the format of test_bench_decode.py's HY4_BENCH lines.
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

CONTEXT = 1 << 20  # cache capacity per user
# context of each user at the step that is timed (tokens already in its cache)
CONTEXTS = tuple(
    int(c)
    for c in os.environ.get("HY4_BENCH_CONTEXTS", "45609,71284,92682,115666,144011,175480,215110,535958").split(",")
)
USERS = len(CONTEXTS)
CONTEXTS_TEXT = ",".join(str(c) for c in CONTEXTS)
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
    tokens = torch.arange(USERS) * 1009 + 17
    times = []
    try:
        for step in range(WARM_STEPS + TIMED_STEPS):
            start = _sync(mesh_device)
            logits = model.decode_step(tokens, [context + step for context in CONTEXTS])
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
def test_decode_step_agentx_contexts(mesh_device):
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
        print(f"HY4_BENCH_AGENTX_SAMPLE step78_ms={value:.3f}")
    print(
        f"HY4_BENCH_AGENTX T2_ms={t2:.3f} T5_ms={t5:.3f} T9_ms={t9:.3f} shared_ms={shared:.3f} full_ms={full:.3f} "
        f"tok_s_per_user={1e3 / median:.4f} target_step_ms={TARGET_STEP_MS:.3f} "
        f"x_target={median / TARGET_STEP_MS:.1f} users={USERS} contexts={CONTEXTS_TEXT} timed_steps={TIMED_STEPS}"
    )
    print(f"HY4_BENCH_AGENTX step78_ms={median:.3f}")
