# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill on the full model: the socket handoff against the host one (same logits), the pipeline-filling chunk size
against the fixed 2048, cold / warm wall times, and a per-stage timeline of the longest prompt (each stage
synchronized after each chunk) with the time every stage held a chunk at once.

    GLM_PP_TIMING_LENGTHS=136,2048,8192 pytest -s \\
        models/experimental/glm53_flash/tests/pipeline_parallel_prefill/test_prefill_timing.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill import model as pp
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
LENGTHS = [int(x) for x in os.environ.get("GLM_PP_TIMING_LENGTHS", "136,2048,8192").split(",")]
CHUNK = int(os.environ.get("GLM_PP_CHUNK", "0"))  # 0: auto (fill every pipeline stage)
MTP = os.environ.get("GLM_PP_TIMING_MTP", "1") != "0"


@pytest.mark.timeout(7200)
@torch.no_grad()
def test_prefill_timing(stages):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    t0 = time.perf_counter()
    m = pp.GLMPipelinePrefill(stages, cfg, ModelSource(SNAPSHOT), cache_dir=CACHE, mtp=MTP)
    logger.info(f"built in {time.perf_counter() - t0:.1f}s, placement {[len(p) for p in m.placement]}")
    g = torch.Generator().manual_seed(0)
    prompts = {n: torch.randint(1000, cfg.vocab_size - 1000, (n,), generator=g) for n in LENGTHS}
    d2d_default = pp.D2D_HANDOFF

    def run(n, chunk, d2d, label=None, timeline=None):
        pp.D2D_HANDOFF = d2d
        m.timeline = timeline
        s = m.new_session()
        t = time.perf_counter()
        try:
            lg = m.prefill(prompts[n], chunk=chunk, session=s)
        finally:
            pp.D2D_HANDOFF = d2d_default
            m.timeline = None
        dt = time.perf_counter() - t
        if label:
            c = chunk or pp.auto_chunk(n, len(m.stages))
            logger.info(f"{label:28s} {n:5d} tokens, chunk {c:4d}: {dt:7.2f}s  ({n / dt:7.1f} tok/s)")
        del s
        return lg, dt

    # correctness: the sockets carry the streams exactly; the auto chunking only changes the chunk boundaries
    n = max(LENGTHS)
    auto = pp.auto_chunk(n, len(m.stages))
    host, _ = run(n, auto, False)
    sock, _ = run(n, auto, True)
    big, _ = run(n, min(n, pp.MAX_CHUNK), True)
    # different chunk boundaries round differently (KDA carry, MoE routing near-ties over 42 layers): measured
    # 2026-11-30 at KL ~1e-3 (text) / 5e-3 - 1.1e-2 (random tokens) between chunk sizes, the same before today's prefill
    # changes; runs with the same chunks are bit-identical
    p, q = torch.softmax(big, -1), torch.softmax(sock, -1)
    kl = float((p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum())
    logger.info(
        f"{n} tokens: sockets vs host (chunk {auto}) max |diff| {float((sock - host).abs().max()):.3e}; "
        f"chunk {auto} vs {min(n, pp.MAX_CHUNK)}: KL {kl:.2e}, argmax {int(sock.argmax())} vs {int(big.argmax())}"
    )
    assert torch.equal(sock, host), "the socket handoff changed the logits"
    assert kl < 0.02 and int(sock.argmax()) == int(big.argmax())

    for n in LENGTHS if os.environ.get("GLM_PP_TIMING_SKIP_RUNS") != "1" else []:
        run(n, CHUNK, True, "cold  sockets, auto chunk")
        run(n, CHUNK, True, "warm  sockets, auto chunk")
        run(n, 2048, False, "warm  host,    chunk 2048")
        run(n, 2048, True, "warm  sockets, chunk 2048")

    # occupancy: every stage synchronized after each chunk (adds a little), intervals relative to the start
    n = max(LENGTHS)
    tl = []
    run(n, CHUNK, True)  # warm: every chunk start compiles its own attention programs
    run(n, CHUNK, True, "warm  sockets (no timeline)")
    _, dt = run(n, CHUNK, True, "timeline sockets", timeline=tl)
    t_start = min(t for _, _, t, _ in tl)
    n_st = len(m.stages)
    busy = [0.0] * n_st
    rows = {}
    for s_, c, a, b in tl:
        busy[s_] += b - a
        rows.setdefault(s_, []).append(f"c{c}:{(a - t_start) * 1e3:6.0f}-{(b - t_start) * 1e3:6.0f}")
    for s_ in range(n_st):
        logger.info(f"stage {s_}: busy {busy[s_] / dt * 100:5.1f}%  " + " ".join(rows[s_]))
    # how long all stages had a chunk at once
    edges = sorted({t for _, _, a, b in tl for t in (a, b)})
    full = 0.0
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        if len({s_ for s_, _, x, y in tl if x <= mid < y}) == n_st:
            full += b - a
    logger.info(f"all {n_st} stages busy at once for {full * 1e3:.0f} ms of {dt * 1e3:.0f} ms")
