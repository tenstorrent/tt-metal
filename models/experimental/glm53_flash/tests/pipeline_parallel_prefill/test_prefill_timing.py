# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-side prefill timing on the full model: end-to-end prefill wall time for a few prompt lengths (cold = first
call with program compilation, warm = repeat), then one synchronized pass that splits each stage's chunk time into
input (embed / host upload), layers (device, synchronized), MTP rows and output (host download / logits).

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

import ttnn
from models.experimental.glm53_flash.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill import model as pp
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.common import ChunkInfo
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.weights import ModelSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
LENGTHS = [int(x) for x in os.environ.get("GLM_PP_TIMING_LENGTHS", "136,2048,8192").split(",")]
CHUNK = int(os.environ.get("GLM_PP_CHUNK", "2048"))
MTP = os.environ.get("GLM_PP_TIMING_MTP", "1") != "0"


def _sync(stage):
    ttnn.synchronize_device(stage.ctx.device)


@pytest.mark.timeout(7200)
@torch.no_grad()
def test_prefill_timing(stages):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    t0 = time.perf_counter()
    m = pp.GLMPipelinePrefill(stages, cfg, ModelSource(SNAPSHOT), cache_dir=CACHE, mtp=MTP)
    logger.info(f"built in {time.perf_counter() - t0:.1f}s, placement {[len(p) for p in m.placement]}")
    g = torch.Generator().manual_seed(0)

    def run(n, label):
        ids = torch.randint(1000, cfg.vocab_size - 1000, (n,), generator=g)
        s = m.new_session()
        t = time.perf_counter()
        m.prefill(ids, chunk=CHUNK, session=s)
        dt = time.perf_counter() - t
        logger.info(f"{label} prefill {n:5d} tokens: {dt:7.2f}s  ({n / dt:7.1f} tok/s)")
        del s
        return dt

    for n in LENGTHS:
        run(n, "cold")
        run(n, "warm")
        run(n, "warm")

    # one synchronized pass: per stage, per chunk, where the time goes
    rec = []
    orig = pp.GLMPipelinePrefill._stage_step

    def timed(self, s, payload, states, start, rows, n_valid, want_logits):
        stage = self.stages[s]
        _sync(stage)
        t = [time.perf_counter()]
        info = ChunkInfo(stage.ctx, start, rows, n_valid, self.cfg.index_kpool)
        streams = stage.embed_tokens(payload, rows) if stage.first else pp.streams_from_host(stage.ctx, payload, rows)
        _sync(stage)
        t.append(time.perf_counter())
        streams, states = stage.run_layers(streams, states, info)
        _sync(stage)
        t.append(time.perf_counter())
        if stage.last and self._mtp_job is not None:
            self._mtp_prefill(stage, streams, start, rows, n_valid)
            _sync(stage)
        t.append(time.perf_counter())
        if stage.last:
            out = stage.logits(streams, n_valid - 1) if want_logits else None
        else:
            out = pp.streams_to_host(stage.ctx, streams)[:n_valid]
        _sync(stage)
        t.append(time.perf_counter())
        ttnn.deallocate(streams)
        rec.append((s, start, rows, *[b - a for a, b in zip(t, t[1:])], t[-1] - t[0]))
        return out, states

    pp.GLMPipelinePrefill._stage_step = timed
    try:
        for n in LENGTHS:
            rec.clear()
            ids = torch.randint(1000, cfg.vocab_size - 1000, (n,), generator=g)
            s = m.new_session()
            t = time.perf_counter()
            m.prefill(ids, chunk=CHUNK, session=s, pipelined=False)
            dt = time.perf_counter() - t
            logger.info(f"--- synchronized, unpipelined prefill {n} tokens: {dt:.2f}s")
            logger.info("stage  start  rows   input  layers   mtp  output  total [ms]  layers")
            for s_, start, rows, a, b, c, d, tot in rec:
                logger.info(
                    f"{s_:5d} {start:6d} {rows:5d} {a * 1e3:7.1f} {b * 1e3:7.1f} {c * 1e3:5.1f} {d * 1e3:7.1f}"
                    f" {tot * 1e3:9.1f}  {m.placement[s_]}"
                )
            del s
    finally:
        pp.GLMPipelinePrefill._stage_step = orig
