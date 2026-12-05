# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Serving-style benchmark of the full pipeline-parallel model, in the shape of the tt-inference-server / vLLM
``bench serve`` rows the Blackhole Galaxy reports (random-token prompts, greedy, EOS ignored, distinct prompts, a
warm-up of every shape before the timed run):

* ``c1``: for each ISL in ``GLM_BENCH_ISL`` (default 128,2048,8192): TTFT = prefill wall time of a fresh prompt
  (its logits give the first token), then ``GLM_BENCH_OSL - 1`` traced decode steps -> TPOT, tok/s/user.
* ``cN`` for N in ``GLM_BENCH_USERS`` (default 8,32): N fresh ISL ``GLM_BENCH_ISL_MULTI`` (128) prompts prefilled one
  after another (TTFT of user u = time until its prefill is done), then ``pipelined_decode.PipelinedDecoder`` keeps
  all N in flight through the 8 stages -> per-user decode tok/s, aggregate output tok/s.

Every result is one ``BENCH`` log line (grep-able), e.g.::

    BENCH c1 isl=128 osl=128 ttft_ms=... tpot_ms=... tok_s_user=... tok_s_total=...

    GLM_BENCH_ISL=128 GLM_BENCH_USERS=8 pytest -s models/experimental/glm53_flash_wh/tests/test_serving_bench.py
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.model import GLMPipeline
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.pipelined_decode import PipelinedDecoder
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
_ints = lambda name, default: [int(x) for x in os.environ.get(name, default).split(",") if x.strip()]
ISL = _ints("GLM_BENCH_ISL", "128,2048,8192")
USERS = _ints("GLM_BENCH_USERS", "8,32")
ISL_MULTI = int(os.environ.get("GLM_BENCH_ISL_MULTI", "128"))
OSL = int(os.environ.get("GLM_BENCH_OSL", "128"))
CHUNK = int(os.environ.get("GLM_PP_CHUNK", "0"))


def _bench(msg: str) -> None:
    logger.info("BENCH " + msg)


@pytest.mark.timeout(14400)
@torch.no_grad()
def test_serving_bench(stages):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    t0 = time.perf_counter()
    model = GLMPipeline(stages, cfg, ModelSource(SNAPSHOT), cache_dir=CACHE, mtp=False)
    logger.info(f"built in {time.perf_counter() - t0:.0f}s")
    gen = torch.Generator().manual_seed(1234)
    prompt = lambda n: torch.randint(1000, cfg.vocab_size - 1000, (n,), generator=gen).tolist()

    # ---- single user -------------------------------------------------------------------------------------- #
    for isl in ISL:
        model.prefill(prompt(isl), chunk=CHUNK, session=model.new_session())  # warm-up: compile this shape
        session = model.new_session()
        ids = prompt(isl)
        t = time.perf_counter()
        logits = model.prefill(ids, chunk=CHUNK, session=session)
        ttft = time.perf_counter() - t
        tok = int(logits.argmax())
        dec = model.traced_decoder(session, max_seq=isl + OSL + 1)
        steps = []
        try:
            for i in range(OSL - 1):
                t = time.perf_counter()
                tok = int(dec.decode(tok).argmax())
                steps.append(time.perf_counter() - t)
        finally:
            dec.release()
        # step 0 is eager + capture (and a form switch re-captures): report steady state and the full mean
        steady = steps[1:]
        tpot = statistics.median(steady)
        mean_all = sum(steps) / len(steps)
        e2e = ttft + sum(steps)
        _bench(
            f"c1 isl={isl} osl={OSL} ttft_ms={1e3 * ttft:.1f} prefill_tok_s={isl / ttft:.1f} "
            f"tpot_ms={1e3 * tpot:.2f} tok_s_user={1 / tpot:.2f} tpot_mean_incl_capture_ms={1e3 * mean_all:.1f} "
            f"tok_s_total_e2e={OSL / e2e:.2f}"
        )
        del session, dec

    # ---- N users in flight -------------------------------------------------------------------------------- #
    for n in USERS:
        sessions, firsts, ttfts = [], [], []
        model.prefill(prompt(ISL_MULTI), chunk=CHUNK, session=model.new_session())  # warm-up
        t_start = time.perf_counter()
        for u in range(n):
            s = model.new_session()
            lg = model.prefill(prompt(ISL_MULTI), chunk=CHUNK, session=s)
            ttfts.append(time.perf_counter() - t_start)
            sessions.append(s)
            firsts.append(int(lg.argmax()))
        t_prefill_all = time.perf_counter() - t_start
        dec = PipelinedDecoder(model, sessions, max_seq=ISL_MULTI + OSL + 1)
        try:
            # untimed first round (eager + capture of every user's traces), then the timed steps
            dec.generate(1, first_tokens=firsts)
            arrivals = {u: [] for u in range(n)}
            clock = time.perf_counter
            t0 = clock()
            outs = dec.generate(OSL - 2, on_token=lambda u, i: arrivals[u].append(clock()))
            t_dec = clock() - t0
        finally:
            dec.release()
        n_tok = sum(len(o) for o in outs)
        per_user = [
            (len(arrivals[u]) - 1) / (arrivals[u][-1] - arrivals[u][0]) for u in range(n) if len(arrivals[u]) > 1
        ]
        _bench(
            f"c{n} isl={ISL_MULTI} osl={OSL} ttft_ms_mean={1e3 * statistics.mean(ttfts):.1f} "
            f"ttft_ms_max={1e3 * max(ttfts):.1f} prefill_all_s={t_prefill_all:.2f} "
            f"tok_s_user={statistics.mean(per_user):.2f} tpot_ms={1e3 / statistics.mean(per_user):.1f} "
            f"tok_s_total_decode={n_tok / t_dec:.1f} decode_tokens={n_tok} decode_s={t_dec:.2f}"
        )
        del sessions, dec
