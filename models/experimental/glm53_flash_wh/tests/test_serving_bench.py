# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Serving-style benchmark of the full pipeline-parallel model, in the shape of the tt-inference-server / vLLM
``bench serve`` rows the Blackhole Galaxy reports (random-token prompts, greedy, EOS ignored, distinct prompts, a
warm-up of every shape before the timed run):

* ``c1``: for each ISL in ``GLM_BENCH_ISL`` (default 128,2048,8192): TTFT = prefill wall time of a fresh prompt
  (its logits give the first token), then ``GLM_BENCH_OSL - 1`` traced decode steps -> TPOT, tok/s/user.
* ``cN`` for N in ``GLM_BENCH_USERS`` (default 8,32): N fresh ISL ``GLM_BENCH_ISL_MULTI`` (128) prompts prefilled one
  through the pipeline at once (``prefill_users``; TTFT of user u = time until its logits are on the host), then ``pipelined_decode.PipelinedDecoder`` keeps
  all N in flight through the 8 stages -> per-user decode tok/s, aggregate output tok/s.

Every result is one ``BENCH`` log line (grep-able), e.g.::

    BENCH c1 isl=128 osl=128 ttft_ms=... tpot_ms=... tok_s_user=... tok_s_total=...

    GLM_BENCH_ISL=128 GLM_BENCH_USERS=8 pytest -s models/experimental/glm53_flash_wh/tests/test_serving_bench.py
"""

from __future__ import annotations

import gc
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

# greedy serving: the last stage picks the token on device (identical tokens, +5% at c8); set before the model import
os.environ.setdefault("GLM_PP_DEVICE_ARGMAX", "1")

from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig  # noqa: E402
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.model import GLMPipeline
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.pipelined_decode import (
    PipelinedDecoder,
    prefill_users,
)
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
MULTI_PREFILL = os.environ.get("GLM_BENCH_MULTI_PREFILL", "pipelined")  # pipelined | sequential
CHECK = int(os.environ.get("GLM_BENCH_CHECK", "32"))  # > 0: tokens of the solo decode the multi-user run must match
SPEC = os.environ.get("GLM_BENCH_SPEC", "0") not in ("0", "", "false")  # c1 rows decode with MTP speculative decode


PROBE_TEXT = (
    "Explain how a refrigerator keeps food cold. Describe the refrigeration cycle step by step: the compressor, the "
    "condenser coils, the expansion valve and the evaporator, and what happens to the refrigerant in each part."
)


def _bench(msg: str) -> None:
    logger.info("BENCH " + msg)


@pytest.mark.timeout(14400)
@torch.no_grad()
def test_serving_bench(stages):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    t0 = time.perf_counter()
    model = GLMPipeline(stages, cfg, ModelSource(SNAPSHOT), cache_dir=CACHE, mtp=SPEC)
    logger.info(f"built in {time.perf_counter() - t0:.0f}s")
    from models.experimental.glm53_flash_wh.tt.tokenizer_chat import load_tokenizer

    tokenizer = load_tokenizer(SNAPSHOT)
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
        if SPEC:  # MTP: 1 or 2 tokens a verify step; tok/s/user over the steps after the eager / capture ones
            dec = model.spec_decoder(session, max_seq=isl + OSL + 8)
            stamps, n_tok = [], []
            try:
                for new in dec.generate(tok, OSL):
                    stamps.append(time.perf_counter())
                    n_tok.append(len(new))
                acc = dec.stats["accepted"] / max(dec.stats["steps"], 1)
            finally:
                dec.release()
            k = 3  # past the bootstrap draft and the eager steps + trace captures
            rate = sum(n_tok[k + 1 :]) / (stamps[-1] - stamps[k])
            e2e = stamps[-1] - t  # t: the prefill start
            _bench(
                f"c1-mtp isl={isl} osl={OSL} ttft_ms={1e3 * ttft:.1f} prefill_tok_s={isl / ttft:.1f} "
                f"tok_s_user={rate:.2f} tpot_ms={1e3 / rate:.2f} acceptance={acc:.3f} "
                f"tok_s_total_e2e={sum(n_tok) / e2e:.2f}"
            )
            del session, dec
            gc.collect()  # the spec decoder's L1 buffers sit in reference cycles; left alive they clash with prefill CBs
            continue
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
    for n in [] if SPEC else USERS:  # prefill_users / PipelinedDecoder run without the MTP layer
        # correctness probe: users 0 and n - 1 share a real chat prompt (random-token prompts give near-tied logits,
        # whose greedy continuation flips with rounding noise between any two runs) whose solo continuation is known
        probe = tokenizer.encode_chat([{"role": "user", "content": PROBE_TEXT}])
        max_seq = max(len(probe), ISL_MULTI) + OSL + 1
        solo = None
        if CHECK:
            s = model.new_session()
            tok = int(model.prefill(probe, chunk=CHUNK, session=s).argmax())
            solo = [tok]
            d = model.traced_decoder(s, max_seq=max_seq)
            try:
                for _ in range(CHECK - 1):
                    tok = int(d.decode(tok).argmax())
                    solo.append(tok)
            finally:
                d.release()
            del s, d
        prompts = [probe] + [prompt(ISL_MULTI) for _ in range(n - 2)] + ([probe] if n > 1 else [])
        prefill_users(model, prompts[:2], [model.new_session() for _ in range(2)])  # warm-up
        sessions = [model.new_session() for _ in range(n)]
        done = {}
        t_start = time.perf_counter()
        if MULTI_PREFILL == "pipelined":
            logits = prefill_users(
                model, prompts, sessions, chunk=CHUNK, on_done=lambda u: done.__setitem__(u, time.perf_counter())
            )
        else:
            logits = []
            for u in range(n):
                logits.append(model.prefill(prompts[u], chunk=CHUNK, session=sessions[u]))
                done[u] = time.perf_counter()
        ttfts = [done[u] - t_start for u in range(n)]
        firsts = [int(lg.argmax()) for lg in logits]
        t_prefill_all = time.perf_counter() - t_start
        dec = PipelinedDecoder(model, sessions, max_seq=max_seq)
        try:
            # untimed first round (eager + capture of every user's traces), then the timed steps
            first_round = dec.generate(1, first_tokens=firsts)
            arrivals = {u: [] for u in range(n)}
            clock = time.perf_counter
            t0 = clock()
            outs = dec.generate(OSL - 2, on_token=lambda u, i: arrivals[u].append(clock()))
            t_dec = clock() - t0
        finally:
            dec.release()
        if solo is not None:
            logger.info(f"CHECK solo      : {solo[:12]}")
            bad = []
            for u in sorted({0, n - 1}):
                got = ([firsts[u]] + first_round[u] + outs[u])[: len(solo)]  # noqa: RUF005
                match = sum(a == b for a, b in zip(got, solo))
                logger.info(f"CHECK c{n} user {u}: {match}/{len(solo)} tokens match the solo decode: {got[:12]}")
                if got[: min(8, len(solo))] != solo[: min(8, len(solo))]:
                    bad.append(u)
            assert not bad, f"users {bad} diverge from the solo decode"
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
        del sessions, dec, logits
