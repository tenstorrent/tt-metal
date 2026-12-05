# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive decode demo on the full pipeline-parallel GLM-5.3-Flash (after deepseek_v4_flash's
``tests/decode/test_full_model_decode_demo.py``).

The whole model is built once on the Galaxy: eight 1 x 4 tensor-parallel stages, one per mesh row, the 45 layers
split contiguously across them (embedding on the first stage, head on the last). A chat-templated prompt is
prefilled into a ``Session`` -- in chunks through the prefill path by default, or, with ``GLM_PP_PREFILL=decode``,
by replaying the decode step once per prompt token as the DeepSeek demo does -- and generation then continues
greedily one token per step against the session's caches (KDA conv tail + recurrent state, MLA latent + DSA
indexer pools), with no recompute over the prior context. Decode is traced by default: after the first (eager)
step every stage replays its captured trace against fixed ``max_seq`` caches, the stages chained by device-to-device
sockets and the logits streamed back over a D2H socket (``traced_decode.py``); ``GLM_PP_TRACED=0`` keeps the eager
decode and ``GLM_PP_HOST_INPUT=h2d`` feeds the step packet over an H2D socket instead of a copy.

DSA attends densely until a query sees more than ``index_topk`` tokens (position ``index_topk + index_kpool - 1``,
2051) and through the indexer's top-k pool selection from there on, so the sparse path is only exercised by runs
that reach that far (the default ``GLM_PP_MAX_NEW_TOKENS`` does).

Run it (ttnn venv)::

    GLM_PP_MAX_NEW_TOKENS=64 PYTHONPATH=$PWD TT_METAL_HOME=$PWD pytest -s \\
      models/experimental/glm53_flash/tests/pipeline_parallel_prefill/test_full_model_decode_demo.py

``GLM_PP_LAYERS=N`` caps the stack for bring-up (the output is then not meaningful text), ``GLM_PP_CACHE`` points at
the converted ttnn weight tiles, ``GLM_PP_PROMPT`` replaces the prompt and ``GLM_PP_CHUNK`` sets the prefill chunk.
Ctrl-C stops generation at the next step boundary and still reports what was generated.
"""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.model import GLMPipeline
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
MAX_NEW_TOKENS = int(os.environ.get("GLM_PP_MAX_NEW_TOKENS", "2560"))
PREFILL_MODE = os.environ.get("GLM_PP_PREFILL", "prefill")
CHUNK = int(os.environ.get("GLM_PP_CHUNK", "0"))  # 0: auto (fill every pipeline stage)
TRACED = os.environ.get("GLM_PP_TRACED", "1") != "0"
HOST_INPUT = os.environ.get("GLM_PP_HOST_INPUT", "copy")  # "h2d": H2D socket (Wormhole: < 64 steps, see traced_decode)
SPEC = os.environ.get("GLM_PP_SPEC", "0") not in ("0", "", "false")  # MTP speculative decode (spec_decode.py)
SPEC_CHECK = int(os.environ.get("GLM_PP_SPEC_CHECK", "0"))  # > 0: first decode that many tokens plainly, compare
TP, N_STAGES = 4, 8
REPORT_EVERY = 64
_DEFAULT_TEXT = (
    "Tell me the name of the top 10 movies of all time. Also list out the top 10 worst movies of all time. "
    "Give me details of why you choose those movies. Try to make your response as humours as possible. "
    "For context, I am putting together a light-hearted movie night for my friends, who love classic dramas, "
    "science fiction, and over-the-top comedies alike. Keep every entry short, mention the director and the "
    "release year, and end with a one-line joke about each film. Please format the answer as two clearly "
    "numbered lists, one for the best and one for the worst."
)
TEXT = os.environ.get("GLM_PP_PROMPT", _DEFAULT_TEXT if MAX_NEW_TOKENS >= 10 else "I")
# > 0: repeat the prompt text inside the chat turn until the prompt is at least this many tokens (decode timing at a
# given context length; the text is then not a sensible request)
PROMPT_TOKENS = int(os.environ.get("GLM_PP_PROMPT_TOKENS", "0"))


class _InterruptFlag:
    """Record SIGINT during the generation loop so a Ctrl-C ends it at a step boundary (with the session's caches
    consistent and the tokens so far reported) rather than unwinding from inside a device step."""

    def __init__(self):
        self.hit = False
        self._previous = None

    def __enter__(self):
        self._previous = signal.signal(signal.SIGINT, self._record)
        return self

    def __exit__(self, *exc):
        signal.signal(signal.SIGINT, self._previous)

    def _record(self, signum, frame):
        self.hit = True


def _assert_parallelism(model: GLMPipeline, n_layers: int) -> None:
    """The layout the demo pins: eight 1 x 4 TP stages covering every layer once, in order."""
    assert len(model.stages) == N_STAGES
    assert all(st.ctx.device.get_num_devices() == TP and st.ctx.tp == TP for st in model.stages)
    assert sum(model.placement, []) == list(range(n_layers))
    assert model.stages[0].first and model.stages[-1].last
    logger.info(f"parallelism: {N_STAGES} pipeline stages x TP{TP} ({N_STAGES * TP} chips), layers {model.placement}")


@pytest.mark.timeout(14400)  # a cold weight cache converts every expert to bfloat4_b; then thousands of steps
@torch.no_grad()
def test_full_model_decode_demo(stages):
    from models.experimental.glm53_flash_wh.tt.tokenizer_chat import load_tokenizer

    assert PREFILL_MODE in ("prefill", "decode"), f"GLM_PP_PREFILL must be prefill or decode, got {PREFILL_MODE!r}"
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    n_layers = min(int(os.environ.get("GLM_PP_LAYERS", cfg.num_hidden_layers)), cfg.num_hidden_layers)
    tokenizer = load_tokenizer(SNAPSHOT)

    t0 = time.perf_counter()
    model = GLMPipeline(stages, cfg, ModelSource(SNAPSHOT), n_layers=n_layers, cache_dir=CACHE, mtp=SPEC)
    logger.info(f"built {n_layers}/{cfg.num_hidden_layers} layers in {time.perf_counter() - t0:.0f}s")
    _assert_parallelism(model, n_layers)

    text_in = TEXT
    prompt_ids = tokenizer.encode_chat([{"role": "user", "content": text_in}])
    while len(prompt_ids) < PROMPT_TOKENS:
        text_in = text_in + "\n\n" + TEXT
        prompt_ids = tokenizer.encode_chat([{"role": "user", "content": text_in}])
    real_len = len(prompt_ids)
    sparse_from = cfg.index_topk + cfg.index_kpool - 1  # first position whose DSA selection is sparse
    end_pos = real_len + MAX_NEW_TOKENS - 1
    if end_pos < sparse_from:
        logger.warning(f"this run ends at pos {end_pos} < {sparse_from}: the DSA indexer selection is never sparse")
    else:
        logger.info(f"DSA indexer: dense below pos {sparse_from}, sparse top-{cfg.index_topk} selection from there on")

    # --- prefill ------------------------------------------------------------------------------------------- #
    session = model.new_session()
    t0 = time.perf_counter()
    if PREFILL_MODE == "prefill":
        logits = model.prefill(prompt_ids, chunk=CHUNK, session=session)
    else:
        for tok in prompt_ids:
            logits = model.decode(tok, session)
    t_prefill = time.perf_counter() - t0
    assert session.pos == real_len
    next_id = int(logits.argmax())
    logger.info(
        f"prefill ({real_len} tokens, {PREFILL_MODE} path) in {t_prefill:.2f}s "
        f"({real_len / t_prefill:.1f} tok/s) -> token id {next_id} {tokenizer.decode([next_id])!r}"
    )

    if SPEC:
        _spec_decode(model, cfg, tokenizer, prompt_ids, session, next_id)
        return

    # --- decode: feed the previous token at its position, read back the next-token logits ------------------ #
    decoder = (
        model.traced_decoder(session, max_seq=real_len + MAX_NEW_TOKENS, host_input=HOST_INPUT) if TRACED else None
    )
    step = decoder.decode if TRACED else (lambda tok: model.decode(tok, session))
    logger.info(f"decode: {'traced (max_seq ' + str(decoder.max_seq) + ')' if TRACED else 'eager'}")
    first_step = None
    generated = [next_id]
    window_tokens, window_time = 0, 0.0
    total_tokens, total_time = 0, 0.0
    try:
        with _InterruptFlag() as interrupt:
            while len(generated) < MAX_NEW_TOKENS:
                if interrupt.hit:
                    logger.info("interrupted; stopping generation")
                    break
                if tokenizer.is_stop_token(next_id):
                    logger.info(f"hit stop token {next_id}; stopping")
                    break
                pos = session.pos
                t0 = time.perf_counter()
                logits = step(next_id)
                next_id = int(logits.argmax())
                dt = time.perf_counter() - t0
                generated.append(next_id)
                if first_step is None:  # eager step + trace capture: not part of the steady-state throughput
                    first_step = dt
                    logger.info(f"first decode step (eager{' + trace capture' if TRACED else ''}): {dt:.2f}s")
                    continue
                window_tokens, window_time = window_tokens + 1, window_time + dt
                total_tokens, total_time = total_tokens + 1, total_time + dt
                if window_tokens == REPORT_EVERY:
                    logger.info(
                        f"decode throughput: {window_tokens / window_time:.2f} tok/s ({window_tokens} tokens in "
                        f"{window_time:.2f}s), DSA selection: {'sparse' if pos >= sparse_from else 'dense'} (pos {pos})"
                    )
                    window_tokens, window_time = 0, 0.0
    finally:
        if decoder is not None:
            decoder.release()

    if total_tokens:
        logger.info(
            f"decode throughput (overall): {total_tokens / total_time:.2f} tok/s "
            f"({total_tokens} steps in {total_time:.2f}s, {1e3 * total_time / total_tokens:.0f} ms/token)"
        )
        # one greppable line for notes/tt-metal-only (TTFT = this prefill; the first token comes from its logits)
        logger.info(
            f"PERF_SUMMARY prompt_tokens={real_len} prefill_s={t_prefill:.3f} prefill_tok_s={real_len / t_prefill:.1f} "
            f"first_step_s={first_step:.3f} decode_steps={total_tokens} "
            f"decode_ms={1e3 * total_time / total_tokens:.2f} decode_tok_s={total_tokens / total_time:.2f} "
            f"traced={int(TRACED)}"
        )
    assert generated, "no tokens were generated"
    assert session.pos == real_len + len(generated) - 1
    assert session.tokens == prompt_ids + generated[:-1]
    text = tokenizer.decode(generated)  # raises on an id outside the tokenizer vocabulary (an lm_head pad row)
    logger.info(f"PROMPT    : {tokenizer.decode(prompt_ids)!r}")
    logger.info(f"GENERATED : {text!r}  ({len(generated)} tokens, final pos {session.pos})")
    if n_layers == cfg.num_hidden_layers:
        reply = tokenizer.parse_assistant(generated)
        logger.info(f"reasoning: {len(reply.reasoning_content or '')} chars; content: {len(reply.content)} chars")


def _spec_decode(model, cfg, tokenizer, prompt_ids, session, next_id):
    """MTP speculative greedy decode; with GLM_PP_SPEC_CHECK=N the first N tokens are compared with plain decode."""
    import gc

    real_len = len(prompt_ids)
    reference = None
    if SPEC_CHECK:
        ref_session = model.new_session()
        logits = model.prefill(prompt_ids, chunk=CHUNK, session=ref_session)
        dec = model.traced_decoder(ref_session, max_seq=real_len + SPEC_CHECK + 8)
        reference = [int(logits.argmax())]
        ref_margin = [float("nan")]
        try:
            while len(reference) < SPEC_CHECK:
                lg = dec.decode(reference[-1])
                top = lg.topk(2).values
                reference.append(int(lg.argmax()))
                ref_margin.append(float(top[0] - top[1]))
        finally:
            dec.release()
        del dec, ref_session
        gc.collect()
    decoder = model.spec_decoder(session, max_seq=real_len + MAX_NEW_TOKENS + 8)
    generated, steps = [], 0
    t_start, t_window, n_window = None, time.perf_counter(), 0
    try:
        with _InterruptFlag() as interrupt:
            for new in decoder.generate(next_id, MAX_NEW_TOKENS):
                now = time.perf_counter()
                generated.extend(new)
                steps += 1
                if steps == 3:  # past the bootstrap draft and the eager steps + trace captures
                    t_start, t_window, n_window = now, now, 0
                    n_base = len(generated)
                elif t_start is not None:
                    n_window += len(new)
                    if n_window >= REPORT_EVERY:
                        logger.info(
                            f"spec decode: {n_window / (now - t_window):.2f} tok/s ({n_window} tokens), "
                            f"acceptance {decoder.stats['accepted'] / max(decoder.stats['steps'], 1):.3f}, "
                            f"pos {decoder.session.pos}"
                        )
                        t_window, n_window = now, 0
                if interrupt.hit or any(tokenizer.is_stop_token(t) for t in new):
                    break
    finally:
        decoder.release()
    if t_start is not None and len(generated) > n_base:
        dt = time.perf_counter() - t_start
        n = len(generated) - n_base
        logger.info(
            f"spec decode (overall): {n / dt:.2f} tok/s ({n} tokens in {dt:.2f}s), "
            f"acceptance {decoder.stats['accepted']}/{decoder.stats['steps']} = "
            f"{decoder.stats['accepted'] / max(decoder.stats['steps'], 1):.3f}"
        )
    st = decoder.stats
    if st["n_timed"]:
        logger.info(
            f"spec step: verify {1e3 * st['t_verify'] / st['n_timed']:.1f} ms + draft "
            f"{1e3 * st['t_draft'] / st['n_timed']:.1f} ms (host argmax included), {st['n_timed']} steps"
        )
    logger.info(f"GENERATED : {tokenizer.decode(generated)!r}  ({len(generated)} tokens)")
    if reference is not None:
        n = min(len(reference), len(generated))
        first_diff = next((i for i in range(n) if reference[i] != generated[i]), None)
        logger.info(f"plain vs spec: first {n} tokens, first difference at {first_diff}")
        if first_diff is not None:
            logger.info(
                f"top-1 / top-2 logit gap there: plain {ref_margin[first_diff]:.4f}, spec "
                f"{decoder.margins[first_diff]:.4f} (smallest plain gap over the {n} tokens: "
                f"{min(m for m in ref_margin[1:n]):.4f})"
            )
        if first_diff is not None:
            logger.info(f"plain: {tokenizer.decode(reference[first_diff:first_diff + 20])!r}")
            logger.info(f"spec : {tokenizer.decode(generated[first_diff:first_diff + 20])!r}")
