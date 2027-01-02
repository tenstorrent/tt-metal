# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Wall time of the whole model on the test sample, prompt by prompt and as a stream.

Two runs compile every program and capture the prefill, decode and flow traces. Then `TIMED_RUNS` runs replay the
traces, each with the same seed, so each draws the same CoT; their mean wall time is the end-to-end figure.

The stream's prompts (`stream_tick`, at 10 Hz) carry frame keys, so past the first tick the prefill encodes one
frame per camera. Its first `STREAM_UNTIMED_TICKS` ticks compile every program and capture the traces.
"""

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.tests._util import traced_model
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.samples import CAMERA_FRAME_COUNTS, CAPTURE_PERIOD_US, stream_tick

UNTIMED_RUNS = 2
TIMED_RUNS = 3
STREAM_UNTIMED_TICKS = 3


@traced_model
@pytest.mark.timeout(1500)
def test_e2e_perf(device, cfg, sample_inputs):
    with Alpamayo2EdgeTT.from_pretrained(device, cfg) as model:
        for _ in range(UNTIMED_RUNS):
            expected = model.run(sample_inputs, seed=cases.SEED)
        runs = [model.run(sample_inputs, seed=cases.SEED) for _ in range(TIMED_RUNS)]
    for run in runs:
        assert torch.equal(run.prediction.cot_tokens, expected.prediction.cot_tokens)
        assert torch.equal(run.prediction.actions, expected.prediction.actions)

    tokens = expected.prediction.cot_tokens.shape[1]
    logger.info(f"prompt: {sample_inputs.input_ids.shape[1]} tokens; CoT: {tokens} tokens")
    seconds = [run.seconds for run in runs]
    logger.info(
        f"mean of {TIMED_RUNS} {sum(seconds) / TIMED_RUNS * 1e3:.1f} ms "
        f"(min {min(seconds) * 1e3:.1f}, max {max(seconds) * 1e3:.1f})"
    )


@traced_model
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("drafted", [False, True], ids=["plain", "drafted"])
def test_stream_perf(device, cfg, sample_inputs, drafted):
    """With ``drafted``, each tick from the second on is drafted by the CoT of the tick before."""
    with Alpamayo2EdgeTT.from_pretrained(device, cfg) as model:
        prefill = model.prefill_step
        draft = None

        def tick(number):
            nonlocal draft
            inputs, keys = stream_tick(sample_inputs, number * CAPTURE_PERIOD_US, model.stored_frame_keys())
            plan = prefill.plan(inputs, keys, drafted=drafted)
            result = model.run(inputs, seed=cases.SEED, frame_keys=keys, cot_draft=draft)
            if drafted:
                draft = result.prediction.cot_tokens[0].tolist()
            return result, len(plan.encoded)

        for number in range(STREAM_UNTIMED_TICKS):
            tick(number)
        trace_id = prefill.trace.trace_id
        runs = []
        for number in range(STREAM_UNTIMED_TICKS, STREAM_UNTIMED_TICKS + TIMED_RUNS):
            result, encoded = tick(number)
            assert encoded == len(CAMERA_FRAME_COUNTS), f"tick {number} encoded {encoded} frames"
            assert prefill.trace.trace_id == trace_id, "a steady tick captured the prefill again"
            runs.append(result)

    seconds = [run.seconds for run in runs]
    logger.info(
        f"stream{', drafted' if drafted else ''}, {len(CAMERA_FRAME_COUNTS)} new frames a tick: mean of {TIMED_RUNS} "
        f"{sum(seconds) / TIMED_RUNS * 1e3:.1f} ms (min {min(seconds) * 1e3:.1f}, max {max(seconds) * 1e3:.1f}); "
        f"CoT lengths {[run.prediction.cot_tokens.shape[1] for run in runs]}"
    )
