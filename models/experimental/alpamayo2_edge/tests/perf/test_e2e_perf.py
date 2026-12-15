# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Wall time of the whole model on the test sample, stage by stage.

Two runs compile every program and capture the prefill, decode and flow traces. Then `TIMED_RUNS` runs replay the
traces, each with the same seed, so each draws the same CoT; their mean wall time is the end-to-end figure.
"""

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.tests._util import traced_model
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases

UNTIMED_RUNS = 2
TIMED_RUNS = 3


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
    for stage in runs[0].timings:
        seconds = [run.timings[stage] for run in runs]
        logger.info(
            f"{stage:6s} mean of {TIMED_RUNS} {sum(seconds) / TIMED_RUNS * 1e3:8.1f} ms "
            f"(min {min(seconds) * 1e3:.1f}, max {max(seconds) * 1e3:.1f})"
        )
