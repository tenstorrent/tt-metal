# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A CoT draft checked in the prefill against the same prompt and seed without a draft.

Each seed's CoT without a draft drafts the runs after it: whole, so no decode step runs; with a wrong token at
its middle, so the decode steps start there; and empty, so every token takes its step. Each draws the same CoT,
since each token is drawn with the seed its decode step would take. All prompts without a draft run first: a
draft changes the prefill's shape, and the drafted runs compile, capture and replay its trace in turn.
"""

import pytest
from loguru import logger

from models.experimental.alpamayo2_edge.tests._util import full_depth_only, pcc, traced_model
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.tt_dit.utils.check import assert_quality

SEEDS = range(4)
# A kept draft token's cache row comes from the prefill, not from a decode step, so the expert attends over
# slightly different keys and values.
DRAFT_ACTIONS_PCC = 0.99


@traced_model
@pytest.mark.timeout(1500)
# A shallow model's near-flat distributions let the prefill's and the decode step's rounding draw different tokens.
@pytest.mark.parametrize("greedy", [pytest.param(False, marks=full_depth_only), True], ids=["sampled", "greedy"])
def test_cot_draft(device, cfg, sample_inputs, greedy):
    anchor = cfg.tokens.future_start
    with Alpamayo2EdgeTT.from_pretrained(device, cfg) as model:
        steps = []
        launch, queue = model.decode_step.launch, model.decode_step.queue

        def counted(step):
            def call(*args, **kwargs):
                steps.append(1)
                return step(*args, **kwargs)

            return call

        model.decode_step.launch, model.decode_step.queue = counted(launch), counted(queue)

        def run(seed, draft=None):
            steps.clear()
            result = model.run(sample_inputs, seed=seed, greedy=greedy, cot_draft=draft)
            return result.prediction.cot_tokens[0].tolist(), len(steps), result.prediction.actions

        plain = {seed: run(seed) for seed in SEEDS}
        for seed in SEEDS:
            cot, plain_steps, actions = plain[seed]
            assert cot[-1] == anchor and plain_steps == len(cot), f"seed {seed}: {cot} in {plain_steps} steps"
            middle = len(cot) // 2
            wrong = list(cot)
            # Any other id that is not the anchor.
            wrong[middle] = cot[middle] + 1 if cot[middle] + 1 != anchor else cot[middle] + 2
            cases = {"whole": (cot, 0), "wrong middle": (wrong, len(cot) - middle), "empty": ([], len(cot))}
            for name, (draft, expected_steps) in cases.items():
                if name == "wrong middle" and middle == len(cot) - 1:
                    # A CoT of one or two tokens has no middle token before the anchor.
                    continue
                drafted, drafted_steps, drafted_actions = run(seed, draft)
                logger.info(
                    f"seed {seed}, {name} draft: CoT {drafted}, {drafted_steps} decode steps, "
                    f"actions PCC {pcc(actions, drafted_actions) * 100:.4f} %"
                )
                assert drafted == cot, f"seed {seed}, {name} draft drew {drafted}, without a draft {cot}"
                assert drafted_steps == expected_steps, f"seed {seed}, {name} draft: {drafted_steps} decode steps"
                assert_quality(actions, drafted_actions, pcc=DRAFT_ACTIONS_PCC)
