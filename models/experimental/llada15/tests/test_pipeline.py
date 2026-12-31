# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 1.5 end to end on four chips: a short prompt in, a detailed prompt out, with the model's own sampling.

Set LLADA_MODEL_DIR to the checkpoint folder. 256 steps per answer: fewer would change the sampler, not shrink the test.
"""

import time

import pytest
from loguru import logger

import ttnn
from models.experimental.llada15.tests import reference
from models.experimental.llada15.tests.text_checks import PROMPTS, text_defects
from models.experimental.llada15.tt.pipeline import LLaDAPipeline


@pytest.mark.timeout(840)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [((1, 4), {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 200_000_000})],
    ids=["1x4"],
    indirect=True,
)
def test_prompt_upsampling(mesh_device):
    pipeline = LLaDAPipeline(mesh_device, reference.model_dir())

    def generate(user, block_length):
        messages = [
            {"role": "system", "content": reference.SYSTEM_INSTRUCTION},
            {"role": "user", "content": user},
        ]
        return pipeline.generate(pipeline.encode(messages), block_length=block_length)

    requests = [(block_length, user) for block_length in (256, 32) for user in PROMPTS]
    answers, results = {}, {}
    try:
        for block_length, user in requests:  # both block lengths through the one trace the first request captures
            start = time.perf_counter()
            tokens = answers[block_length, user] = generate(user, block_length)
            seconds = time.perf_counter() - start
            text = pipeline.decode(tokens)
            results[block_length, user] = text_defects(user, tokens, text)
            logger.info(f"block {block_length}, {seconds:.1f} s, {results[block_length, user] or 'ok'}: {text!r}")
        # A request leaves nothing behind for the next one.
        block_length, user = requests[1]
        assert generate(user, block_length) == answers[block_length, user]
    finally:
        pipeline.release()

    defects = {key: found for key, found in results.items() if found}
    assert not defects
