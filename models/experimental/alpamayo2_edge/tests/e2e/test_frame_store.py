# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A stream's prompts with frame keys, which take the frames seen before from the frame store, against the same
prompts encoded whole.

The stream is built from the test sample (``stream_tick``). The first tick encodes every frame; from then on each
tick encodes one frame per camera, at one shape, so tick 1 runs op by op, tick 2 captures the trace and tick 3
replays it.
"""

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.tests._util import PRECISION, full_depth_only, pcc, traced_model
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation.samples import CAMERA_FRAME_COUNTS, stream_tick
from models.tt_dit.utils.check import assert_quality

TICKS = 4
# A stored frame was encoded in another group than the whole prompt puts it in. At fp32 accumulation a row's
# tokens do not depend on its group, so they match; at bf16 accumulation the vision LayerNorm's sums round
# differently per group, and each tick's stored frames add to the drift.
FRAME_STORE_PCC = 0.998
# The test inputs are random pixels, which move the outputs less than that drift, so the stale store is only
# required to change them.
STALE_STORE_PCC = 0.9999


@full_depth_only
@traced_model
@pytest.mark.timeout(1500)
def test_frame_store(device, cfg, sample_inputs):
    anchor = torch.tensor([cfg.tokens.future_start])
    noise = torch.randn(1, cfg.action.n_waypoints, cfg.action.action_dim, generator=torch.Generator().manual_seed(0))
    ticks = [stream_tick(sample_inputs, t) for t in range(TICKS)]

    def run(model, inputs, keys):
        return model.run(inputs, forced_cot=anchor, noise=noise, read_cot_logits=True, frame_keys=keys)

    with Alpamayo2EdgeTT.from_pretrained(device, cfg, precision=PRECISION) as model:
        prefill = model.prefill_step
        stored, encoded, trace_ids = [], [], []
        for inputs, keys in ticks:
            encoded.append(len(prefill.plan(inputs, keys).encoded))
            stored.append(run(model, inputs, keys))
            trace_ids.append(prefill.trace.trace_id)
        # The last tick's keys over other pixels: every frame comes from the store, now stale.
        other_pixels, _ = stream_tick(sample_inputs, TICKS + len(sample_inputs.image_grid_thw))
        stale = run(model, other_pixels, ticks[-1][1])
        whole = [run(model, inputs, None) for inputs, _ in ticks]
        fresh = run(model, other_pixels, None)

    assert encoded == [len(sample_inputs.image_grid_thw)] + [len(CAMERA_FRAME_COUNTS)] * (TICKS - 1)
    assert trace_ids[2] is not None and trace_ids[3] == trace_ids[2], "the steady tick does not replay its trace"
    for tick, (a, b) in enumerate(zip(whole, stored)):
        logger.info(
            f"tick {tick}: {encoded[tick]} frames encoded; "
            f"prefill logits PCC {pcc(a.cot_logits, b.cot_logits) * 100:.4f} %, "
            f"actions PCC {pcc(a.prediction.actions, b.prediction.actions) * 100:.4f} %"
        )
        assert_quality(a.cot_logits, b.cot_logits, pcc=FRAME_STORE_PCC)
        assert_quality(a.prediction.actions, b.prediction.actions, pcc=FRAME_STORE_PCC)
    stale_pcc = pcc(fresh.cot_logits, stale.cot_logits), pcc(fresh.prediction.actions, stale.prediction.actions)
    logger.info(f"stale store: prefill logits PCC {stale_pcc[0] * 100:.4f} %, actions PCC {stale_pcc[1] * 100:.4f} %")
    assert min(stale_pcc) < STALE_STORE_PCC, "a stale store leaves the outputs unchanged"
