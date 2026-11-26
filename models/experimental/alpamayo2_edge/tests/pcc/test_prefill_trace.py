# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The traced prefill across prompts, against the reference.

After a compiling prefill, a prompt captures the prefill trace and a prompt of the same shape
replays it on its own inputs. A longer instruction pushes the next prompt into more prefill rows:
it gets new inputs and runs op by op, and the decode step after it, whose trace the new inputs
released, captures again. That prompt's last chunk is not a whole SDPA key chunk.
"""

import pytest
import torch

from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.tests.common import (
    is_most_likely,
    NAV_TEXT,
    assert_pcc,
    driving_prompt,
    prompt_config,
    reference_model,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tests.text_common import LOGITS_PCC
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import SDPA_PREFILL_K_CHUNK, prefill_chunk_spans
from models.experimental.alpamayo2_edge.tt.traced_prefill import prompt_shape

LONG_NAV_TEXT = (
    "In 200 meters, keep right at the fork to stay on the main road, then merge onto the highway "
    "toward the city center. Stay in the second lane from the left for about two kilometers, watch for "
    "slow traffic near the construction zone, and take the exit after the bridge toward the airport. "
    "At the end of the ramp, turn left at the traffic light and continue for 500 meters to the destination."
)


def top_token(logits: torch.Tensor) -> int:
    return int(mask_logits(logits, prompt_config()).argmax())


@torch.no_grad()
# The float32 reference on the host takes most of it at full depth.
@pytest.mark.timeout(900)
# Headroom for the prefill's and the decode step's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 256 << 20}], indirect=True)
def test_prefill_trace(device):
    """Each prompt's first logits and the next token's at ``LOGITS_PCC``, through the path its shape takes."""
    prompts = {
        "capture": driving_prompt(NAV_TEXT, 0),
        "replay": driving_prompt("Turn left at the next intersection.", 1),
        "new shape": driving_prompt(LONG_NAV_TEXT, 0),
    }
    shapes = {path: prompt_shape(prompt) for path, prompt in prompts.items()}
    assert shapes["capture"] == shapes["replay"] != shapes["new shape"], shapes
    _, last_rows = prefill_chunk_spans(shapes["new shape"][0])[-1]
    assert last_rows % SDPA_PREFILL_K_CHUNK, f"the new shape's last chunk of {last_rows} rows is a whole key chunk"

    reference = reference_model()
    with TtVisionLanguageModel.from_checkpoint(device, vision_config(), text_config()) as tt_model:
        prefill = tt_model.prefill_step
        tt_model.prefill(driving_prompt(NAV_TEXT, 2))
        for path, prompt in prompts.items():
            inputs = prefill.inputs
            trace_id = prefill.trace.trace_id
            logits = tt_model.prefill(prompt)

            if path == "capture":
                assert prefill.inputs is inputs and trace_id is None and prefill.trace.trace_id is not None
            elif path == "replay":
                assert prefill.inputs is inputs and prefill.trace.trace_id == trace_id
            else:
                assert prefill.inputs is not inputs and prefill.trace.trace_id is None

            expected = reference.prefill(prompt)
            assert_pcc(expected, logits, LOGITS_PCC)
            token = top_token(expected)
            assert top_token(logits) == token, f"{path}: token {top_token(logits)}, reference {token}"
            decoded, drawn = tt_model.decode_and_draw(token)
            assert_pcc(reference.decode(token), decoded, LOGITS_PCC)
            assert is_most_likely(decoded, drawn), f"{path}: drew {drawn}, most likely {top_token(decoded)}"
