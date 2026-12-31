# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint inputs for the flat expert's single-chip address and pinning checks."""

import os

import pytest
import torch

from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import CheckpointExperts
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert.test_flat_routed_expert import (
    cases,
    check_flat_experts,
)


def pin_boundary_inputs(down_projection_k_split):
    # Alternate the first and last real experts. Cross the four-sub-block pin threshold,
    # change which expert is hot and check that an idle call drains all partial sums.
    gids = [*range(31), 511]
    g = torch.Generator().manual_seed(522)
    schedules = [(33, 117), (129, 1), (384, 1), (385, 1), (31, 2257)]
    if down_projection_k_split > 1:
        schedules.extend([(1000, 384, 1, 3, 33, 97), (1000, 385, 1, 3, 33, 97), (545, 1000, *([4] * 13), 3)])
    for first, last, *others in [*schedules, (0, 0), (2560, 0), (1, 1)]:
        # The hot expert occupies the last weight slot but reads the second region.
        counts = [first, last, *others] + [0] * (len(gids) - 2 - len(others))
        x, c, r, _, spans = cases.dispatch_input(1536, 512, [0, 511, *range(1, 31)], counts, g, rows=2560)
        offset, n = spans[1]
        x[offset : offset + n] *= 32
        yield x, c, r, gids, [spans[0], *spans[2:], spans[1]]


@pytest.mark.skipif(not os.getenv("M5_CHECKPOINT"), reason="requires native Flash weights")
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize("down_projection_k_split", [1, 8], ids=["columns", "k_split8"])
def test_mistral_5_flash_expert_weights(device, request, down_projection_k_split):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[5])
    request.addfinalizer(ref.ckpt.close)
    experts = CheckpointExperts(ref.w[5]["experts"], ref.w[5]["routed_expert_down_proj.weight"])
    weights = [tuple(experts.weight(e, k).T.contiguous() for k in ("w1", "w2")) for e in (0, 511)]
    layout = check_flat_experts(
        device,
        request,
        2560,
        weights,
        list(pin_boundary_inputs(down_projection_k_split)),
        act="relu2_softcap",
        down_projection_k_split=down_projection_k_split,
        saturate=31,
    )
    assert layout["nongated"] and layout["gate_up_pairs_per_core"] == 4
    assert layout["down_projection_k_split"] == down_projection_k_split
    if down_projection_k_split > 1:
        assert layout["pin_chunk_sub_blocks"] == 1 and layout["down_weights_per_load"]
        assert layout["row_tiles_per_sub_block"] == 4
