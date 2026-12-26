# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.tt_dit.experimental.pipelines.pipeline_wan_lora import _has_lora_keys, fuse_lora_state_dict


@pytest.mark.parametrize(
    ("adapter_key", "target_key", "num_modulations"),
    [
        ("diffusion_model.blocks.0.diff_m", "blocks.0.scale_shift_table", 6),
        ("diffusion_model.head.diff_m", "scale_shift_table", 2),
    ],
)
def test_fuse_modulation_delta(adapter_key, target_key, num_modulations):
    shape = (1, num_modulations, 4)
    base = {target_key: torch.ones(shape, dtype=torch.bfloat16)}
    adapter = {adapter_key: torch.full(shape, 2.0, dtype=torch.bfloat16)}

    fused, stats = fuse_lora_state_dict(base, adapter, scale=0.25, return_stats=True)

    torch.testing.assert_close(fused[target_key], torch.full_like(base[target_key], 1.5))
    torch.testing.assert_close(base[target_key], torch.ones_like(base[target_key]))
    assert stats.applied_direct == 1
    assert _has_lora_keys(adapter)
