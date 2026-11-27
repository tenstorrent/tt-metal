# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Profile sparse MoE post-combine reduce on Galaxy."""


import pytest
import torch
from tracy import signpost

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_moe import _setup
from models.demos.qwen38_flash_next.tt.run_config import RunConfig

WARMUP_CALLS = 2
PROFILED_CALLS = 3


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [1024, 2048, 4096])
def test_profile_post_combine_reduce(mesh_device, tokens):
    torch.manual_seed(42)

    config = RunConfig.from_env()
    mode = int(config.batch_post_combine)

    _, _, moe, _, x_tt = _setup(
        mesh_device,
        512,
        tokens,
        sparse_prefill=True,
        batch_post_combine=config.batch_post_combine,
    )

    assert moe.uses_sparse_experts(tokens)
    assert moe.cfg.batch_post_combine is config.batch_post_combine

    print(
        f"Post-combine reduce PROFILE mode={mode} " f"tokens={tokens} experts=512 " f"mesh={mesh_device.shape}",
        flush=True,
    )

    for _ in range(WARMUP_CALLS):
        output = moe.forward(x_tt)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(output)

    ttnn.synchronize_device(mesh_device)

    signpost("PROFILE_START")

    for _ in range(PROFILED_CALLS):
        output = moe.forward(x_tt)
        ttnn.deallocate(output)

    ttnn.synchronize_device(mesh_device)

    signpost("PROFILE_END")

    print("Post-combine reduce PROFILE COMPLETE", flush=True)
