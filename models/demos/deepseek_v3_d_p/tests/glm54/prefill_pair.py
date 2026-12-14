# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Two synthetic GLM workers for the local DGen handoff experiment."""

import os

import torch

from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_loop_device import CHUNK, _build
from models.demos.deepseek_v3_d_p.tests.glm54_weights import (
    Glm54Weights,
    glm54_reduced_config,
    glm54_tier1_weights,
    tier1_provenance,
)
from models.demos.deepseek_v3_d_p.tt.glm54.prefill_decode import Worker
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import window_kv_format
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches


def pair(mesh_device, device_params, capacity, cache_format):
    if capacity < 2 * CHUNK or capacity % CHUNK:
        raise ValueError("reserve whole chunks for the prefix and a padded continuation")
    config = glm54_reduced_config(capacity)
    config.loop_window_format = cache_format
    if cache := os.environ.get("GLM54_TEST_WEIGHTS"):
        weights = Glm54Weights(*torch.load(cache, mmap=True, map_location="cpu", weights_only=True))
        assert weights.provenance == tier1_provenance()
    else:
        weights = glm54_tier1_weights(config)
    # The reduced random checkpoint has no tail. Tie its embedding and use unit RMSNorm gain.
    head = weights.state_dict["embed_weight"]

    def tail(row):
        normalized = torch.nn.functional.rms_norm(row.float(), (row.numel(),), eps=config.rms_norm_eps)
        return torch.mv(head, normalized.bfloat16()).float()

    def worker():
        model, kv, keys = _build(
            mesh_device,
            device_params,
            2,
            config,
            weights,
            max_seq=capacity,
            slots=2,
            cache_format=window_kv_format(config),
        )
        return Worker(
            model,
            MlaKvCaches(kvpe=kv, index=keys),
            config,
            slots=2,
            capacity=capacity,
            tail=tail,
            weights_id=weights.provenance,
        )

    return worker(), worker()
