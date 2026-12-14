# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Run with TT_DGEN_ROOT set to a tt-d-gen checkout containing the local receiver."""

import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.prefill_pair import CHUNK, pair
from models.demos.deepseek_v3_d_p.tests.glm54.stack_floor import FREE_TOKEN_SEED
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=2 * GLM54Adapter.l1_small_size
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
        )
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_prefill_decode(mesh_device, device_params, monkeypatch):
    if not os.environ.get("TT_DGEN_ROOT"):
        pytest.skip("local tt-d-gen receiver required")
    monkeypatch.syspath_prepend(str(Path(os.environ["TT_DGEN_ROOT"]) / "tools"))
    from prefill_decode.service import PrefillDecode

    end = int(os.environ.get("GLM54_END", CHUNK))
    steps = int(os.environ.get("GLM54_STEPS", 2))
    capacity = ((end + steps - 1) // CHUNK + 2) * CHUNK
    a, b = pair(mesh_device, device_params, capacity, os.environ.get("GLM54_FORMAT", "bf16"))
    config = a.config
    tokens = torch.randint(
        0, config.vocab_size, (end + 1,), generator=torch.Generator().manual_seed(FREE_TOKEN_SEED)
    ).tolist()
    assert 1 <= steps <= CHUNK and end + CHUNK + (steps - 1) // 32 * 32 <= a.capacity
    baseline = None
    for compact in (False, True):
        # A and B use fresh, disjoint slots for each trial.
        src = int(compact)
        service = PrefillDecode(a, b, src_slot=src, dst_slot=1 - src)
        service.prefill(tokens[:end])
        print("prefix", end, service.acks, flush=True)
        service.migrate(compact=compact)
        print("landed", service.metrics, flush=True)
        continuation = [tokens[end]]
        for i in range(steps):
            got = service.step(continuation[-1])
            offset = i // 32 * 32
            ref = a.forward(src, end + offset, continuation[offset:], None)
            assert torch.isfinite(got[0]).all() and torch.isfinite(got[1]).all()
            torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
            torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)
            assert got[2] == ref[2]
            continuation.append(got[2])
        if baseline is not None:
            assert continuation == baseline
        baseline = continuation
        print(
            "GLM_RESULT",
            json.dumps(
                dict(
                    compact=compact,
                    end=end,
                    format=config.loop_window_format,
                    tokens=continuation,
                    metrics=service.metrics,
                    acks=service.acks,
                    forwards=service.forwards,
                )
            ),
            flush=True,
        )
