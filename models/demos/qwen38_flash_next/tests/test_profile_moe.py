# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import patch

"""Device profile of the Flash-Next MoE on Galaxy (8, 4) at Flash-Next dims, random weights, with the shared expert
composed (three linears) or fused (one linear over [gate | up | scale | 0], DRAM-sharded at decode; Task 65.2).

Case ids: shared-expert (only the shared expert, Qwen38MoE._shared_partial) or full-moe (the whole block, forward);
separate-matmuls (gate / up / scale as three linears) or fused-matmul (one linear over the fused weight);
decode1 / decode32 (N tokens per row), slot32 (the one-user-per-chip decode of 32 users: 4 tokens per row) or
prefill128; standard-router (BF16 ttnn.topk) or multicore-router (multicore TopK16, topk_large_indices);
default-configs or decode-configs (QWEN38_DECODE_MATMUL_CONFIGS: tt/matmul_configs.py for the decode matmuls).
2 warm-up calls, then 3 profiled calls between the PROFILE_START / PROFILE_END signposts. Run each case in its own
process (Tracy post-processing fails on mixed runs); the tracy wrapper drops the quotes, so -k takes one word, a
piece of the case id, then summarize with perf/analyze_profile_moe.py, passing PROFILED_CALLS as --calls:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_moe.py -k shared-expert-fused-matmul-decode32-default-configs
    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_moe.py -k full-moe-fused-matmul-slot32-multicore-router
    python models/demos/qwen38_flash_next/perf/analyze_profile_moe.py --calls 3 generated/profiler/reports/<run>

test_profile_sparse_moe profiles the whole block through the sparse prefill experts (fabric-2D dispatch / combine)
at 512 / 1024 / 2048 tokens per row, with the sparse threshold lowered so every case takes the sparse path (Task 93:
the fixed cost of the per-expert programs); the analyzer then also sums the expert programs' kernel time and the
gaps before them:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_moe.py -k sparse-prefill1024
"""
import pytest
import torch
from tracy import signpost

import models.demos.qwen38_flash_next.tt.moe as moe_module
import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE
from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_router_config

# One user per chip: a mesh row's users side by side, one decode token each.
SLOT_DECODE_TOKENS_PER_ROW = GALAXY_MESH[1]
WARMUP_CALLS = 2
PROFILED_CALLS = 3


def _profile(mesh_device, call):
    for _ in range(WARMUP_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(mesh_device)
    # Drain the device profiler's DRAM buffers between calls: a call with many zones per core (the sparse experts'
    # 16 programs) fills them within a few calls, and the profiler then drops the profiled calls' markers.
    ttnn.ReadDeviceProfiler(mesh_device)
    signpost("PROFILE_START")
    for _ in range(PROFILED_CALLS):
        ttnn.deallocate(call())
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
    signpost("PROFILE_END")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "multicore_router", [pytest.param(False, id="standard-router"), pytest.param(True, id="multicore-router")]
)
@pytest.mark.parametrize(
    "decode_matmul_configs", [pytest.param(False, id="default-configs"), pytest.param(True, id="decode-configs")]
)
@pytest.mark.parametrize(
    "tokens",
    [1, SLOT_DECODE_TOKENS_PER_ROW, 32, 128],
    ids=["decode1", "slot32", "decode32", "prefill128"],
)
@pytest.mark.parametrize(
    "fused_shared_expert", [pytest.param(False, id="separate-matmuls"), pytest.param(True, id="fused-matmul")]
)
@pytest.mark.parametrize("target", [pytest.param("shared", id="shared-expert"), pytest.param("moe", id="full-moe")])
def test_profile_moe(mesh_device, target, fused_shared_expert, decode_matmul_configs, tokens, multicore_router):
    if target == "shared" and multicore_router:
        pytest.skip("the shared expert does not route: the standard-router case profiles it")
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    hf_moe = ref.moe(cfg)
    moe = Qwen38MoE(
        mesh_device,
        MoEConfig(
            hidden=cfg.hidden_size,
            n_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            inter=cfg.moe_intermediate_size,
            shared_inter=cfg.shared_expert_intermediate_size,
            norm_topk_prob=cfg.norm_topk_prob,
            multicore_router=multicore_router,
            fused_shared_expert=fused_shared_expert,
            fused_routed_swiglu=os.getenv("TT_QWEN38_FUSED_ROUTED_SWIGLU", "0") == "1",
            fused_routed_swiglu_min_m=int(os.getenv("TT_QWEN38_FUSED_ROUTED_SWIGLU_MIN_M", "256")),
            decode_matmul_configs=decode_matmul_configs,
        ),
        ref.state_dict(hf_moe),
    )
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens, cfg.hidden_size).to(torch.bfloat16))
    call = moe._shared_partial if target == "shared" else moe.forward
    if target == "moe":
        observed = []
        original_selector = moe_module._use_fused_routed_swiglu

        def observed_selector(enabled, m, threshold):
            selected = original_selector(enabled, m, threshold)
            observed.append((enabled, m, threshold, selected))
            return selected

        with patch.object(
            moe_module,
            "_use_fused_routed_swiglu",
            side_effect=observed_selector,
        ):
            _profile(mesh_device, lambda: call(x))

        assert observed, "No routed SwiGLU execution was observed"

        for enabled, m, threshold, selected in observed:
            assert selected == (enabled and m >= threshold)

        print(
            f"Routed SwiGLU selections: {observed}",
            flush=True,
        )
    else:
        _profile(mesh_device, lambda: call(x))


# Below the sparse threshold (SPARSE_MIN_TOKENS_PER_ROW), so the 512-token case takes the sparse path too.
SPARSE_PROFILE_MIN_TOKENS = 512


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize(
    "tokens", [512, 1024, 2048], ids=["sparse-prefill512", "sparse-prefill1024", "sparse-prefill2048"]
)
def test_profile_sparse_moe(mesh_device, tokens):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    hf_moe = ref.moe(cfg)
    moe = Qwen38MoE(
        mesh_device,
        MoEConfig(
            hidden=cfg.hidden_size,
            n_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            inter=cfg.moe_intermediate_size,
            shared_inter=cfg.shared_expert_intermediate_size,
            norm_topk_prob=cfg.norm_topk_prob,
            sparse_prefill=True,
            sparse_fabric2d=True,
            sparse_min_tokens=SPARSE_PROFILE_MIN_TOKENS,
        ),
        ref.state_dict(hf_moe),
    )
    assert moe.uses_sparse_experts(tokens), f"{tokens} tokens per row would not take the sparse path"
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens, cfg.hidden_size).to(torch.bfloat16))
    _profile(mesh_device, lambda: moe.forward(x))
