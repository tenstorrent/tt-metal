# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: EP8 MoE on an 8-chip ring (the SP8xTP1 + EP8 stage layout).

Risk check for the M4 prefill plan: DSA/M3 dispatch runs along ONE mesh axis (the SP axis),
with activations replicated across the other. So pure SP8 on a 4x2 block cannot reach the other
column's experts. This runs the stage as an (8,1) ring instead: a LoudBox opened 8x1, or a
Galaxy column with its torus-Y wrap. It uses M4's MoE geometry (hidden 7168, expert width 5120,
384 experts, top-4, swigluoai routed and shared experts) through DeepSeek's TtMoe PCC harness.

Not covered here (the M4 layer test covers them): M4's own router normalization (sigmoid + bias,
x2.0) and the M4 synthetic weights. The gate runs on host (HOST_ALL), because the device grouped
gate takes its grouping from the variant config.
"""

import pytest

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import ACTIVATION_SILU
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.deepseek_v3_d_p.tests.pcc.test_ttnn_moe import run_model
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

M4_EMB, M4_EXPERT_WIDTH, M4_EXPERTS, M4_TOPK = 7168, 5120, 384, 4


@pytest.mark.parametrize("seq_len_per_chip", [256, 1024], ids=["sp256", "sp1024"])
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            2 if is_blackhole() else 1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_m4_moe_ep8_ring(variant, config_only, mesh_device, device_params, num_links, seq_len_per_chip, request):
    run_model(
        variant,
        config_only,
        mesh_device,
        device_params,
        seq_len_per_chip,
        M4_EMB,
        M4_EXPERT_WIDTH,
        M4_EXPERTS,
        M4_TOPK,
        8,  # dispatch buffer capacity factor
        True,  # PCC check
        num_links,
        per_axis_topology(device_params["fabric_config"]),
        GateComputeMode.HOST_ALL,
        request,
        shared_hidden_dim=M4_EXPERT_WIDTH,
        routed_activation=ttnn.RoutedExpertActivation.SwiGluOai,
        # TtSharedExpert has no swiglu_oai (plain SiLU needs no extra params); the risk under test is routed dispatch/combine on the ring.
        shared_activation=ACTIVATION_SILU,
        skip_upstream_reference=True,
        dispatch_fwd_vc_pages=64,
        combine_fwd_vc_pages=64,
    )
