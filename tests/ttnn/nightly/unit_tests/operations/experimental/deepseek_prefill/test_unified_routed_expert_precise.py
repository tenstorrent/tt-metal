# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""unified_routed_expert_moe's precise mode, single chip.

A compute_kernel_config with fp32_dest_acc_en=True (HiFi2 or HiFi4) runs the experts with fp32 DEST and fp32 K-loop
partials, bf16 tilized x and bf16 intermediates: the bf16-in / fp32-accumulate numerics of a reference expert. Each
case runs bf16 weights over ragged per-expert token counts (row-major x read through x_row_index, row-major bf16
output) and checks every expert's rows against an fp32 torch reference, with the default LoFi mode alongside for
comparison.
"""

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert
from tests.ttnn.utils_for_testing import comp_pcc

SINGLE_CHIP_MESH_PARAMS = [
    pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip"),
]

NUM_TOKENS = 512
COUNTS = [97, 161, 0, 32, 255]  # ragged, an empty expert, one tile exactly
MAX_TOKENS = 256


def _reference(x, w, b, activation):
    gate = F.linear(x, w["gate_proj"], b["gate_proj_bias"] if b else None)
    up = F.linear(x, w["up_proj"], b["up_proj_bias"] if b else None)
    if activation == ttnn.RoutedExpertActivation.SwiGluOai:
        gate, up = gate.clamp(max=7.0), up.clamp(min=-7.0, max=7.0)
        hidden = (up + 1.0) * gate * torch.sigmoid(1.702 * gate)
    else:
        hidden = F.silu(gate) * up
    return F.linear(hidden, w["down_proj"], b["down_proj_bias"] if b else None)


def _rm(mesh_device, t, dtype):
    return ttnn.from_torch(
        t,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        dtype=dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _uint32(mesh_device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, dtype=ttnn.uint32
    )


def _quality(expected, got):
    _, pcc = comp_pcc(expected, got)
    rel_rmse = (expected - got).pow(2).mean().sqrt().item() / expected.std().item()
    return pcc, rel_rmse


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "activation, use_bias",
    [(ttnn.RoutedExpertActivation.SwiGluOai, True), (ttnn.RoutedExpertActivation.Silu, False)],
    ids=["swiglu_oai_bias", "silu"],
)
@pytest.mark.parametrize("emb, hidden", [(1024, 512), (2048, 1408)], ids=["1024x512", "2048x1408"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_precise_mode(mesh_device, device_params, activation, use_bias, emb, hidden):
    torch.manual_seed(7)
    E = len(COUNTS)
    spare = E * MAX_TOKENS
    rows = spare + ttnn.TILE_SIZE
    weights = [
        {
            "gate_proj": (torch.randn(hidden, emb) / emb**0.5).bfloat16().float(),
            "up_proj": (torch.randn(hidden, emb) / emb**0.5).bfloat16().float(),
            "down_proj": (torch.randn(emb, hidden) / hidden**0.5).bfloat16().float(),
        }
        for _ in range(E)
    ]
    biases = (
        [
            {
                "gate_proj_bias": (torch.randn(hidden) * 0.5).bfloat16().float(),
                "up_proj_bias": (torch.randn(hidden) * 0.5).bfloat16().float(),
                "down_proj_bias": (torch.randn(emb) * 0.5).bfloat16().float(),
            }
            for _ in range(E)
        ]
        if use_bias
        else None
    )
    x = (torch.randn(NUM_TOKENS, emb) * 2.0).bfloat16()
    offsets = [e * MAX_TOKENS for e in range(E)]
    tok_of_row = torch.zeros(rows, dtype=torch.int64)
    for e, count in enumerate(COUNTS):
        tok_of_row[offsets[e] : offsets[e] + count] = torch.randperm(NUM_TOKENS)[:count]
    with torch.no_grad():
        expected = [
            _reference(x[tok_of_row[offsets[e] : offsets[e] + COUNTS[e]]].float(), weights[e], biases and biases[e], activation)
            for e in range(E)
        ]

    table = _uint32(mesh_device, list(range(E)))
    expert = TtRoutedExpert(
        mesh_device=mesh_device,
        experts_per_chip=E,
        global_expert_idx_table=table,
        emb_dim=emb,
        hidden_dim=hidden,
        max_tokens=MAX_TOKENS,
        torch_weights=weights,
        torch_biases=biases,
        weights_dtype=ttnn.bfloat16,
        activation=activation,
    )
    bias_args = (
        dict(gate_biases=expert.gate_biases, up_biases=expert.up_biases, down_biases=expert.down_biases)
        if use_bias
        else {}
    )
    x_tt = _rm(mesh_device, x, ttnn.bfloat16)
    row_index = _rm(mesh_device, tok_of_row.to(torch.int32).reshape(1, rows), ttnn.uint32)
    composer = ttnn.ConcatMeshToTensor(mesh_device, dim=0)

    def run(fidelity, fp32_dest):
        config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest,
            packer_l1_acc=True,
        )
        out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            x_tt,
            _uint32(mesh_device, offsets),
            _uint32(mesh_device, COUNTS),
            table,
            expert.gate_projs,
            expert.up_projs,
            expert.down_projs,
            max_dispatched_tokens_per_expert=MAX_TOKENS,
            compute_kernel_config=config,
            activation=activation,
            x_row_index=row_index,
            output_row_major=True,
            **bias_args,
        )
        return ttnn.to_torch(out, mesh_composer=composer)[:rows].float()

    # (fidelity, fp32 DEST, PCC bar, RMSE / std bar); LoFi with bf16 DEST is the default mode, logged for comparison
    # (Blackhole: RMSE / std 3.8-4.7 %). HiFi2's own matmul error gives 1.0 % (SwiGLU-OAI) to 1.3 % (SiLU). At HiFi4,
    # SiLU's LUT sigmoid (fast_silu_glu_sfpu.h) sets the floor: 0.51 % against SwiGLU-OAI's 0.25 %.
    silu = activation == ttnn.RoutedExpertActivation.Silu
    modes = {
        "lofi_bf16_dest": (ttnn.MathFidelity.LoFi, False, None, None),
        "hifi2_fp32_dest": (ttnn.MathFidelity.HiFi2, True, 0.9999, 0.015),
        "hifi4_fp32_dest": (ttnn.MathFidelity.HiFi4, True, 0.99998 if silu else 0.99999, 0.0075 if silu else 0.005),
    }
    for name, (fidelity, fp32_dest, pcc_bar, rmse_bar) in modes.items():
        out = run(fidelity, fp32_dest)
        for e, count in enumerate(COUNTS):
            if count == 0:
                continue
            region = out[offsets[e] : offsets[e] + count]
            assert torch.isfinite(region).all(), f"{name}, expert {e}: non-finite output"
            pcc, rel_rmse = _quality(expected[e], region)
            logger.info(f"{name} expert {e} ({count} tokens): PCC {pcc:.6f}, RMSE/std {rel_rmse:.4f}")
            if pcc_bar is not None:
                assert pcc >= pcc_bar and rel_rmse <= rmse_bar, f"{name}, expert {e}: PCC {pcc}, RMSE/std {rel_rmse}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_precise_mode_rejects_lofi(mesh_device, device_params):
    """fp32 DEST runs at HiFi2 or HiFi4 only."""
    E, emb, hidden = 1, 256, 256
    table = _uint32(mesh_device, [0])
    weights = [{k: torch.randn(*s) for k, s in (("gate_proj", (hidden, emb)), ("up_proj", (hidden, emb)), ("down_proj", (emb, hidden)))}]
    expert = TtRoutedExpert(
        mesh_device=mesh_device,
        experts_per_chip=E,
        global_expert_idx_table=table,
        emb_dim=emb,
        hidden_dim=hidden,
        max_tokens=32,
        torch_weights=weights,
        weights_dtype=ttnn.bfloat16,
        activation=ttnn.RoutedExpertActivation.Silu,
    )
    config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True
    )
    with pytest.raises(RuntimeError, match="HiFi2 or HiFi4"):
        ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            _rm(mesh_device, torch.randn(32, emb), ttnn.bfloat16),
            _uint32(mesh_device, [0]),
            _uint32(mesh_device, [32]),
            table,
            expert.gate_projs,
            expert.up_projs,
            expert.down_projs,
            max_dispatched_tokens_per_expert=32,
            compute_kernel_config=config,
            activation=ttnn.RoutedExpertActivation.Silu,
        )
