# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""per_core_routed_expert_moe (each core runs whole experts), single chip, against a torch reference.

Routings: top-k of the global experts per token with Zipf-skewed expert popularity, so some local experts are hot,
some get a few rows and some none. Each case checks every routed row (PCC and RMSE / std against fp32 torch on the
same bf16 inputs) and that rows outside the routed regions are left as they were (a pre-filled output).
"""

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

SINGLE_CHIP = [pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip")]
PCC_BAR = 0.9999
RMSE_BAR = 0.01
FILL = 7.0  # output rows no expert writes keep this value


def act_ref(gate, up, activation):
    if activation == ttnn.RoutedExpertActivation.SwiGluOai:
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        return (up + 1.0) * gate * torch.sigmoid(1.702 * gate)
    return F.silu(gate) * up


def zipf_routing(tokens, global_experts, top_k, s, gen):
    """[tokens, top_k] expert ids: top-k by Gumbel-perturbed log-popularity, popularity of rank r ~ (r + 1)^-s."""
    logp = -s * torch.log(torch.randperm(global_experts, generator=gen).float() + 1.0)
    u = torch.rand(tokens, global_experts, generator=gen).clamp_min(1e-9)
    return (logp - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices


def uint32_row(mesh_device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int64).to(torch.int32).reshape(1, -1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def run_case(
    mesh_device,
    *,
    experts,
    d,
    hidden,
    tokens,
    top_k,
    zipf,
    activation,
    indexed=True,
    dense_regions=False,
    global_stride=1,
    capacity=None,
    weight_dtype=ttnn.bfloat16,
    seed=0,
):
    """Local expert e is global expert e * global_stride. dense_regions: expert regions packed back to back in
    reverse expert order (offsets from the counts) instead of fixed capacity-sized regions. indexed False: x is the
    dispatched buffer itself (row r of x is output row r)."""
    gen = torch.Generator().manual_seed(seed)
    global_experts = experts * global_stride
    ids = zipf_routing(tokens, global_experts, top_k, zipf, gen)
    local = {e: (ids == e * global_stride).any(dim=-1).nonzero().flatten() for e in range(experts)}
    counts_local = [len(local[e]) for e in range(experts)]
    cap = capacity or max(32, max(counts_local))
    if dense_regions:
        offsets_local, row = [0] * experts, 0
        for e in reversed(range(experts)):
            offsets_local[e] = row
            row += min(counts_local[e], cap)
        out_rows = max(row, 32)
    else:
        offsets_local = [e * cap for e in range(experts)]
        out_rows = experts * cap
    counts = [0] * global_experts
    offsets = [0] * global_experts
    for e in range(experts):
        counts[e * global_stride] = counts_local[e]
        offsets[e * global_stride] = offsets_local[e]
    row_index = torch.zeros(out_rows, dtype=torch.int64)
    for e in range(experts):
        n = min(counts_local[e], cap)
        row_index[offsets_local[e] : offsets_local[e] + n] = local[e][:n]

    x = torch.randn(tokens, d, generator=gen).bfloat16()
    w_gate = (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16()
    w_up = (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16()
    w_down = (torch.randn(experts, hidden, d, generator=gen) * hidden**-0.5).bfloat16()

    def weight(t):
        return ttnn.from_torch(
            t, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    x_in = x if indexed else x[row_index]
    x_tt = ttnn.from_torch(
        x_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out_tt = ttnn.from_torch(
        torch.full((out_rows, d), FILL).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    y_tt = ttnn.experimental.deepseek_prefill.per_core_routed_expert_moe(
        x_tt,
        uint32_row(mesh_device, offsets),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, [e * global_stride for e in range(experts)]),
        weight(w_gate),
        weight(w_up),
        weight(w_down),
        cap,
        compute_kernel_config=ttnn.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
        ),
        activation=activation,
        x_row_index=uint32_row(mesh_device, row_index.tolist()) if indexed else None,
        output=out_tt,
    )
    y = ttnn.to_torch(y_tt).float().reshape(out_rows, d)

    written = torch.zeros(out_rows, dtype=torch.bool)
    got, want = [], []
    for e in range(experts):
        n = min(counts_local[e], cap)
        if n == 0:
            continue
        rows = slice(offsets_local[e], offsets_local[e] + n)
        written[rows] = True
        xe = x[local[e][:n]].float()
        ref = act_ref(xe @ w_gate[e].float(), xe @ w_up[e].float(), activation) @ w_down[e].float()
        got.append(y[rows])
        want.append(ref)
    got, want = torch.cat(got).flatten(), torch.cat(want).flatten()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    rmse = ((got - want).pow(2).mean().sqrt() / want.std()).item()
    untouched = bool((y[~written] == FILL).all())
    logger.info(
        f"experts {experts} d {d} hidden {hidden} tokens {tokens} top-{top_k}: counts {counts_local} -> "
        f"PCC {pcc:.6f}, RMSE/std {rmse:.4%}, unrouted rows untouched {untouched}"
    )
    return pcc, rmse, untouched


CASES = {
    # name: (experts, d, hidden, tokens, top_k, zipf, extra)
    "uneven_empty": (8, 256, 512, 200, 2, 2.0, {}),  # hot experts, several empty
    "single_expert": (1, 128, 256, 64, 1, 0.0, {}),
    "small_rows": (4, 128, 256, 5, 1, 0.0, {}),  # fewer rows than experts
    "odd_tiles": (6, 96, 192, 300, 2, 1.0, {}),  # d / 32 odd, hidden / 32 not a multiple of 4
    "top1_dense_regions": (12, 256, 384, 700, 1, 1.2, {"dense_regions": True, "global_stride": 3}),
    "dispatched_buffer": (8, 256, 512, 400, 3, 1.2, {"indexed": False}),
    "capacity_clip": (4, 128, 256, 600, 2, 1.5, {"capacity": 160}),  # counts above the capacity are clipped
    "large_rows": (96, 256, 1280, 8192, 6, 1.2, {"global_stride": 2}),  # many small experts
}


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize(
    "activation",
    [ttnn.RoutedExpertActivation.SwiGluOai, ttnn.RoutedExpertActivation.Silu],
    ids=["swiglu_oai", "silu"],
)
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert(mesh_device, device_params, case, activation):
    experts, d, hidden, tokens, top_k, zipf, extra = CASES[case]
    pcc, rmse, untouched = run_case(
        mesh_device,
        experts=experts,
        d=d,
        hidden=hidden,
        tokens=tokens,
        top_k=top_k,
        zipf=zipf,
        activation=activation,
        **extra,
    )
    assert untouched, "rows outside the routed regions were written"
    assert pcc >= PCC_BAR, f"PCC {pcc} < {PCC_BAR}"
    assert rmse <= RMSE_BAR, f"RMSE / std {rmse} > {RMSE_BAR}"


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_program_cache(mesh_device, device_params):
    """Two routings through one cached program: the second call reads its own counts and rows."""
    entries = []
    for seed in (1, 2):
        pcc, rmse, untouched = run_case(
            mesh_device,
            experts=8,
            d=256,
            hidden=512,
            tokens=300,
            top_k=2,
            zipf=1.2,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            capacity=256,
            seed=seed,
        )
        assert untouched and pcc >= PCC_BAR and rmse <= RMSE_BAR, (seed, pcc, rmse, untouched)
        entries.append(mesh_device.num_program_cache_entries())
    assert entries[1] == entries[0], f"the second routing built new programs: {entries}"
