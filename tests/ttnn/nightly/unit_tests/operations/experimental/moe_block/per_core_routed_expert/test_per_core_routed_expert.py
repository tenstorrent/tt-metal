# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""per_core_routed_expert_moe on one chip against a torch reference, with Zipf-skewed expert popularity."""

import os

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")

SINGLE_CHIP = [pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip")]
PCC_BAR = 0.9999
RMSE_BAR = 0.01
# the other activations' hidden values are unbounded (or less bounded), so their bf16 rounding costs a little more
RMSE_BAR_OTHER = 0.0125
ACT = ttnn.RoutedExpertActivation
ACTIVATIONS = {"swiglu_oai": ACT.SwiGluOai, "silu": ACT.Silu, "situ": ACT.SituGlu, "clamped_silu": ACT.ClampedSiluGlu}


def ci_subset(params, keep):
    """params, or on CI (a shared job with a tight time budget) only those whose value or id is in keep."""
    if os.environ.get("CI") != "true":
        return params
    return [p for p in params if (p.id if hasattr(p, "marks") else p) in keep]


def act_ref(gate, up, activation):
    """RoutedExpertActivation's activations with their constants."""
    if activation == ACT.SwiGluOai:
        gate = gate.clamp(max=7.0)
        return (up.clamp(min=-7.0, max=7.0) + 1.0) * gate * torch.sigmoid(1.702 * gate)
    if activation == ACT.SituGlu:
        return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * 25.0 * torch.tanh(up / 25.0)
    if activation == ACT.ClampedSiluGlu:
        return F.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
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


def packed_rows(mesh_device, x):
    """x [rows, d] -> moe_pack_rows's tensor (rows padded to a whole tile: the padding rows are never read)."""
    pad = -x.shape[0] % 32
    x = torch.cat([x, x.new_zeros(pad, x.shape[1])]) if pad else x
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    return ttnn.experimental.moe_block.moe_pack_rows(x_tt)


def expert_weights(mesh_device, w_gate, w_up, w_down, dtype=ttnn.bfloat16, block=None):
    """gate / up [E, d, H] blocked to [E, H / B, d, B], down [E, H, d]: the op's TILE weights."""
    experts, d, hidden = w_gate.shape
    block = block or (128 if hidden % 128 == 0 else 64)

    def dev(t):
        return ttnn.from_torch(
            t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def blocked(t):
        return dev(t.reshape(experts, d, hidden // block, block).permute(0, 2, 1, 3).contiguous())

    return blocked(w_gate), blocked(w_up), dev(w_down)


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
    dense_regions=False,
    global_stride=1,
    capacity=None,
    weight_dtype=ttnn.bfloat16,
    block=None,
    x_scale=1.0,
    seed=0,
    l1_budget=0,
    approx_activation=False,
):
    """Local expert e is global expert e * global_stride. dense_regions: expert regions packed back to back in
    reverse expert order (offsets from the counts) instead of fixed capacity-sized regions. block: the gate / up block
    (default 128, or 64 where 128 does not divide the hidden size). x_scale: the std of x, and so of the gate / up
    pre-activations."""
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

    x = (torch.randn(tokens, d, generator=gen) * x_scale).bfloat16()
    w_gate = (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16()
    w_up = (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16()
    w_down = (torch.randn(experts, hidden, d, generator=gen) * hidden**-0.5).bfloat16()

    y_tt = ttnn.experimental.moe_block.per_core_routed_expert_moe(
        packed_rows(mesh_device, x),
        uint32_row(mesh_device, offsets),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, [e * global_stride for e in range(experts)]),
        *expert_weights(mesh_device, w_gate, w_up, w_down, weight_dtype, block),
        cap,
        x_row_index=uint32_row(mesh_device, row_index.tolist()),
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
        ),
        activation=activation,
        l1_budget=l1_budget,
        approx_activation=approx_activation,
    )
    y = ttnn.to_torch(y_tt).float().reshape(out_rows, d)

    got, want = [], []
    for e in range(experts):
        n = min(counts_local[e], cap)
        if n == 0:
            continue
        xe = x[local[e][:n]].float()
        ref = act_ref(xe @ w_gate[e].float(), xe @ w_up[e].float(), activation) @ w_down[e].float()
        got.append(y[offsets_local[e] : offsets_local[e] + n])
        want.append(ref)
    got, want = torch.cat(got).flatten(), torch.cat(want).flatten()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    rmse = ((got - want).pow(2).mean().sqrt() / want.std()).item()
    logger.info(
        f"experts {experts} d {d} hidden {hidden} tokens {tokens} top-{top_k}: counts {counts_local} -> "
        f"PCC {pcc:.6f}, RMSE/std {rmse:.4%}"
    )
    return pcc, rmse


CASES = {
    # name: (experts, d, hidden, tokens, top_k, zipf, extra)
    "uneven_empty": (8, 256, 512, 200, 2, 2.0, {}),  # hot experts, several empty
    "single_expert": (1, 128, 256, 64, 1, 0.0, {}),
    "small_rows": (4, 128, 256, 5, 1, 0.0, {}),  # fewer rows than experts
    "odd_blocks": (6, 64, 192, 300, 2, 1.0, {}),  # 2-tile blocks, an odd number of them
    "top1_dense_regions": (12, 256, 384, 700, 1, 1.2, {"dense_regions": True, "global_stride": 3}),
    "capacity_clip": (4, 128, 256, 600, 2, 1.5, {"capacity": 160}),  # counts above the capacity are clipped
    "large_rows": (96, 256, 1280, 8192, 6, 1.2, {"global_stride": 2}),  # many small experts
    "clamps": (4, 128, 256, 200, 1, 0.0, {"x_scale": 6.0}),  # SwiGLU-OAI: ~12 % of gate > 7, ~24 % of |up| > 7
}
# every case with SwiGLU-OAI (its own replayed routine), the other activations (expert_activation.hpp) on two
PARAMS = [pytest.param(case, ACT.SwiGluOai, id=f"{case}-swiglu_oai") for case in CASES] + [
    pytest.param(case, act, id=f"{case}-{name}")
    for case in ("uneven_empty", "odd_blocks")
    for name, act in ACTIVATIONS.items()
    if act != ACT.SwiGluOai
]


@pytest.mark.parametrize(
    "case, activation", ci_subset(PARAMS, {"uneven_empty-swiglu_oai", "odd_blocks-silu", "clamps-swiglu_oai"})
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert(mesh_device, device_params, case, activation):
    experts, d, hidden, tokens, top_k, zipf, extra = CASES[case]
    pcc, rmse = run_case(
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
    assert pcc >= PCC_BAR, f"PCC {pcc} < {PCC_BAR}"
    bar = RMSE_BAR if activation == ACT.SwiGluOai else RMSE_BAR_OTHER
    assert rmse <= bar, f"RMSE / std {rmse} > {bar}"


@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_program_cache(mesh_device, device_params):
    entries = []
    for seed in (1, 2):
        pcc, rmse = run_case(
            mesh_device,
            experts=8,
            d=256,
            hidden=512,
            tokens=300,
            top_k=2,
            zipf=1.2,
            activation=ACT.SwiGluOai,
            capacity=256,
            seed=seed,
        )
        assert pcc >= PCC_BAR and rmse <= RMSE_BAR, (seed, pcc, rmse)
        entries.append(mesh_device.num_program_cache_entries())
    assert entries[1] == entries[0], f"the second routing built new programs: {entries}"


@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_l1_tensor_alive(mesh_device, device_params, weight_dtype):
    """With an L1 tensor alive across the call the caller passes a smaller l1_budget (the free L1 below it): the
    program's circular buffers fit; after the tensor is freed the default (pinned) budget."""
    bars = (PCC_BAR, RMSE_BAR) if weight_dtype == ttnn.bfloat16 else (0.999, 0.05)
    case = dict(experts=96, d=256, hidden=1280, tokens=4096, top_k=6, zipf=1.2, global_stride=2)
    act = ACT.SwiGluOai
    # about 600 KB per L1 bank, at the top of L1
    tiles = 300 * mesh_device.compute_with_storage_grid_size().x * mesh_device.compute_with_storage_grid_size().y
    held = ttnn.empty([1, 1, 32, 32 * tiles], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.L1_MEMORY_CONFIG)
    budget = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    for _ in range(2):
        pcc, rmse = run_case(mesh_device, activation=act, weight_dtype=weight_dtype, l1_budget=budget, **case)
        assert pcc >= bars[0] and rmse <= bars[1], (pcc, rmse)
    ttnn.deallocate(held)
    pcc, rmse = run_case(mesh_device, activation=act, weight_dtype=weight_dtype, **case)
    assert pcc >= bars[0] and rmse <= bars[1], (pcc, rmse)


@pytest.mark.parametrize("d", ci_subset([64, 256, 1024], {256}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_pack_rows(mesh_device, device_params, d):
    x = torch.randn(2, 3, 96, d, generator=torch.Generator().manual_seed(2)).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    packed = ttnn.experimental.moe_block.moe_pack_rows(x_tt)
    assert list(packed.shape) == [2, 3, 96 * d // 32, 32], packed.shape
    # a TILE -> host conversion reorders each page's 1024 values from faces to rows: undo it per page
    pages = ttnn.to_torch(packed).reshape(-1, 32, 32)
    faces = pages.reshape(-1, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(-1, 1024)
    assert torch.equal(faces.reshape(x.shape), x)


@pytest.mark.parametrize(
    "shape, split", ci_subset([((1, 3, 96, 256), 1), ((1, 3, 96, 256), 2), ((5, 64, 128), 3)], {((1, 3, 96, 256), 2)})
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_pack_rows_split(mesh_device, device_params, shape, split):
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(3)).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    want = ttnn.to_torch(ttnn.experimental.moe_block.moe_pack_rows(x_tt))
    first, rest = ttnn.experimental.moe_block.moe_pack_rows_split(x_tt, split)
    assert first.shape[-3] == split and rest.shape[-3] == shape[-3] - split
    assert torch.equal(ttnn.to_torch(first), want[..., :split, :, :])
    assert torch.equal(ttnn.to_torch(rest), want[..., split:, :, :])


@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_tail(mesh_device, device_params):
    """x in two parts (moe_pack_rows_split of [2, 160, d] heads, dispatched_buffer_tail) gives x in one part's output."""
    gen = torch.Generator().manual_seed(6)
    experts, d, hidden, tokens, cap = 8, 256, 512, 320, 320
    ids = zipf_routing(tokens, experts, 2, 1.0, gen)
    counts = [int((ids == e).any(dim=-1).sum()) for e in range(experts)]
    row_index = torch.zeros(experts * cap, dtype=torch.int64)
    for e in range(experts):
        tok = (ids == e).any(dim=-1).nonzero().flatten()
        row_index[e * cap : e * cap + len(tok)] = tok
    x = torch.randn(tokens, d, generator=gen).bfloat16()
    w = [
        (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16(),
        (torch.randn(experts, d, hidden, generator=gen) * d**-0.5).bfloat16(),
        (torch.randn(experts, hidden, d, generator=gen) * hidden**-0.5).bfloat16(),
    ]
    rest = (
        uint32_row(mesh_device, [e * cap for e in range(experts)]),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, list(range(experts))),
        *expert_weights(mesh_device, *w),
        cap,
    )
    kw = dict(activation=ACT.SwiGluOai, x_row_index=uint32_row(mesh_device, row_index.tolist()))
    whole = ttnn.experimental.moe_block.per_core_routed_expert_moe(packed_rows(mesh_device, x), *rest, **kw)
    x_tt = ttnn.from_torch(
        x.reshape(2, tokens // 2, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device
    )
    first, second = ttnn.experimental.moe_block.moe_pack_rows_split(x_tt, 1)
    split = ttnn.experimental.moe_block.per_core_routed_expert_moe(first, *rest, **kw, dispatched_buffer_tail=second)
    valid = torch.zeros(experts * cap, dtype=torch.bool)
    for e in range(experts):
        valid[e * cap : e * cap + counts[e]] = True
    assert torch.equal(ttnn.to_torch(whole)[valid], ttnn.to_torch(split)[valid])


@pytest.mark.parametrize("case", ci_subset(list(CASES), {"uneven_empty", "clamps"}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_approx(mesh_device, device_params, case):
    """SwiGLU-OAI with approx_activation (the reciprocal without its Newton step), against the same reference."""
    experts, d, hidden, tokens, top_k, zipf, extra = CASES[case]
    kw = dict(experts=experts, d=d, hidden=hidden, tokens=tokens, top_k=top_k, zipf=zipf, activation=ACT.SwiGluOai)
    exact = run_case(mesh_device, **kw, **extra)
    approx = run_case(mesh_device, **kw, **extra, approx_activation=True)
    logger.info(f"{case}: exact PCC {exact[0]:.6f} RMSE/std {exact[1]:.4%}; approx PCC {approx[0]:.6f} RMSE/std {approx[1]:.4%}")
    assert approx[0] >= PCC_BAR, f"PCC {approx[0]} < {PCC_BAR}"
    assert approx[1] <= 2 * RMSE_BAR, f"RMSE / std {approx[1]} > {2 * RMSE_BAR}"
