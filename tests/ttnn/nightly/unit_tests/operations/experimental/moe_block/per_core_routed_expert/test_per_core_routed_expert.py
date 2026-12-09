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
# SiLU-GLU's hidden activations are not bounded like SwiGLU-OAI's, and rounding them to bf16 costs a little more:
# measured 1.05-1.08 % RMSE / std at HiFi2 (SwiGLU-OAI 0.91-0.99 %)
RMSE_BAR_SILU = 0.0125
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
    block=None,
    seed=0,
):
    """Local expert e is global expert e * global_stride. dense_regions: expert regions packed back to back in
    reverse expert order (offsets from the counts) instead of fixed capacity-sized regions. indexed False: x is the
    dispatched buffer itself (row r of x is output row r). block: gate / up in the blocked layout [E, H / B, d, B]."""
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

    def gate_up(t):
        if block is None:
            return weight(t)
        return weight(t.reshape(experts, d, hidden // block, block).permute(0, 2, 1, 3).contiguous())

    x_in = x if indexed else x[row_index]
    x_tt = ttnn.from_torch(
        x_in,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_tt = ttnn.from_torch(
        torch.full((out_rows, d), FILL).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    y_tt = ttnn.experimental.moe_block.per_core_routed_expert_moe(
        x_tt,
        uint32_row(mesh_device, offsets),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, [e * global_stride for e in range(experts)]),
        gate_up(w_gate),
        gate_up(w_up),
        weight(w_down),
        cap,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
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
    "large_rows_blocked": (96, 256, 1280, 8192, 6, 1.2, {"global_stride": 2, "block": 128}),
    "odd_tiles_blocked": (6, 96, 192, 300, 2, 1.0, {"block": 64}),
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
    bar = RMSE_BAR_SILU if activation == ttnn.RoutedExpertActivation.Silu else RMSE_BAR
    assert rmse <= bar, f"RMSE / std {rmse} > {bar}"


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


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_l1_tensor_alive(mesh_device, device_params, weight_dtype):
    """An L1 tensor alive across the call (as in the model): the op's circular buffers fit below it, before and
    after it is freed (the unit size follows the free L1, so each gets its own program)."""
    bars = (PCC_BAR, RMSE_BAR) if weight_dtype == ttnn.bfloat16 else (0.999, 0.05)
    case = dict(experts=96, d=256, hidden=1280, tokens=4096, top_k=6, zipf=1.2, global_stride=2)
    act = ttnn.RoutedExpertActivation.SwiGluOai
    # about 600 KB per L1 bank, at the top of L1
    tiles = 300 * mesh_device.compute_with_storage_grid_size().x * mesh_device.compute_with_storage_grid_size().y
    held = ttnn.empty([1, 1, 32, 32 * tiles], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.L1_MEMORY_CONFIG)
    for _ in range(2):
        pcc, rmse, untouched = run_case(mesh_device, activation=act, weight_dtype=weight_dtype, **case)
        assert untouched and pcc >= bars[0] and rmse <= bars[1], (pcc, rmse, untouched)
    ttnn.deallocate(held)
    pcc, rmse, untouched = run_case(mesh_device, activation=act, weight_dtype=weight_dtype, **case)
    assert untouched and pcc >= bars[0] and rmse <= bars[1], (pcc, rmse, untouched)


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_hidden_slices(mesh_device, device_params):
    """Hidden slices [0, 384) and [384, 640) give partial rows that sum to the whole-hidden output."""
    gen = torch.Generator().manual_seed(4)
    experts, d, hidden, tokens, cap = 4, 128, 640, 256, 256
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

    def dev(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    args = (
        dev(x, ttnn.bfloat16),
        uint32_row(mesh_device, [e * cap for e in range(experts)]),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, list(range(experts))),
        *[dev(t, ttnn.bfloat16, ttnn.TILE_LAYOUT) for t in w],
        cap,
    )
    kw = dict(activation=ttnn.RoutedExpertActivation.SwiGluOai, x_row_index=uint32_row(mesh_device, row_index.tolist()))

    def run(**slice_kw):
        return ttnn.to_torch(ttnn.experimental.moe_block.per_core_routed_expert_moe(*args, **kw, **slice_kw)).float()

    full = run()
    parts = run(hidden_offset=0, hidden_size=384) + run(hidden_offset=384, hidden_size=256)
    valid = torch.zeros(experts * cap, dtype=torch.bool)
    for e in range(experts):
        valid[e * cap : e * cap + counts[e]] = True
    a, b = parts[valid].flatten(), full[valid].flatten()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rmse = ((a - b).pow(2).mean().sqrt() / b.std()).item()
    logger.info(f"hidden slices vs whole: PCC {pcc:.6f}, RMSE/std {rmse:.4%}")
    assert pcc >= PCC_BAR and rmse <= RMSE_BAR, (pcc, rmse)


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("d", [64, 256, 1024])
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_pack_rows(mesh_device, device_params, d):
    """moe_pack_rows: the 2 KB pages hold the rows row-major, in order (each page's bytes as a row-major view)."""
    x = torch.randn(2, 3, 96, d, generator=torch.Generator().manual_seed(2)).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    packed = ttnn.experimental.moe_block.moe_pack_rows(x_tt)
    assert list(packed.shape) == [2, 3, 96 * d // 32, 32], packed.shape
    # a TILE -> host conversion reorders each page's 1024 values from faces to rows: undo it per page
    pages = ttnn.to_torch(packed).reshape(-1, 32, 32)
    faces = pages.reshape(-1, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(-1, 1024)
    assert torch.equal(faces.reshape(x.shape), x)


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("shape, split", [((1, 3, 96, 256), 1), ((1, 3, 96, 256), 2), ((5, 64, 128), 3)])
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_pack_rows_split(mesh_device, device_params, shape, split):
    """moe_pack_rows_split: moe_pack_rows's heads [0, split) and [split, H), as two tensors."""
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(3)).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    want = ttnn.to_torch(ttnn.experimental.moe_block.moe_pack_rows(x_tt))
    first, rest = ttnn.experimental.moe_block.moe_pack_rows_split(x_tt, split)
    assert first.shape[-3] == split and rest.shape[-3] == shape[-3] - split
    assert torch.equal(ttnn.to_torch(first), want[..., :split, :, :])
    assert torch.equal(ttnn.to_torch(rest), want[..., split:, :, :])


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_packed_x(mesh_device, device_params):
    """x as moe_pack_rows's packed rows gives the same output as row-major x, bit for bit."""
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

    def dev(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    rest = (
        uint32_row(mesh_device, [e * cap for e in range(experts)]),
        uint32_row(mesh_device, counts),
        uint32_row(mesh_device, list(range(experts))),
        *[dev(t, ttnn.bfloat16, ttnn.TILE_LAYOUT) for t in w],
        cap,
    )
    kw = dict(activation=ttnn.RoutedExpertActivation.SwiGluOai, x_row_index=uint32_row(mesh_device, row_index.tolist()))
    packed = ttnn.experimental.moe_block.moe_pack_rows(dev(x, ttnn.bfloat16, ttnn.TILE_LAYOUT))
    outs = [
        ttnn.to_torch(ttnn.experimental.moe_block.per_core_routed_expert_moe(x_in, *rest, **kw))
        for x_in in (dev(x, ttnn.bfloat16), packed)
    ]
    # x in two parts (dispatched_buffer_tail): row-major at an odd row, packed at a head split ([2, 160, d] heads)
    first, second = ttnn.experimental.moe_block.moe_pack_rows_split(
        dev(x.reshape(2, tokens // 2, d), ttnn.bfloat16, ttnn.TILE_LAYOUT), 1
    )
    for x_in, x_tail in ((dev(x[:101], ttnn.bfloat16), dev(x[101:], ttnn.bfloat16)), (first, second)):
        outs.append(
            ttnn.to_torch(
                ttnn.experimental.moe_block.per_core_routed_expert_moe(
                    x_in, *rest, **kw, dispatched_buffer_tail=x_tail
                )
            )
        )
    valid = torch.zeros(experts * cap, dtype=torch.bool)
    for e in range(experts):
        valid[e * cap : e * cap + counts[e]] = True
    for i in range(1, len(outs)):
        assert torch.equal(outs[0][valid], outs[i][valid]), i
