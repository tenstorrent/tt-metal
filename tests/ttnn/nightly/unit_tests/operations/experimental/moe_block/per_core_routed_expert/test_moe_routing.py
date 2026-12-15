# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The MoE routing ops around per_core_routed_expert_moe, against torch references."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.nightly.unit_tests.operations.experimental.moe_block.per_core_routed_expert.test_per_core_routed_expert import (
    act_ref,
    ci_subset,
    uint32_row,
    zipf_routing,
)

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="the MoE routing ops are Blackhole-only")

SINGLE_CHIP = [pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip")]
SKIP = 0xFFFFFFFF


def dev(mesh_device, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mapper=None):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def host_u32(t):
    return ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF


def pcc_rmse(got, want):
    got, want = got.flatten().double(), want.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    return pcc, ((got - want).pow(2).mean().sqrt() / want.std()).item()


def router_ref(x, gate, bias, top_k, route_scale, score_func):
    """fp64: (logits, ids [H, T, k] by biased score, weights [H, T, k] for those ids)."""
    logits = torch.einsum("htd,hde->hte", x.double(), gate.double())
    scores = torch.sigmoid(logits) if score_func == "sigmoid" else logits
    biased = scores + bias.double()[:, None, :]
    ids = biased.topk(top_k, dim=-1).indices
    return logits, scores, biased, ids


def ref_weights(logits, scores, ids, route_scale, score_func):
    if score_func == "softmax":
        sel = logits.gather(-1, ids)
        s = torch.exp(sel - sel[..., :1])
    else:
        s = scores.gather(-1, ids)
    return route_scale * s / s.sum(-1, keepdim=True)


def run_router(mesh_device, x, gate, bias, top_k, route_scale, score_func):
    gate_tt = ttnn.to_device(
        ttnn.experimental.moe_block.prepare_moe_router_gate(ttnn.from_torch(gate, dtype=ttnn.float32)),
        mesh_device,
    )
    weights, ids = ttnn.experimental.moe_block.moe_router(
        dev(mesh_device, x, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        gate_tt,
        dev(mesh_device, bias.unsqueeze(1), ttnn.float32, ttnn.TILE_LAYOUT),
        top_k,
        route_scale=route_scale,
        score_func=score_func,
    )
    return ttnn.to_torch(weights).double(), host_u32(ids)


ROUTER_CASES = {
    # name: (heads, tokens, d, experts, top_k, route_scale, score_func)
    "sigmoid_top6": (1, 300, 256, 256, 6, 2.5, "sigmoid"),
    "two_heads_top8": (2, 97, 128, 64, 8, 1.0, "sigmoid"),
    "softmax_top2": (1, 64, 384, 32, 2, 1.0, "softmax"),
    "top1_odd_rows": (3, 5, 96, 96, 1, 1.0, "sigmoid"),
}


@pytest.mark.parametrize("case", ci_subset(list(ROUTER_CASES), {"sigmoid_top6"}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_router(mesh_device, device_params, case):
    heads, tokens, d, experts, top_k, route_scale, score_func = ROUTER_CASES[case]
    gen = torch.Generator().manual_seed(1)
    x = (torch.randn(heads, tokens, d, generator=gen) * 2).bfloat16()
    gate = torch.randn(heads, d, experts, generator=gen) * d**-0.5  # fp32: every mantissa bit matters
    bias = torch.randn(heads, experts, generator=gen) * 0.05
    weights, ids = run_router(mesh_device, x, gate, bias, top_k, route_scale, score_func)
    assert weights.shape == (heads, tokens, top_k) and ids.shape == (heads, tokens, top_k)
    head = torch.arange(heads)[:, None, None] * experts
    local = ids - head
    assert bool(((local >= 0) & (local < experts)).all()), "ids outside the head's experts"

    logits, scores, biased, ref_ids = router_ref(x, gate, bias, top_k, route_scale, score_func)
    # rows whose top-(k + 1) biased scores are further apart than an fp32 rounding of the logits can move them
    top = biased.topk(min(top_k + 1, experts), dim=-1).values
    scale = torch.einsum("htd,hde->hte", x.double().abs(), gate.double().abs()).amax(-1, keepdim=True)
    clear = ((top[..., :-1] - top[..., 1:]) > 1e-6 * scale).all(-1)
    mismatched = int(((local != ref_ids).any(-1) & clear).sum())
    err = ((weights - ref_weights(logits, scores, local, route_scale, score_func)).abs() / route_scale).max().item()
    logger.info(
        f"{case}: {int(clear.sum())} / {heads * tokens} rows with a clear ranking, {mismatched} differ from fp64; "
        f"weights max error {err:.3g} (of route_scale)"
    )
    assert mismatched == 0
    assert err < 2e-6, err


@pytest.mark.parametrize("top_k", ci_subset([3, 16], {3}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_router_ties(mesh_device, device_params, top_k):
    """Exact ties go to the lower expert: experts 2 m and 2 m + 1 have the same gate column and bias, so their
    biased scores are equal; top-k must take the best pairs in order, then (odd k) the lower expert of the next."""
    heads, tokens, d, experts = 1, 64, 128, 64
    gen = torch.Generator().manual_seed(3)
    x = (torch.randn(heads, tokens, d, generator=gen) * 2).bfloat16()
    gate = (torch.randn(heads, d, experts // 2, generator=gen) * d**-0.5).repeat_interleave(2, dim=-1)
    bias = (torch.randn(heads, experts // 2, generator=gen) * 0.05).repeat_interleave(2, dim=-1)
    _, ids = run_router(mesh_device, x, gate, bias, top_k, 1.0, "sigmoid")
    assert bool((ids[..., 0] % 2 == 0).all()) and bool((ids[..., 1] == ids[..., 0] + 1).all()), "tied pair"
    assert bool((ids[..., 2] % 2 == 0).all()), "lower expert of the next pair"


def ring_flow(load):
    ring = len(load)

    def feasible(m):
        wrap = 0
        for _ in range(2 * ring + 2):
            prev, x = wrap, [0] * ring
            for s in range(ring):
                v = max(0, load[s] + prev - m)
                if v > load[s]:
                    return None
                x[s] = prev = v
            if x[-1] <= wrap:
                return x
            wrap = x[-1]
        return None

    lo, hi = -(-sum(load) // ring), max(load)
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid) is None:
            lo = mid + 1
        else:
            hi = mid
    return feasible(hi) or [0] * ring


def index_ref(ids, table, num_experts, ring_size=1, experts_per_device=1):
    """(counts [G], offsets [G], {slot: its token rows}, combine_row_index [N, k]) as moe_routing_index makes them."""
    slot = {g: s for s, g in enumerate(table) if g < num_experts}
    total, rows = [0] * len(table), [[] for _ in table]
    for r, row in enumerate(ids.tolist()):
        for g in row:
            if g in slot:
                total[slot[g]] += 1
                rows[slot[g]].append(r)
    here = list(total)
    if ring_size > 1:
        owner = lambda g: (g // experts_per_device) % ring_size  # noqa: E731
        load = [0] * ring_size
        for g in ids.flatten().tolist():
            if g < num_experts:
                load[owner(g)] += 1
        moves = ring_flow(load)
        own = owner(table[0])
        here = [0] * len(table)
        for half, group in enumerate((own, (own - 1) % ring_size)):
            used = 0
            for s in sorted(
                (s for s in range(len(table)) if owner(table[s]) == group and total[s]),
                key=lambda s: (-total[s], table[s]),
            ):
                moved = used + total[s] <= moves[group]
                used += total[s] if moved else 0
                here[s] = total[s] if moved == (half == 1) else 0
    offsets, p = [0] * len(table), 0
    for s in range(len(table)):
        offsets[s], p = p, p + (here[s] + 15) // 16 * 16
    counts_g, offsets_g = [0] * num_experts, [0] * num_experts
    for s, g in enumerate(table):
        if g < num_experts:
            counts_g[g], offsets_g[g] = here[s], offsets[s]
    run = list(offsets)
    cri = torch.full(ids.shape, SKIP, dtype=torch.int64)
    for r, row in enumerate(ids.tolist()):
        for j, g in enumerate(row):
            s = slot.get(g)
            if s is not None and here[s]:
                cri[r, j], run[s] = run[s], run[s] + 1
    return counts_g, offsets_g, {s: rows[s] for s in range(len(table)) if here[s]}, cri


def check_index(mesh_device, ids, table, num_experts, ring_size=1, experts_per_device=0):
    outs = ttnn.experimental.moe_block.moe_routing_index(
        dev(mesh_device, ids.to(torch.int32), ttnn.uint32),
        uint32_row(mesh_device, table),
        num_experts,
        ring_size=ring_size,
        experts_per_device=experts_per_device,
    )
    counts, offsets, xri, cri = (host_u32(t) for t in outs)
    ref_counts, ref_offsets, ref_rows, ref_cri = index_ref(ids, table, num_experts, ring_size, experts_per_device)
    assert counts.flatten().tolist() == ref_counts, "expert_token_counts"
    assert offsets.flatten().tolist() == ref_offsets, "expert_region_offsets"
    xri = xri.flatten()
    for s, rows in ref_rows.items():
        o = ref_offsets[table[s]]
        assert xri[o : o + len(rows)].tolist() == rows, f"x_row_index of local expert {s}"
    assert torch.equal(cri.reshape(ref_cri.shape), ref_cri), "combine_row_index"
    return ref_counts


INDEX_CASES = {
    # name: (tokens, top_k, global experts, local experts' global ids, zipf)
    "uneven_empty": (300, 2, 16, list(range(16)), 2.0),
    "subset_stride": (1000, 6, 96, list(range(0, 96, 2)), 1.2),  # half the experts here, in a sparse table
    "single_row": (1, 4, 8, [3, 1, 5], 0.0),
    "large": (20000, 6, 256, list(range(64, 128)), 1.0),
    "top1_unsorted_table": (77, 1, 12, [11, 2, 7, 0, 5], 0.5),
}


@pytest.fixture(params=["0", "1"], ids=["opts0", "opts1"])
def index_opts(request):
    """MOE_INDEX_OPTS for the test (1: the index's per-pair passes on local-RAM tables with the L0 data cache)."""
    old = os.environ.get("MOE_INDEX_OPTS")
    os.environ["MOE_INDEX_OPTS"] = request.param
    yield request.param
    if old is None:
        os.environ.pop("MOE_INDEX_OPTS", None)
    else:
        os.environ["MOE_INDEX_OPTS"] = old


@pytest.mark.parametrize("case", ci_subset(list(INDEX_CASES), {"uneven_empty"}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_routing_index(mesh_device, device_params, case, index_opts):
    tokens, top_k, experts, table, zipf = INDEX_CASES[case]
    gen = torch.Generator().manual_seed(2)
    ids = zipf_routing(tokens, experts, top_k, zipf, gen)
    ids[::7, -1] = experts + 3  # unrouted pairs (e.g. padding rows)
    counts = check_index(mesh_device, ids, table, experts)
    check_index(mesh_device, ids, table, experts)  # a program-cache hit
    logger.info(f"{case}: local counts {[counts[g] for g in table][:16]}...")


@pytest.mark.parametrize(
    "ring_size, experts_per_device, heads", ci_subset([(4, 8, 1), (2, 4, 2), (8, 2, 1)], {(2, 4, 2)})
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_routing_index_ring(mesh_device, device_params, ring_size, experts_per_device, heads, index_opts):
    per_head = ring_size * experts_per_device
    experts = heads * per_head
    gen = torch.Generator().manual_seed(3)
    ids = zipf_routing(2000, experts, 4, 1.5, gen)
    owner = lambda g: (g // experts_per_device) % ring_size  # noqa: E731
    computed, loads = torch.zeros(experts, dtype=torch.int64), []
    for p in range(ring_size):
        group = lambda q: [g for g in range(experts) if owner(g) == q]  # noqa: E731
        table = group(p) + group((p - 1) % ring_size)
        counts = torch.tensor(check_index(mesh_device, ids, table, experts, ring_size, experts_per_device))
        assert bool(((computed > 0) & (counts > 0)).sum() == 0), "an expert computed on two devices"
        computed += counts
        loads.append(int(counts.sum()))
    total = torch.bincount(ids.flatten(), minlength=experts)
    assert torch.equal(computed, total), "pairs not computed exactly once"
    unbalanced = max(int(sum(total[g] for g in range(experts) if owner(g) == q)) for q in range(ring_size))
    logger.info(f"ring {ring_size}: loads {loads} (busiest {max(loads)}, unbalanced {unbalanced})")
    assert max(loads) <= unbalanced


COMBINE_CASES = {
    # name: (tokens, top_k, expert rows, d, slices)
    "top6": (300, 6, 1500, 256, 1),
    "top2_odd_d": (65, 2, 100, 96, 1),
    "slices": (200, 4, 900, 256, 2),
    "wide": (40, 8, 400, 2048, 1),
    "top1_three_slices": (33, 1, 50, 128, 3),
}


@pytest.mark.parametrize(
    "case, dtype",
    ci_subset(
        [
            pytest.param(case, dtype, id=f"{case}-{name}")
            for case in COMBINE_CASES
            for name, dtype in {"fp32": ttnn.float32, "bf16": ttnn.bfloat16}.items()
        ],
        {"top6-fp32", "slices-bf16"},
    ),
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_routed_combine(mesh_device, device_params, case, dtype):
    tokens, top_k, rows, d, slices = COMBINE_CASES[case]
    gen = torch.Generator().manual_seed(4)
    ys = [torch.randn(rows, d, generator=gen).bfloat16() for _ in range(slices)]
    index = torch.randint(0, rows, (tokens, top_k), generator=gen)
    skip = torch.rand(tokens, top_k, generator=gen)
    index[skip < 0.15] = SKIP
    index[(skip >= 0.15) & (skip < 0.2)] = rows + 5  # past the expert outputs: not read either
    weights = torch.rand(tokens, top_k, generator=gen)

    out = ttnn.experimental.moe_block.moe_routed_combine(
        [dev(mesh_device, y, ttnn.bfloat16) for y in ys],
        dev(mesh_device, index.to(torch.int64).to(torch.int32), ttnn.uint32),
        dev(mesh_device, weights, ttnn.float32),
        dtype=dtype,
    )
    got = ttnn.to_torch(out).double()

    valid = (index < rows)[..., None]
    rows_of = [torch.where(valid, y.double()[index.clamp(max=rows - 1)], 0.0) for y in ys]
    w = weights.double()[..., None]
    ref = sum(r * w for r in rows_of).sum(1)
    size = sum((r * w).abs() for r in rows_of).sum(1).clamp_min(1e-30)  # relative to the summed terms' magnitude
    err = ((got - ref).abs() / size).max().item()
    logger.info(f"{case} {dtype}: max error {err:.3g} of the terms' magnitude")
    # the matrix unit holds the weights as tf32 (10 mantissa bits): ~1e-3 of the terms' magnitude
    assert err < (3e-3 if dtype == ttnn.float32 else 8e-3), err


def moe_ref(x, gate, bias, top_k, route_scale, w_gate, w_up, w_down, activation):
    """fp64 router, fp32 experts on the bf16 x: [H * T, d]."""
    heads, tokens, d = x.shape
    logits, scores, _, ids = router_ref(x, gate, bias, top_k, route_scale, "sigmoid")
    weights = ref_weights(logits, scores, ids, route_scale, "sigmoid")
    ids = (ids + torch.arange(heads)[:, None, None] * gate.shape[-1]).reshape(-1, top_k)
    weights = weights.reshape(-1, top_k).float()
    xf = x.reshape(-1, d).float()
    out = torch.zeros_like(xf)
    for g in ids.unique().tolist():
        rows, j = (ids == g).nonzero(as_tuple=True)
        xe = xf[rows]
        ye = act_ref(xe @ w_gate[g].float(), xe @ w_up[g].float(), activation) @ w_down[g].float()
        out.index_add_(0, rows, ye * weights[rows, j][:, None])
    return out


class MoeCase:
    def __init__(self, heads=2, tokens=300, d=256, experts=32, hidden=512, top_k=4, skew=0.0, seed=5):
        gen = torch.Generator().manual_seed(seed)
        self.heads, self.tokens, self.d, self.experts, self.top_k = heads, tokens, d, experts, top_k
        self.num_experts = heads * experts
        self.x = (torch.randn(heads, tokens, d, generator=gen) * 2).bfloat16()
        self.gate = torch.randn(heads, d, experts, generator=gen) * d**-0.5
        self.bias = torch.randn(heads, experts, generator=gen) * 0.05
        self.bias[:, : experts // 4] += skew  # skew > 0: the first quarter of each head's experts is popular
        self.route_scale = 2.0
        g = self.num_experts
        self.w = [
            (torch.randn(g, d, hidden, generator=gen) * d**-0.5).bfloat16(),
            (torch.randn(g, d, hidden, generator=gen) * d**-0.5).bfloat16(),
            (torch.randn(g, hidden, d, generator=gen) * hidden**-0.5).bfloat16(),
        ]
        self.activation = ttnn.RoutedExpertActivation.SwiGluOai

    def reference(self):
        return moe_ref(self.x, self.gate, self.bias, self.top_k, self.route_scale, *self.w, self.activation)

    def route(self, mesh_device, mapper=None):
        gate = ttnn.experimental.moe_block.prepare_moe_router_gate(ttnn.from_torch(self.gate, dtype=ttnn.float32))
        gate = ttnn.to_device(gate, mesh_device)
        weights, ids = ttnn.experimental.moe_block.moe_router(
            dev(mesh_device, self.x, ttnn.bfloat16, ttnn.TILE_LAYOUT, mapper),
            gate,
            dev(mesh_device, self.bias.unsqueeze(1), ttnn.float32, ttnn.TILE_LAYOUT, mapper),
            self.top_k,
            route_scale=self.route_scale,
        )
        rows = self.heads * self.tokens
        return ttnn.reshape(weights, [rows, self.top_k]), ttnn.reshape(ids, [rows, self.top_k])

    def experts_out(self, mesh_device, x_rows, index, table, weights, slices=((0, 0),)):
        counts, offsets, xri, _ = index
        return [
            ttnn.experimental.moe_block.per_core_routed_expert_moe(
                x_rows,
                offsets,
                counts,
                table,
                *weights,
                self.heads * self.tokens,
                activation=self.activation,
                x_row_index=xri,
                hidden_offset=off,
                hidden_size=size,
            )
            for off, size in slices
        ]


@pytest.mark.parametrize(
    "slices",
    ci_subset(
        [pytest.param(((0, 0),), id="whole"), pytest.param(((0, 256), (256, 256)), id="hidden_slices")],
        {"hidden_slices"},
    ),
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_end_to_end(mesh_device, device_params, slices):
    case = MoeCase()
    weights, ids = case.route(mesh_device)
    table = uint32_row(mesh_device, list(range(case.num_experts)))
    index = ttnn.experimental.moe_block.moe_routing_index(ids, table, case.num_experts)
    x_rows = dev(mesh_device, case.x.reshape(-1, case.d), ttnn.bfloat16)
    w = [dev(mesh_device, t, ttnn.bfloat16, ttnn.TILE_LAYOUT) for t in case.w]
    ys = case.experts_out(mesh_device, x_rows, index, table, w, slices)
    out = ttnn.experimental.moe_block.moe_routed_combine(ys, index[3], weights, dtype=ttnn.float32)
    pcc, rmse = pcc_rmse(ttnn.to_torch(out), case.reference())
    logger.info(f"end to end ({len(slices)} hidden slices): PCC {pcc:.6f}, RMSE/std {rmse:.4%}")
    assert pcc >= 0.9999 and rmse <= 0.0125, (pcc, rmse)


RING = 4


def ring_tables(case, experts_per_device):
    owner = lambda g: (g // experts_per_device) % RING  # noqa: E731
    group = lambda q: [g for g in range(case.num_experts) if owner(g) == q]  # noqa: E731
    return [group(p) + group((p - 1) % RING) for p in range(RING)]


@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_end_to_end_ring(mesh_device, device_params):
    case = MoeCase(skew=0.4)
    experts_per_device = case.experts // RING
    weights, ids = case.route(mesh_device)
    x_rows = dev(mesh_device, case.x.reshape(-1, case.d), ttnn.bfloat16)
    total, loads = 0, []
    for table in ring_tables(case, experts_per_device):
        table_tt = uint32_row(mesh_device, table)
        index = ttnn.experimental.moe_block.moe_routing_index(
            ids, table_tt, case.num_experts, ring_size=RING, experts_per_device=experts_per_device
        )
        loads.append(int(host_u32(index[0]).sum()))
        w = [dev(mesh_device, t[table], ttnn.bfloat16, ttnn.TILE_LAYOUT) for t in case.w]
        ys = case.experts_out(mesh_device, x_rows, index, table_tt, w)
        total = total + ttnn.to_torch(
            ttnn.experimental.moe_block.moe_routed_combine(ys, index[3], weights, dtype=ttnn.float32)
        )
    pcc, rmse = pcc_rmse(total, case.reference())
    logger.info(f"ring end to end: loads {loads}, PCC {pcc:.6f}, RMSE/std {rmse:.4%}")
    assert pcc >= 0.9999 and rmse <= 0.0125, (pcc, rmse)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(RING, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="4-chips")],
    indirect=["mesh_device", "device_params"],
)
def test_moe_end_to_end_ring_mesh(mesh_device, device_params):
    if mesh_device.get_num_devices() != RING:
        pytest.skip(f"needs {RING} chips")
    case = MoeCase(skew=0.4)
    experts_per_device = case.experts // RING
    tables = ring_tables(case, experts_per_device)
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=0)
    weights, ids = case.route(mesh_device)
    x_rows = dev(mesh_device, case.x.reshape(-1, case.d), ttnn.bfloat16)
    table_tt = dev(mesh_device, torch.tensor(tables, dtype=torch.int32), ttnn.uint32, mapper=shard)
    index = ttnn.experimental.moe_block.moe_routing_index(
        ids, table_tt, case.num_experts, ring_size=RING, experts_per_device=experts_per_device
    )
    w = [dev(mesh_device, torch.cat([t[tb] for tb in tables]), ttnn.bfloat16, ttnn.TILE_LAYOUT, shard) for t in case.w]
    ys = case.experts_out(mesh_device, x_rows, index, table_tt, w)
    out = ttnn.experimental.moe_block.moe_routed_combine(ys, index[3], weights, dtype=ttnn.float32)
    parts = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    total = parts.reshape(RING, -1, case.d).sum(0)
    pcc, rmse = pcc_rmse(total, case.reference())
    loads = ttnn.to_torch(index[0], mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.int64) & SKIP
    loads = loads.sum(-1).tolist()
    logger.info(f"ring on {RING} chips: loads {loads}, PCC {pcc:.6f}, RMSE/std {rmse:.4%}")
    assert pcc >= 0.9999 and rmse <= 0.0125, (pcc, rmse)


@pytest.mark.parametrize(
    "heads, tokens, top_k",
    ci_subset(
        [
            pytest.param(2, 300, 6, id="top6"),
            pytest.param(1, 64, 10, id="top10"),
            pytest.param(3, 37, 1, id="heads3_t37_top1"),
        ],
        {"top6"},
    ),
)
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_router_packed(mesh_device, device_params, heads, tokens, top_k):
    case = MoeCase(heads=heads, tokens=tokens, top_k=top_k, skew=0.4)
    weights, ids = case.route(mesh_device)
    gate = ttnn.to_device(
        ttnn.experimental.moe_block.prepare_moe_router_gate(ttnn.from_torch(case.gate, dtype=ttnn.float32)),
        mesh_device,
    )
    routing = ttnn.experimental.moe_block.moe_router_packed(
        dev(mesh_device, case.x, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        gate,
        dev(mesh_device, case.bias.unsqueeze(1), ttnn.float32, ttnn.TILE_LAYOUT),
        top_k,
        route_scale=case.route_scale,
    )
    assert list(routing.shape) == [heads, tokens, 3 * top_k] and routing.layout == ttnn.TILE_LAYOUT
    assert routing.dtype == ttnn.uint16
    packed = (ttnn.to_torch(routing).to(torch.int64) & 0xFFFF).reshape(-1, 3 * top_k)
    assert torch.equal(packed[:, :top_k], host_u32(ids)), "ids"
    w_bits = ((packed[:, top_k : 2 * top_k] << 16) | packed[:, 2 * top_k :]).to(torch.int32).view(torch.float32)
    assert torch.equal(w_bits, ttnn.to_torch(weights).float()), "weights"

    table = uint32_row(mesh_device, list(range(case.num_experts)))
    index = ttnn.experimental.moe_block.moe_routing_index(ids, table, case.num_experts)
    index_packed = ttnn.experimental.moe_block.moe_routing_index(routing, table, case.num_experts)
    counts, offsets, xri, cri = (host_u32(t).flatten() for t in index)
    for name, a, b in zip(
        ("counts", "offsets", "combine_row_index"),
        (counts, offsets, cri),
        (index_packed[0], index_packed[1], index_packed[3]),
    ):
        assert torch.equal(a, host_u32(b).flatten()), name
    xri_packed = host_u32(index_packed[2]).flatten()
    for o, c in zip(offsets.tolist(), counts.tolist()):  # the routed regions (the rest is not written)
        assert torch.equal(xri[o : o + c], xri_packed[o : o + c]), "x_row_index"

    x_rows = dev(mesh_device, case.x.reshape(-1, case.d), ttnn.bfloat16)
    w = [dev(mesh_device, t, ttnn.bfloat16, ttnn.TILE_LAYOUT) for t in case.w]
    ys = case.experts_out(mesh_device, x_rows, index, table, w)
    assert index_packed[3].layout == ttnn.TILE_LAYOUT
    outs = [
        ttnn.to_torch(ttnn.experimental.moe_block.moe_routed_combine(ys, cri_t, wt, dtype=ttnn.float32))
        for cri_t, wt in ((index[3], weights), (index[3], routing), (index_packed[3], routing))
    ]
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2]), "combine"


FUSED_CASES = {
    # name: (heads, tokens, d, experts, top_k, ties)
    "magi2": (3, 1024, 256, 256, 6, False),
    "magi2_ties": (3, 512, 256, 256, 6, True),
    "odd_rows_top10": (2, 300, 256, 256, 10, False),
    "top16_two_tiles": (1, 96, 128, 128, 16, False),
    "e96_top3_ties": (2, 77, 96, 96, 3, True),
    "e64_top1": (3, 40, 64, 64, 1, False),
}


@pytest.mark.parametrize("case", ci_subset(list(FUSED_CASES), {"magi2"}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_router_fused_topk(mesh_device, device_params, case):
    """MOE_ROUTER_FUSED_TOPK=1 (scores, top-k and weights in one program) gives the packed routing bit for bit."""
    heads, tokens, d, experts, top_k, ties = FUSED_CASES[case]
    gen = torch.Generator().manual_seed(11)
    x = (torch.randn(heads, tokens, d, generator=gen) * 2).bfloat16()
    if ties:  # experts 2 m and 2 m + 1: the same gate column and bias, so equal biased scores
        gate = (torch.randn(heads, d, experts // 2, generator=gen) * d**-0.5).repeat_interleave(2, dim=-1)
        bias = (torch.randn(heads, experts // 2, generator=gen) * 0.05).repeat_interleave(2, dim=-1)
    else:
        gate = torch.randn(heads, d, experts, generator=gen) * d**-0.5
        bias = torch.randn(heads, experts, generator=gen) * 0.05
    gate_tt = ttnn.to_device(
        ttnn.experimental.moe_block.prepare_moe_router_gate(ttnn.from_torch(gate, dtype=ttnn.float32)), mesh_device
    )
    x_tt = dev(mesh_device, x, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    bias_tt = dev(mesh_device, bias.unsqueeze(1), ttnn.float32, ttnn.TILE_LAYOUT)
    got = {}
    names = ("MOE_ROUTER_FUSED_TOPK", "MOE_ROUTER_SPLIT_SELECT")
    old = {k: os.environ.get(k) for k in names}
    try:
        # twice each: a cache hit as well; "2": the fused router with both data-movement RISCs selecting
        for fused in ("0", "1", "2", "0", "1", "2"):
            os.environ["MOE_ROUTER_FUSED_TOPK"] = "0" if fused == "0" else "1"
            os.environ["MOE_ROUTER_SPLIT_SELECT"] = "1" if fused == "2" else "0"
            routing = ttnn.experimental.moe_block.moe_router_packed(x_tt, gate_tt, bias_tt, top_k, route_scale=4.9)
            assert list(routing.shape) == [heads, tokens, 3 * top_k] and routing.dtype == ttnn.uint16
            got.setdefault(fused, []).append(ttnn.to_torch(routing).to(torch.int64) & 0xFFFF)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    base = got["0"][0]
    assert torch.equal(got["0"][1], base)
    for i, r in enumerate(got["1"] + got["2"]):
        diff = (r != base).any(-1)
        logger.info(f"{case} call {i}: {int(diff.sum())} of {heads * tokens} rows differ")
        assert torch.equal(r, base), f"call {i}: {int(diff.sum())} rows differ"
    if ties:
        ids = base[..., :top_k] - torch.arange(heads)[:, None, None] * experts
        if top_k >= 2:
            assert bool((ids[..., 0] % 2 == 0).all()) and bool((ids[..., 1] == ids[..., 0] + 1).all())


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("case", ci_subset(list(FUSED_CASES), {"magi2"}))
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=["mesh_device", "device_params"])
def test_moe_router_select_opts(mesh_device, device_params, case, seed):
    """MOE_ROUTER_SELECT_OPTS (bit 0: the selection's scan with the L0 data cache on, bit 1: narrowed by the SFPU's
    group maxima) gives the fused router's packed routing bit for bit, with one or both data-movement RISCs selecting,
    on first runs and on program-cache hits."""
    heads, tokens, d, experts, top_k, ties = FUSED_CASES[case]
    gen = torch.Generator().manual_seed(100 + seed)
    x = (torch.randn(heads, tokens, d, generator=gen) * 2).bfloat16()
    if ties:
        gate = (torch.randn(heads, d, experts // 2, generator=gen) * d**-0.5).repeat_interleave(2, dim=-1)
        bias = (torch.randn(heads, experts // 2, generator=gen) * 0.05).repeat_interleave(2, dim=-1)
    else:
        gate = torch.randn(heads, d, experts, generator=gen) * d**-0.5
        bias = torch.randn(heads, experts, generator=gen) * 0.05
    gate_tt = ttnn.to_device(
        ttnn.experimental.moe_block.prepare_moe_router_gate(ttnn.from_torch(gate, dtype=ttnn.float32)), mesh_device
    )
    x_tt = dev(mesh_device, x, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    bias_tt = dev(mesh_device, bias.unsqueeze(1), ttnn.float32, ttnn.TILE_LAYOUT)
    names = ("MOE_ROUTER_FUSED_TOPK", "MOE_ROUTER_SPLIT_SELECT", "MOE_ROUTER_SELECT_OPTS")
    old = {k: os.environ.get(k) for k in names}
    got = {}
    try:
        for _ in range(2):  # the second round: program-cache hits
            for split in ("0", "1"):
                for opts in ("0", "1", "2", "3"):
                    os.environ["MOE_ROUTER_FUSED_TOPK"] = "1"
                    os.environ["MOE_ROUTER_SPLIT_SELECT"] = split
                    os.environ["MOE_ROUTER_SELECT_OPTS"] = opts
                    routing = ttnn.experimental.moe_block.moe_router_packed(
                        x_tt, gate_tt, bias_tt, top_k, route_scale=4.9
                    )
                    got.setdefault((split, opts), []).append(ttnn.to_torch(routing).to(torch.int64) & 0xFFFF)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    base = got[("0", "0")][0]
    for key, runs in got.items():
        for i, r in enumerate(runs):
            diff = (r != base).any(-1)
            assert torch.equal(r, base), f"split {key[0]} opts {key[1]} run {i}: {int(diff.sum())} rows differ"
    logger.info(f"{case} seed {seed}: {len(got)} variants x 2 runs bit-identical")


def test_deepseek_prefill_names():
    for name in (
        "per_core_routed_expert_moe",
        "moe_pack_rows",
        "prepare_moe_router_gate",
        "moe_router",
        "moe_router_packed",
        "moe_routing_index",
        "moe_routing_index_all_gather",
        "moe_pack_rows_split",
        "moe_router_packed_all_gather",
        "moe_routed_combine",
    ):
        assert callable(getattr(ttnn.experimental.moe_block, name)), name
        assert callable(getattr(ttnn.experimental.deepseek_prefill, name)), name
