# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of how conv2d deals its work to threads and clusters (the split WS2D and the regimes BAND and UNBAND).

1. Every thread of the plan ran: NEO t accumulates the product t + 1 times under the `tag_threads` probe, so each
   output tile-row tells which NEO computed it (a correct result alone does not show that the threads ran).
2. The op in one device session after another program (tt-metal's own Quasar softmax, implicit sync) and before
   one of tt-metal's (`ttnn.to_layout` to row-major: untagged transfers), and twice in a row.
3. Pinned plans: g_m x g_n = 2 x 2 (remote output writes from N group 1), a unit of two tile-rows (ragged last
   unit), plans of one and two NEOs, and a small call's input on 32 shards computed by one cluster.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    call_arguments,
    compute_config,
    height_sharded_l1,
    pcc,
    put,
    random_values,
    relu_config,
    torch_conv2d,
)
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run as run_plan


def _call(device, n, h, w, c_in, c_out, kernel, stride, padding, *, relu=False, fp32=True, seed=0):
    """(arguments of a call on an input height-sharded in L1, its input, weight and bias as torch tensors)."""
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel, seed=seed)
    arguments = call_arguments(
        device,
        put(x, "L1/height", device),
        wt,
        b,
        n,
        h,
        w,
        stride,
        padding,
        conv_config=relu_config() if relu else None,
        compute_config=compute_config(fp32),
    )
    return arguments, x, wt, b


def _expected(x, wt, b, n, h, w, stride, padding, relu=False):
    return torch_conv2d(x.reshape(n, h, w, -1), wt, b, stride, padding, activation="relu" if relu else None)


def _run(arguments, **hooks):
    """The output tensor of a call (the op returns the output, its sizes and the prepared pair)."""
    return run_plan(arguments, **hooks)[0]


def _check(got, expected):
    got = got.double()[..., : expected.shape[-2], : expected.shape[-1]]
    p = pcc(got, expected)
    assert p > 0.995, p


def _plan(arguments, **pinned):
    plan = planning.plan_of(**arguments)
    if pinned:
        fields = dict(
            geo=plan.geo,
            threads=plan.threads,
            g_m=plan.g_m,
            g_n=plan.g_n,
            rounds_per_group=plan.rounds_per_group,
            m_b=plan.m_b,
        )
        fields.update(pinned)
        plan = artifacts.Plan(**fields)
    return plan


def test_each_neo_computes_its_own_tile_rows(device):
    """8 tile-rows, 2 rounds of 4 units: tile-row r is NEO r % 4's, which adds the product (r % 4) + 1 times."""
    n, h, w, c_in, c_out, k, s, p = 1, 16, 16, 32, 64, (3, 3), (1, 1), (1, 1)
    arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p)
    plan = _plan(arguments)
    assert plan.C == 4 and plan.geo.m_t == 8 and plan.geo.m_t % (plan.C * plan.m_b) == 0
    got = ttnn.to_torch(_run(arguments, tag_threads=True)).double()
    conv = _expected(x, wt, None, n, h, w, s, p)[0, 0]
    bias = b.double().reshape(1, -1)
    got = got[0, 0, :, :c_out]
    for r in range(plan.geo.m_t):
        rows = slice(32 * r, 32 * (r + 1))
        ref = conv[rows]
        multiple = ((got[rows] - bias) * ref).sum() / (ref * ref).sum()
        assert round(multiple.item()) == r % plan.C + 1, (r, multiple.item())


def test_after_and_before_other_programs(device):
    """One session: tt-metal's softmax, the op twice, then tt-metal's untilize of the op's output."""
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    soft = ttnn.experimental.quasar.softmax(t, dim=-1)
    ttnn.to_torch(soft)
    n, h, w, c_in, c_out, k, s, p = 1, 8, 8, 32, 64, (3, 3), (1, 1), (1, 1)
    for seed in (0, 1):
        arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p, relu=True, seed=seed)
        out = _run(arguments)
        rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        _check(ttnn.to_torch(ttnn.from_device(rm)), _expected(x, wt, b, n, h, w, s, p, relu=True))


@pytest.mark.parametrize("order", ["after_softmax", "before_untilize"])
@pytest.mark.parametrize("placement", ["DRAM", "host", "tile_DRAM", "tile_L1_height"])
def test_band_after_and_before_other_programs(device, placement, order):
    """BAND (the band's tagged staging reads, its semaphore, an output in DRAM), each order in a session of its own:
    after tt-metal's softmax (implicit sync) the op twice; or the op twice, each followed by tt-metal's untilize of
    its output (untagged transfers). The two orders are not one session as for the sharded input above: tt-metal's
    softmax followed by tt-metal's untilize of a [1, 1, 64, 64] DRAM tile tensor stops the simulator with `tile
    counter overflowed capacity` with no conv2d between them."""
    if order == "after_softmax":
        t = ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
    n, h, w, c_in, c_out, k, s, p = 1, 8, 8, 32, 64, (3, 3), (1, 1), (1, 1)
    for seed in (0, 1):
        arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p, relu=True, seed=seed)
        # tile_*: UNBAND, its tile staging reads and its compute -> reader band ring
        layout = ttnn.TILE_LAYOUT if placement.startswith("tile") else ttnn.ROW_MAJOR_LAYOUT
        where = {
            "DRAM": ttnn.DRAM_MEMORY_CONFIG,
            "tile_DRAM": ttnn.DRAM_MEMORY_CONFIG,
            "tile_L1_height": height_sharded_l1(tuple(x.shape), layout, device),
        }
        arguments["input_tensor"] = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=layout,
            **({"device": device, "memory_config": where[placement]} if placement in where else {}),
        )
        out = _run(arguments)
        in_l1 = placement == "tile_L1_height"
        assert memory_axes(out) == (
            {"memory_config": "L1", "sharding": "height"}
            if in_l1
            else {"memory_config": "DRAM", "sharding": "interleaved"}
        )
        if order == "before_untilize":
            out = ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))
        _check(ttnn.to_torch(out), _expected(x, wt, b, n, h, w, s, p, relu=True))


@pytest.mark.parametrize(
    "pinned",
    [
        {"g_m": 2, "g_n": 2, "rounds_per_group": 1},  # N group 1 writes into M group m's shard on another cluster
        {"m_b": 2, "rounds_per_group": 1, "g_m": 1, "g_n": 1},  # a unit of 2 tile-rows; the last unit is ragged
        {"threads": artifacts.ThreadPlan(readers=1, weight_readers=1, compute=1, writers=1)},
        {"threads": artifacts.ThreadPlan(readers=2, weight_readers=1, compute=2, writers=2)},
    ],
    ids=["2x2_grid", "unit_2_rows", "plan_1_1_1", "plan_2_2_2"],
)
def test_pinned_plans(device, pinned):
    """M = 14 x 14 = 196 positions: 7 tile-rows (a padded last round), 128 channels (4 tiles)."""
    n, h, w, c_in, c_out, k, s, p = 1, 14, 14, 64, 128, (3, 3), (1, 1), (1, 1)
    arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p, relu=True, fp32=False)
    plan = _plan(arguments)
    if "threads" in pinned or "m_b" in pinned:
        C = pinned.get("threads", plan.threads).compute
        m_b = pinned.get("m_b", plan.m_b)
        r_m = -(-plan.geo.m_t // (C * m_b))
        pinned.setdefault("rounds_per_group", r_m)
        pinned.setdefault("g_m", 1)
        pinned.setdefault("g_n", 1)
    plan = _plan(arguments, **pinned)
    assert plan.g_m * plan.rounds_per_group >= plan.num_rounds
    out = _run(arguments, plan=plan)
    _check(ttnn.to_torch(out), _expected(x, wt, b, n, h, w, s, p, relu=True))


def test_small_call_input_on_many_shards(device):
    """A small call's 64 positions arrive on 32 input shards of 2 sticks; one cluster computes them, its
    gather reading every shard (runs cut at each shard's end)."""
    n, h, w, c_in, c_out, k, s, p = 1, 8, 8, 32, 32, (3, 3), (1, 1), (1, 1)
    arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p)
    plan = _plan(arguments)
    shards = arguments["input_tensor"].memory_config().shard_spec.num_cores()
    assert plan.clusters == 1 and shards > 1, (plan.clusters, shards)
    _check(ttnn.to_torch(_run(arguments)), _expected(x, wt, b, n, h, w, s, p))


@pytest.mark.parametrize("compute", [1, 2, 4])
def test_unband_thread_plans(device, compute):
    """UNBAND's untilize (kernel-library `untilize`) and the BLOCKED band ring under one, two and four NEOs, on a
    TILE input of two images in DRAM as [N, H, W, C] (its tiles pad W 10 -> 32), two M groups."""
    n, h, w, c_in, c_out, k, s, p = 2, 10, 10, 64, 64, (3, 3), (1, 1), (1, 1)
    arguments, x, wt, b = _call(device, n, h, w, c_in, c_out, k, s, p)
    xn = x.reshape(n, h, w, c_in)
    arguments["input_tensor"] = ttnn.from_torch(
        xn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    threads = artifacts.ThreadPlan(readers=compute, weight_readers=1, compute=compute, writers=1)
    geo = planning.plan_of(**arguments).geo
    assert geo.unband and geo.in_w_stride == 32
    plan = artifacts.choose_plan(geo, 2, artifacts.l1_budget(), threads=threads, out_dram=True)
    plan = artifacts.Plan(geo, threads, 2, 1, -(-plan.num_rounds // 2), plan.m_b, True)
    out = _run(arguments, plan=plan)
    _check(ttnn.to_torch(out), _expected(x, wt, b, n, h, w, s, p))
