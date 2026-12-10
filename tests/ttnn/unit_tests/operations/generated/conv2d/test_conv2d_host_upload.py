# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where conv2d puts an input that comes from the host, and the split that follows (the plan's `host_upload`).

The op uploads a host input height-sharded into the L1 of the plan's own clusters and runs the call as it runs an
input sharded in L1 (regime WS2D); the input never crosses DRAM. It goes to DRAM, interleaved (regime BAND), only
where no plan fits it in L1, or with the split BAND pinned.

1. YOLOv8l's 1x1 at 160 x 160: the split, the plan, where its input went, its values.
2. A 3x3 window: the band is staged from the uploaded shards, the output is in DRAM, the caller's tensor is left
   as it is.
3. The pinned splits of a host input, and the two cases the rule leaves to DRAM: no plan fits the L1 budget; the
   input is larger than the grid's L1.
"""

import importlib

import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    YOLO_PCC,
    check_model_call,
    expected_of,
    pcc,
    yolo_call,
)
from ttnn.operations._op_placement import memory_axes, on_host
from ttnn.operations.generated.conv2d import conv2d, conv2d_ksplit, conv2d_planes
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning

# the module: the package's `conv2d` attribute is the function
conv2d_module = importlib.import_module("ttnn.operations.generated.conv2d.conv2d")


def _check(got, expected, min_pcc=0.995):
    measured = pcc(got.double(), expected)
    assert measured > min_pcc, measured


def test_yolo_1x1_runs_ws2d_from_l1_shards(device, monkeypatch):
    """YOLOv8l's 1x1 from 320 to 128 channels at 160 x 160, the input on the host: uploaded into L1 shards of the
    plan's own clusters, split WS2D+WMC+FUSED2 on 25 x 1, two tile-rows x 4 channel tiles a NEO over a one-entry
    window, the 40-tile slice multicast in two shares with a bias injector; the values within the model's
    tolerance. In one session after tt-metal's softmax and before tt-metal's untilize of a tensor with negatives."""
    t = ttnn.from_torch(torch.randn(1, 1, 32, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
    seen = []
    plan_of = planning.plan_of
    monkeypatch.setattr(planning, "plan_of", lambda **kw: seen.append(plan_of(**kw)) or seen[-1])
    check_model_call(*yolo_call(device, 160, 160, 320, 128, 1), YOLO_PCC)
    plan = seen[-1]  # the plan the rule gave the call
    assert planning.split_of(plan) == "WS2D+WMC+FUSED2", plan.knobs()
    assert plan.geo.host_upload == artifacts.HOST_L1_SHARDS and plan.geo.source == "shard", plan.knobs()
    assert (plan.g_m, plan.g_n, plan.m_b, plan.n_b, plan.rounds_per_group) == (25, 1, 2, 4, 4), plan.knobs()
    assert plan.geo.row_entries == 1 and plan.mb2 and plan.wmc_shares == 2 and plan.wmc_bias_inject, plan.knobs()
    # cluster m holds the input rows of its own rounds: 4 rounds of 8 tile-rows of 32 positions
    assert plan.geo.in_shard_rows == 4 * 8 * 32 and plan.out_in_place, plan.knobs()
    neg = torch.randn(1, 1, 64, 64).to(torch.bfloat16)
    rm = ttnn.to_layout(ttnn.from_torch(neg, layout=ttnn.TILE_LAYOUT, device=device), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm).to(torch.bfloat16), neg)


def test_host_3x3_runs_ws2d_and_returns_in_dram(device, monkeypatch):
    """A host input under a 3x3 window: its band is staged from the L1 shards the op uploaded (WS2D), the output is
    interleaved in DRAM (as for every convolution whose input is not in L1 and that is not one matrix product), and
    the caller's host tensor is left as it is."""
    # PLANES takes this call where the rule may; this is the upload's own path, with PLANES off
    # (test_conv2d_planes.py has PLANES' rule).
    monkeypatch.setattr(conv2d_planes, "PLANES", False)
    arguments, x, weight, bias = yolo_call(device, 20, 20, 64, 64, 3, activation="relu")
    plan = planning.plan_of(**arguments)
    assert plan.geo.host_upload == artifacts.HOST_L1_SHARDS and planning.split_of(plan).startswith("WS2D")
    assert plan.out_dram, plan.knobs()
    seen = {}
    real = conv2d_module.create_program_artifacts

    def spy(*a, **k):
        seen["input"] = memory_axes(a[0])
        return real(*a, **k)

    monkeypatch.setattr(conv2d_module, "create_program_artifacts", spy)
    out = conv2d(**arguments)[0]
    assert seen["input"] == {"memory_config": "L1", "sharding": "height"}, seen
    assert memory_axes(out) == {"memory_config": "DRAM", "sharding": "interleaved"}
    assert on_host(arguments["input_tensor"])
    assert torch.equal(ttnn.to_torch(arguments["input_tensor"]).to(torch.bfloat16), x)
    _check(ttnn.to_torch(out), expected_of(arguments, x, weight, bias))


def test_pinned_splits_of_a_host_input(device):
    """A pinned split says where a host input goes: with WS2D the L1 shards, with BAND DRAM (nothing is
    dispatched)."""
    arguments, *_ = yolo_call(device, 40, 40, 128, 64, 1)
    assert planning.plan_of(**arguments).geo.host_upload == artifacts.HOST_L1_SHARDS
    band = planning.plan_of(split="BAND", **arguments)
    assert band.geo.host_upload == artifacts.HOST_DRAM and band.geo.source == "dram"
    assert band.knobs()["host_upload"] == artifacts.HOST_DRAM and planning.split_of(band).startswith("BAND")
    ws2d = planning.plan_of(split="WS2D", **arguments)
    assert ws2d.geo.host_upload == artifacts.HOST_L1_SHARDS and ws2d.geo.source == "shard"
    assert ws2d.knobs()["host_upload"] == artifacts.HOST_L1_SHARDS and planning.split_of(ws2d).startswith("WS2D")


def test_host_input_stays_in_dram_where_no_l1_plan_fits(device, monkeypatch, expect_error):
    """The rule with an L1 budget no plan with the input in L1 fits (the live budget stubbed to 0.9 MB): the host
    input goes to DRAM (BAND) and the call computes the reference's values; a pinned WS2D is refused by name."""
    # KSPLIT's plan of this call fits the stubbed budget (its input block, a 64-channel slice), so the rule would
    # keep the input in L1 there; this is the upload rule of the WS2D / BAND family, with KSPLIT off
    # (test_conv2d_ksplit.py has KSPLIT's rule).
    monkeypatch.setattr(conv2d_ksplit, "KSPLIT", False)
    arguments, x, weight, bias = yolo_call(device, 40, 40, 1024, 64, 1, seed=1)
    assert planning.plan_of(**arguments).geo.host_upload == artifacts.HOST_L1_SHARDS
    monkeypatch.setattr(artifacts, "host_l1_budget", lambda device: 900_000)
    plan = planning.plan_of(**arguments)
    assert plan.geo.host_upload == artifacts.HOST_DRAM and planning.split_of(plan).startswith("BAND"), plan.knobs()
    with expect_error(ValueError, "no WS2D plan fits"):
        planning.plan_of(split="WS2D", **arguments)
    _check(ttnn.to_torch(conv2d(**arguments)[0]), expected_of(arguments, x, weight, bias))


def test_host_input_larger_than_l1_is_left_to_dram(device):
    """640 x 640 x 256 bfloat16 (210 MB) is more than the grid's L1: the rule leaves it to DRAM (nothing is
    dispatched)."""
    grid = device.compute_with_storage_grid_size()
    assert 640 * 640 * 256 * 2 > grid.x * grid.y * ttnn.get_max_worker_l1_unreserved_size()
    arguments, *_ = yolo_call(device, 640, 640, 256, 64, 1)
    plan = planning.plan_of(**arguments)
    assert plan.geo.host_upload == artifacts.HOST_DRAM and planning.split_of(plan).startswith("BAND"), plan.knobs()
