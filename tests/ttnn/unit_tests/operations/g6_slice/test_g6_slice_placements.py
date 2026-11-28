# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: L1 placements (l1_interleaved, l1_width_sharded / shard_gather) and device-resident begins
(device_begin_copy). Graded by the golden harness's own run_scenario (bit-exact, out's placement == x's).

Beyond the production cells: width-sharded column begins inside one shard and across shards (remote shard
reads), a row begin inside a tile on a sharded input, a partial last output shard, and the device form on
the last dim, on a leading dim, on ROW_MAJOR, and with a begin beyond the clamp.
"""

import pytest
import ttnn

from eval.golden_tests.g6_slice.feature_spec import CASES, host_scenario
from eval.golden_tests.g6_slice.helpers import run_scenario
from ttnn.operations.g6_slice import describe_plan, g6_slice

SHARD_36 = {"grid": ((0, 0, 10, 2), (0, 3, 2, 3)), "shape": (32, 256), "orientation": "ROW_MAJOR"}


def _sharded(label, shape, starts, ends, shard=SHARD_36):
    s = host_scenario(label, shape, starts, ends, memory="l1_width_sharded")
    s["shard"] = shard
    return s


def _device(label, shape, layout, slice_dim, num_devices, begin):
    out_shape = list(shape)
    out_shape[slice_dim] //= num_devices
    return {
        "id": label,
        "model": "rule",
        "shape": tuple(shape),
        "dtype": ttnn.bfloat16,
        "layout": layout,
        "memory": "dram_interleaved",
        "shard": None,
        "begins_source": "device_tensor",
        "starts": None,
        "ends": None,
        "steps": None,
        "slice_dim": slice_dim,
        "num_devices": num_devices,
        "begin_index": begin,
        "out_shape": tuple(out_shape),
    }


L1_INTERLEAVED = [1145, 1152, 1713, 1922, 1923, 1924, 1928, 1930, 1936, 1940, 1942, 1944]


@pytest.mark.parametrize("case_id", L1_INTERLEAVED)
def test_l1_interleaved(device, case_id):
    run_scenario(CASES[case_id], device=device, op=g6_slice)


SHARDED = [
    CASES[1153],
    CASES[1721],
    _sharded("col64_in_shard", (1, 1, 32, 9216), (0, 0, 0, 64), (1, 1, 32, 8256)),
    _sharded("col256_cross_shard", (1, 1, 16, 9216), (0, 0, 0, 256), (1, 1, 16, 9216)),
    _sharded("col40_realign", (1, 1, 32, 9216), (0, 0, 0, 40), (1, 1, 32, 4136)),
    _sharded("row5_runs", (1, 1, 32, 9216), (0, 0, 5, 512), (1, 1, 20, 8704)),
    _sharded("partial_last_shard", (1, 1, 32, 9216), (0, 0, 0, 0), (1, 1, 32, 8800)),
]


@pytest.mark.parametrize("scenario", SHARDED, ids=lambda s: str(s["id"]))
def test_l1_width_sharded(device, scenario):
    run_scenario(scenario, device=device, op=g6_slice, extras={"repeat": 2})


def test_width_sharded_out_is_new_tensor(device):
    run_scenario(CASES[1153], device=device, op=g6_slice, extras={"check_new_tensor": True})


def test_width_sharded_core_set_is_output_shard_owners(device):
    s = CASES[1153]
    x = ttnn.from_torch(
        __import__("torch").zeros(s["shape"], dtype=__import__("torch").bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=__import__("eval.golden_tests.g6_slice.helpers", fromlist=["x"]).build_memory_config(s, device),
    )
    plan = describe_plan(x, list(s["starts"]), list(s["ends"]))
    assert plan["num_cores"] == 34  # 8704 / 256 output shards
    assert plan["cb_depth"] == 1 and plan["num_blocks_max"] == 1  # one block = the whole output shard


DEVICE_FORM = [
    (CASES[189], [17, 170]),
    (CASES[224], [17, 170]),
    (_device("last_dim", (1, 2, 64, 1024), ttnn.TILE_LAYOUT, 3, 4, 300), [300, 33, 0]),
    (_device("lead_dim", (64, 2, 32, 64), ttnn.TILE_LAYOUT, 0, 2, 40), [40, 0]),
    (_device("rm_rows", (1, 224, 320), ttnn.ROW_MAJOR_LAYOUT, 1, 7, 100), [100, 170]),
    (_device("rm_last_dim", (2, 8, 256), ttnn.ROW_MAJOR_LAYOUT, 2, 4, 130), [130, 31]),
]


@pytest.mark.parametrize("scenario,begins", DEVICE_FORM, ids=lambda v: str(v["id"]) if isinstance(v, dict) else "")
def test_device_tensor_begins(device, scenario, begins):
    run_scenario(scenario, device=device, op=g6_slice, extras={"begin_values": begins})


def test_device_begin_is_clamped_inside_x(device):
    # starts[1] = 1000 is beyond N_1 - L = 192: the op clamps to rows 192..223 (never reads outside x).
    import torch

    from eval.golden_tests.g6_slice.helpers import _begins_tensor

    torch.manual_seed(0)
    tx = torch.randn(1, 224, 5120).to(torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    starts = _begins_tensor([0, 1000, 0], device)
    out = ttnn.to_torch(g6_slice(x, starts, starts, slice_dim=1, num_devices=7))
    assert torch.equal(out, tx[:, 192:224, :])
