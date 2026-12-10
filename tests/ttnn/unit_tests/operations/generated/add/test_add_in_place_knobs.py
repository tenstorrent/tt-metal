# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The in-place path's knobs, single-buffered DEST (IN_PLACE_FULL_DEST, 8-tile DEST groups with the 32-bit DEST) and
credit-only DM kernels of several threads (IN_PLACE_CREDIT_THREADS), on and off, across the compute kernel's in-place
chains: the FPU add with the packer's RELU (ResNet's residual into a), the vector unit's add (float32, UnpackToDest),
the operand-RELU element, a vector-unit chain on the sum, a number b, every sharding. The shards hold 64 tiles (16 per
NEO at C = 4), so a NEO's share spans two full-sync DEST groups.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import activated, pcc, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add import add_program_artifacts as P

RESNET = (1, 1, 49, 2048)  # 2 tile-rows x 64: two height shards of 64 tiles
KNOBS = {
    "default": {},
    "half_dest_credit1": {"full_dest": False, "credit_threads": 1},
    "full_dest_credit1": {"full_dest": True, "credit_threads": 1},
    "credit4": {"credit_threads": 4},  # lowered to fit the free harts
}
CASES = {
    "relu_sum": ((), ttnn.bfloat16, (("relu",), (), ())),
    "float32": ((), ttnn.float32, ((), (), ())),
    "operand_relus": ((), ttnn.bfloat16, ((), ("relu",), ("relu",))),
    "gelu_sum": ((), ttnn.bfloat16, (("gelu",), (), ())),
    "tanh_on_a": ((), ttnn.bfloat16, ((), ("tanh",), ())),
    "number": (0.75, ttnn.bfloat16, (("relu",), (), ())),
}


def _put(values, device, dtype, sharding="height"):
    return put(values, device, dtype, sharding)


def _check(got, want, dtype, loose):
    got, want = got.double(), want.double()
    if loose:  # a vector-unit activation: held to a PCC, as every fused activation other than RELU is
        assert pcc(got, want) >= 0.997
        return
    if dtype == ttnn.float32:
        assert torch.equal(got, want.float().double()), f"max diff {(got - want).abs().max()}"
        return
    want = want.to(torch.bfloat16).double()
    assert torch.allclose(got, want, rtol=2**-7, atol=1e-6), f"max diff {(got - want).abs().max()}"


@pytest.mark.parametrize("knobs", list(KNOBS))
@pytest.mark.parametrize("case", list(CASES))
def test_in_place_knobs(device, case, knobs):
    number, dtype, acts = CASES[case]
    torch.manual_seed(24)
    tdtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    ta = torch.randn(RESNET, dtype=tdtype)
    a = _put(ta, device, dtype)
    if number:
        b, tb = number, torch.tensor(number, dtype=tdtype)
    else:
        tb = torch.randn(RESNET, dtype=tdtype)
        b = _put(tb, device, dtype)
    _dispatch(
        a,
        b,
        a,
        default_compute_kernel_config(),
        P.core_set_for(device),
        regime="sharded_in_place",
        activations=acts,
        **KNOBS[knobs],
    )
    want = activated(activated(ta.double(), acts[1]) + activated(tb.double(), acts[2]), acts[0])
    loose = any(n != "relu" for lst in acts for n in lst)
    _check(ttnn.to_torch(a), want, dtype, loose)


@pytest.mark.parametrize("sharding", ["height", "width", "block"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_public_shardings(device, sharding, dtype):
    """The public call into a fresh result, each sharding, on a shape whose shards hold more than 4 tiles per NEO."""
    torch.manual_seed(24)
    shape = (1, 1, 256, 1024)  # 256 tiles
    tdtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    ta, tb = torch.randn(shape, dtype=tdtype), torch.randn(shape, dtype=tdtype)
    out = add(_put(ta, device, dtype, sharding), _put(tb, device, dtype, sharding))
    _check(ttnn.to_torch(out), ta.double() + tb.double(), dtype, False)


def test_residual_engages(device):
    """ResNet's residual into a runs in place with every ring borrowed and two-thread credits; DEST stays
    double-buffered (IN_PLACE_FULL_DEST is False; full_dest=True still selects it)."""
    ta = torch.randn(RESNET, dtype=torch.bfloat16)
    a, b = _put(ta, device, ttnn.bfloat16), _put(ta, device, ttnn.bfloat16)
    cfg = default_compute_kernel_config()
    assert P.select_regime("none", (a, b, a), P.core_set_for(device)) == "sharded_in_place"
    group = P.shard_group(a, b, a)
    assert set(group.borrowed) == {"a", "b", "out"} and group.tiles == 64
    plan = P.sharded_thread_plan(group.tiles, None, (("relu",), (), ()))
    assert plan[1] == 4
    sync = P.in_place_sync_tiles(group, plan[1])
    assert sync == 16 and not P.in_place_full_dest(sync, cfg) and P.in_place_full_dest(sync, cfg, full_dest=True)
    _, kernel_threads = P.sharded_kernel_threads(group, plan, (), P.in_place_credit_threads(sync, cfg))
    assert kernel_threads == {"reader_a": 2, "reader_b": 2, "writer": 2}
    # a share of one half-DEST group keeps double buffering and one-thread credits
    assert not P.in_place_full_dest(4, cfg) and P.in_place_credit_threads(4, cfg) == 1


def test_one_device_session(device):
    """Into a with the knobs on, after another program and before a tt-metal one, in one device session."""
    torch.manual_seed(24)
    x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT))
    ta, tb = torch.randn(RESNET, dtype=torch.bfloat16), torch.randn(RESNET, dtype=torch.bfloat16)
    a, b = _put(ta, device, ttnn.bfloat16), _put(tb, device, ttnn.bfloat16)
    add(a, b, output_tensor=a, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
    rm = ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
    _check(ttnn.to_torch(rm), torch.relu(ta.double() + tb.double()), ttnn.bfloat16, False)
