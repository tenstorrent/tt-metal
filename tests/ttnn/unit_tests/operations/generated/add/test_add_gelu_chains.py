# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the host chooses for a call with a fused GELU, the heaviest of the vector-unit activations.

1. NARROW_LAST_GELU: a GELU that ends the sum's list of a result narrower than float32 is the 16-bit GELU (id 7);
   anywhere else (on an operand, before another activation, into float32) the GELU of the DEST's width (id 3).
2. HEAVY_CHAIN_THREAD_PLAN: a DRAM-bound call with a GELU in any list runs C = 4 (lowered to the busiest cluster's
   tiles); every other chain keeps THREAD_PLAN; the sharded plan lowers C to a tile per NEO for a GELU.
3. The narrow GELU's values: within one bfloat16 rounding of the float64 GELU of the sum, like the wide one, into
   bfloat16 and into an MX result; and every element written under the heavy plan (sentinel-filled output) on the
   stream, a broadcast, a number operand and a shard.
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, activated, pcc, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add import add_program_artifacts as P
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config

GELU = [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU)]


def _gelu(x):
    return activated(x, ("gelu",))


def _put(t, device, word="DRAM", dtype=ttnn.bfloat16):
    return put(t, device, dtype, word)


def test_narrow_gelu_defines():
    bf16, f32, mx = (SimpleNamespace(dtype=d) for d in (ttnn.bfloat16, ttnn.float32, ttnn.mxfp8_e4m3))
    assert P.activation_defines((("gelu",), (), ()), bf16) == {"ADD_ACTS_SUM": "7"}
    assert P.activation_defines((("tanh", "gelu"), (), ()), mx) == {"ADD_ACTS_SUM": "4,7"}
    assert P.activation_defines((("gelu",), (), ()), f32) == {"ADD_ACTS_SUM": "3"}
    assert P.activation_defines((("gelu", "square"), ("gelu",), ()), bf16) == {"ADD_ACTS_SUM": "3,6", "ADD_ACTS_A": "3"}
    assert P.activation_defines((("gelu",), (), ())) == {"ADD_ACTS_SUM": "3"}  # no result given: the wide GELU


def test_heavy_plan(device):
    a, b, out = (_put(torch.zeros(1, 2, 33600), device) for _ in range(3))
    assert P.heavy_chain(((), ("gelu",), ())) and not P.heavy_chain((("silu", "tanh"), (), ()))
    assert not P.heavy_chain(None)
    assert P.thread_plan_for((a, b, out), 33, ((), (), ())) == P.THREAD_PLAN
    assert P.thread_plan_for((a, b, out), 33, (("sigmoid",), ("silu",), ())) == P.THREAD_PLAN
    assert P.thread_plan_for((a, b, out), 33, (("gelu",), (), ())) == P.HEAVY_CHAIN_THREAD_PLAN
    assert P.thread_plan_for((a, b, out), 3, ((), ("gelu",), ()))[1] == 2  # a tile per NEO
    assert P.thread_plan_for((a, b, out), 1, ((), (), ("gelu",)))[1] == 1
    assert P.sharded_thread_plan(4, None, (("gelu",), (), ()))[1] == 4
    assert P.sharded_thread_plan(6, None, (("gelu",), (), ()))[1] == 2  # a divisor of the shard's tiles
    assert P.sharded_thread_plan(4, None, ((), (), ()))[1] == 1  # unchanged without a GELU


@pytest.mark.parametrize("out_dtype", [None, ttnn.mxfp8_e4m3], ids=["bf16", "mxfp8_e4m3"])
@pytest.mark.parametrize("narrow", [True, False], ids=["narrow", "wide"])
def test_narrow_gelu_values(device, monkeypatch, narrow, out_dtype):
    monkeypatch.setattr(P, "NARROW_LAST_GELU", narrow)
    torch.manual_seed(3)
    shape = (1, 2, 2000)  # GELU's regions: inputs spread over [-8, 8]
    ta, tb = (torch.randn(shape) * 3).to(torch.bfloat16), (torch.randn(shape) * 3).to(torch.bfloat16)
    got = ttnn.to_torch(add(_put(ta, device), _put(tb, device), activations=GELU, dtype=out_dtype)).double()
    expected = _gelu(ta.double() + tb.double())
    measured = pcc(got, expected)
    if out_dtype is None:
        # one bfloat16 rounding of the float64 GELU (a relative 2^-7 at most), where the value is not tiny
        big = expected.abs() > 1e-2
        rel = ((got - expected).abs() / expected.abs())[big].max().item()
        assert rel <= 2.0**-7, f"relative error {rel:.3g}"
        assert measured >= 0.99999, measured
    else:
        assert measured >= 0.999, measured


CASES = {
    "stream_33": ((1, 2, 33600), None, "DRAM"),  # 33 tiles per cluster: (1,4,1)
    "stream_3": ((1, 1, 96, 1024), None, "DRAM"),  # 96 tiles: 3 per cluster, C = 2
    "row_broadcast": ((2, 4, 128, 512), (2, 4, 1, 512), "DRAM"),
    "number": ((1, 1, 2048, 256), (), "DRAM"),
    "height_shard": ((1, 1, 64, 128), None, "height"),  # 4 tiles per shard: C = 4 in place
}


@pytest.mark.parametrize("on", ["sum", "a"])
@pytest.mark.parametrize("case", list(CASES))
def test_every_tile_written_under_the_heavy_plan(device, case, on):
    a_shape, b_shape, word = CASES[case]
    torch.manual_seed(4)
    ta = torch.randn(a_shape).to(torch.bfloat16)
    a = _put(ta, device, word)
    if b_shape == ():
        b, tb_val = 0.75, torch.tensor(0.75, dtype=torch.float64)
    else:
        tb = torch.randn(b_shape if b_shape else a_shape).to(torch.bfloat16)
        b, tb_val = _put(tb, device, word), tb.double()
    out_shape = torch.broadcast_shapes(tuple(a_shape), tuple(tb_val.shape))
    out = _put(torch.full(out_shape, SENTINEL), device, word)
    acts = (("gelu",), (), ()) if on == "sum" else ((), ("gelu",), ())
    config, core_set = default_compute_kernel_config(), P.core_set_for(device)
    _dispatch(a, b, out, config, core_set, activations=acts)
    got = ttnn.to_torch(out).double()
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    x = ta.double()
    expected = _gelu(x + tb_val) if on == "sum" else _gelu(x) + tb_val
    assert pcc(got, expected) >= 0.997
