# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The resident regime of matmul (`resident`): a shard consumed, or a result shard filled, in place.

When an operand's shard grid is the unit -> cluster map (a height-sharded `a` cuts M, a width-sharded `b` cuts N),
cluster i owns the units of shard i and its ring is that L1 shard itself (`borrowed_from`): nothing is read for it.
The writer twin: a height- or width-sharded result whose shards are the clusters' blocks is packed straight into
its shard, and nothing is stored. A K-cut shard (width-sharded `a`, height-sharded `b`) stays on the accessor path.

`local=True` pins the regime (a planning knob of `create_program_artifacts`), `local=False` excludes it; without it
the op picks.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    allocate,
    put,
    read,
    read_untilized,
    reference,
    run_program,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import blocking

H, W = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH

# id -> (a's shape, where a lives, b's shape, where b lives, where the result goes, the resident set the regime
# takes). A sharded tensor is (strategy, shard shape, n): its shards on the first n cores row-wise over the device
# grid, the cores the units are dealt to.
CASES = {
    # a height-sharded on 4 cores (one M tile row each), b in DRAM: in0 is a's shard
    "a_height": ((1, 1, 128, 128), (H, (32, 128), 4), (1, 1, 128, 96), None, None, {"a"}),
    # two M tile rows a shard, several units a cluster (2 row blocks x 3 column blocks of 1 x 1 at sub_block (1, 1))
    "a_height_2rows": ((1, 1, 128, 64), (H, (64, 64), 2), (1, 1, 64, 96), None, None, {"a"}),
    # a batch of a folded into M, its rows dealt to 8 cores
    "a_height_batch": ((2, 4, 32, 64), (H, (32, 64), 8), (1, 1, 64, 128), None, None, {"a"}),
    # b width-sharded on 3 cores (one N tile column each): in1 is b's shard
    "b_width": ((1, 1, 64, 128), None, (1, 1, 128, 96), (W, (128, 32), 3), None, {"b"}),
    "b_width_2cols": ((1, 1, 96, 64), None, (1, 1, 64, 256), (W, (64, 64), 4), None, {"b"}),
    # a and the result height-sharded alike: in0 and out are both shards
    "a_out_height": ((1, 1, 64, 128), (H, (32, 128), 2), (1, 1, 128, 96), None, (H, (32, 96), 2), {"a", "out"}),
    # b and the result width-sharded alike
    "b_out_width": ((1, 1, 64, 64), None, (1, 1, 64, 128), (W, (64, 32), 4), (W, (64, 32), 4), {"b", "out"}),
    # Llama's call: a width-sharded (K cut: read through its accessor), the result width-sharded in place
    "llama_out": ((1, 1, 32, 64), (W, (32, 32), 2), (1, 1, 64, 128), None, (W, (32, 64), 2), {"out"}),
    # a result height-sharded, two M tile rows a shard (two units of 1 x 3 packed in page order)
    "out_height_2rows": ((1, 1, 128, 64), None, (1, 1, 64, 96), None, (H, (64, 96), 2), {"out"}),
}


def _where(spec):
    return ttnn.DRAM_MEMORY_CONFIG if spec is None else sharded_memory_config(*spec)


def _run(device, case, **knobs):
    shape_a, where_a, shape_b, where_b, where_out, _ = CASES[case]
    torch.manual_seed(3)
    ta, tb = torch.randn(shape_a, dtype=torch.bfloat16), torch.randn(shape_b, dtype=torch.bfloat16)
    a = put(ta, device, memory_config=_where(where_a))
    b = put(tb, device, memory_config=_where(where_b))
    expected = reference(ta, tb)
    out = allocate(device, expected.shape, memory_config=_where(where_out))
    run_program(a, b, out, **knobs)
    return a, b, out, expected


@pytest.mark.parametrize("case", list(CASES))
def test_resident_pinned(device, case):
    """The regime pinned: the resident set is the one the case expects, and the product is right."""
    a, b, out, expected = _run(device, case, local=True)
    k = blocking(a, b, out, False, local=True)
    assert set(k["resident"]) == CASES[case][5]
    assert k["threads"] == (1, 1, 1)
    assert_with_pcc(expected, read(out), 0.999)


@pytest.mark.parametrize("case", ["a_height", "b_out_width", "llama_out"])
def test_resident_then_tt_metal_program(device, case):
    """The regime in one device session with another program before it and one of tt-metal's after it: the reader
    credits its resident ring explicitly and hands its tag register back."""
    _run(device, "a_height_2rows", local=False)
    a, b, out, expected = _run(device, case, local=True)
    assert_with_pcc(expected, read_untilized(out), 0.999)
    # and the op again after tt-metal's program, on its own operands
    a2, b2, out2, expected2 = _run(device, case, local=True)
    assert_with_pcc(expected2, read(out2), 0.999)


def test_k_cut_shards_stay_on_the_accessor_path(device, expect_error):
    """A width-sharded a and a height-sharded b cut K: no layout of the resident regime serves them."""
    torch.manual_seed(5)
    a = put(
        torch.randn(1, 1, 64, 128, dtype=torch.bfloat16), device, memory_config=sharded_memory_config(W, (64, 32), 4)
    )
    b = put(
        torch.randn(1, 1, 128, 96, dtype=torch.bfloat16), device, memory_config=sharded_memory_config(H, (32, 96), 4)
    )
    out = allocate(device, (1, 1, 64, 96))
    assert not blocking(a, b, out, False)["resident"]
    with expect_error(ValueError, "no operand or result shard can be consumed in place"):
        blocking(a, b, out, False, local=True)


def test_public_op_llama_then_to_layout(device):
    """Llama's call through the public op (the op picks its plan), then tt-metal's to_layout of the sharded result."""
    torch.manual_seed(11)
    ta, tb = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16), torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    a = put(ta, device, memory_config=sharded_memory_config(W, (32, 32), 2))
    b = put(tb, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = matmul(a, b, memory_config=sharded_memory_config(W, (32, 64), 2), dtype=ttnn.bfloat16)
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert_with_pcc(reference(ta, tb), read_untilized(out), 0.999)


# The op's own pick (no knob): the resident regime where a resident operand saves the shard reads, not where the
# result alone would be resident (Llama's call: halving the clusters costs more than the store saves), nor where a
# cluster's b strip outgrows what it saves (128 x 512 . 512 x 256, a on 4 shards). The batch of a on 8 shards (one
# tile row each, K = 2 tiles) is a small call that takes the lean regime's two strip readers instead (no resident
# operand).
PICKS = {
    "a_out_height": {"a", "out"},
    "a_height_batch": set(),
    "b_width": {"b"},
    "llama_out": set(),
    "a_wide_b": set(),
}
CASES["a_wide_b"] = ((1, 1, 128, 512), (H, (32, 512), 4), (1, 1, 512, 256), None, None, {"a"})


@pytest.mark.parametrize("case", list(PICKS))
def test_chooser_picks(device, case):
    a, b, out, expected = _run(device, case)
    assert set(blocking(a, b, out, False)["resident"]) == PICKS[case]
    assert_with_pcc(expected, read(out), 0.999)
