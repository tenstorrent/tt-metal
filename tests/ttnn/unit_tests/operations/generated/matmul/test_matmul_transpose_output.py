# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of matmul's `transpose_a` (the first operand taken transposed over its last two dimensions) and of its
`optional_output_tensor` (a tensor of the caller's that receives the result).

  - transpose_a on every regime and knob the path has: one K-chunk (no spill) and several (partial sums spilled
    between chunks), C = 4 with units larger than a tile (stride-scaled indices into the NEO's own rings), the
    shared regime's strips and the multicast regime's, a broadcast b folding a's images into M, a ragged K whose
    padding holds NaN;
  - transpose_a on a matrix-vector product (a's stored tile is the transpose the matmul's in1 needs);
  - that the result really is the caller's tensor, and the calls refused: an output tile beside the tensor, and a
    tensor of another shape, dtype or memory config;
  - the transposed path in one device session with other programs, before one of tt-metal's own.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate_result,
    check,
    put,
    random_operands,
    read,
    reference,
    run_program,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import THREAD_PLAN, blocking


def _check(got, ta, tb):
    """A result against the product of the transposed a and b."""
    check(got, reference(ta, tb, transpose_a=True), 0.998)


# a is stored [..., K, M].
SHAPES = {
    "128x64": ((1, 1, 128, 64), (1, 1, 128, 32)),
    "batched": ((2, 4, 64, 32), (2, 4, 64, 32)),
    "ragged": ((1, 1, 50, 17), (1, 1, 50, 47)),
    "rank3": ((5, 256, 256), (5, 256, 64)),
    "broadcast_b": ((2, 3, 64, 96), (64, 128)),  # a's six images fold into M
    "rank2_long_k": ((1024, 64), (1024, 64)),
    "ragged_mkn": ((157, 101), (157, 233)),
    "mv_rank3": ((2, 64, 32), (64,)),  # A [2, 32, 64] x v[64]
    "mv_ragged": ((40, 70, 96), (70,)),  # A [40, 96, 70] x v[70]: H > 1, K padded
}


@pytest.mark.parametrize("pad_value", [None, float("nan")], ids=["zero_pad", "nan_pad"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_transpose_a(device, name, pad_value):
    """The public op. With a padded K the padding holds NaN: the padding of a tile must add nothing to a sum."""
    sa, sb = SHAPES[name]
    ta, tb, a, b = random_operands(device, sa, sb, pad_value=pad_value)
    _check(read(matmul(a, b, transpose_a=True)), ta, tb)


def _run(a, b, **knobs):
    """The op's program for the transposed a with these planning knobs pinned: (the plan, the result)."""
    out = allocate_result(a, b, transpose_a=True)
    k = blocking(a, b, out, False, transpose_a=True, **knobs)
    return k, read(run_program(a, b, out, HIFI4, transpose_a=True, **knobs))


# (a [K, M], b [K, N], knobs, what the knobs must give: (staged, num_k_blocks > 1, regime))
KNOBS = {
    "one_chunk": ((1, 1, 128, 64), (1, 1, 128, 64), {"k_block_tiles": 4, "shared": False}, (True, False, "per_neo")),
    "four_chunks": ((1, 1, 256, 64), (1, 1, 256, 64), {"k_block_tiles": 2, "shared": False}, (True, True, "per_neo")),
    "c4_sub_2x2_spill": (
        (1, 1, 256, 128),
        (1, 1, 256, 128),
        {"threads": THREAD_PLAN, "sub_block": (2, 2), "k_block_tiles": 2},
        (True, True, "per_neo"),
    ),
    "c4_sub_4x2_one_chunk": (
        (1, 1, 128, 256),
        (1, 1, 128, 128),
        {"threads": THREAD_PLAN, "sub_block": (4, 2), "k_block_tiles": 4},
        (True, False, "per_neo"),
    ),
    "c4_padded_rounds": (
        (1, 1, 128, 96),
        (1, 1, 128, 64),
        {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (1, 1)},
        (True, True, "per_neo"),
    ),
    "shared": ((1, 1, 256, 128), (1, 1, 256, 256), {"shared": (2, 2), "threads": (2, 4, 2)}, (True, True, "shared")),
    # the multicast regime with a's strips multicast to every cluster (GM = 1): the transposed a's pages through the
    # strip reader
    "mcast_shared_a": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {"mcast": (1, 4), "sub_block": (1, 1)},
        (True, True, "mcast"),
    ),
    "ragged_k_spill": (
        (1, 1, 100, 64),
        (1, 1, 100, 64),
        {"k_block_tiles": 1, "threads": THREAD_PLAN},
        (True, True, "per_neo"),
    ),
}


@pytest.mark.parametrize("name", list(KNOBS))
def test_transpose_a_knobs(device, name):
    sa, sb, knobs, (staged, spills, regime) = KNOBS[name]
    ta, tb, a, b = random_operands(device, sa, sb, pad_value=float("nan"))
    k, got = _run(a, b, **knobs)
    assert (k["staged"], k["num_k_blocks"] > 1) == (staged, spills)
    assert {"per_neo": (False, None), "shared": (True, None), "mcast": (True, True)}[regime] == (
        k["shared"],
        k["mcast"] is not None or None,
    )
    _check(got, ta, tb)


def test_tag_threads_every_neo_transposes(device):
    """Under (4, 4, 2), odd NEOs add every product twice: the result shows which NEO computed which unit, so all
    four ran their own transposes and spills."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 128), (1, 1, 128, 32))
    out = allocate_result(a, b, transpose_a=True)
    knobs = {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (1, 1), "k_block_tiles": 2}
    got = read(run_program(a, b, out, HIFI4, transpose_a=True, tag_threads=True, **knobs))
    expected = reference(ta, tb, transpose_a=True)
    for m in range(4):  # unit m (one output tile row) is NEO m's
        rows = slice(32 * m, 32 * m + 32)
        assert_with_pcc(expected[..., rows, :] * (2 if m % 2 else 1), got[..., rows, :], 0.998)
        assert torch.allclose(got[..., rows, :], expected[..., rows, :] * (2 if m % 2 else 1), atol=0.5, rtol=0.05)


# --- optional_output_tensor: the tensor that receives the result ---


def _into(device, shape, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return put(torch.full(shape, float("nan")), device, dtype, memory_config)


@pytest.mark.parametrize("where", ["dram", "l1", "l1_width_sharded", "l1_height_sharded"])
def test_result_into_the_callers_tensor(device, where):
    ta, tb, a, b = random_operands(device, (1, 1, 64, 128), (1, 1, 128, 96))
    shape = (1, 1, 64, 96)
    config = {
        "dram": ttnn.DRAM_MEMORY_CONFIG,
        "l1": ttnn.L1_MEMORY_CONFIG,
        "l1_width_sharded": sharded_memory_config(ttnn.ShardStrategy.WIDTH, (64, 32), (3, 1)),
        "l1_height_sharded": sharded_memory_config(ttnn.ShardStrategy.HEIGHT, (32, 96), (2, 1)),
    }[where]
    into = _into(device, shape, memory_config=config)
    got = matmul(a, b, optional_output_tensor=into)
    assert got.buffer_address() == into.buffer_address()
    assert got.memory_config() == config
    theirs = read(into)
    assert torch.equal(theirs, read(got))
    assert_with_pcc(reference(ta, tb), theirs, 0.998)


def test_transpose_a_into_tensor_with_reuse_config(device):
    """The Reuse test of tt-metal's Quasar matmul: a transposed a, a 4 x 4 Reuse config and a tensor that receives
    the result."""
    ta, tb, a, b = random_operands(device, (5, 256, 256), (5, 256, 64))
    into = _into(device, (5, 256, 64))
    config = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=1,
        per_core_N=2,
    )
    got = matmul(a, b, transpose_a=True, program_config=config, optional_output_tensor=into)
    assert got.buffer_address() == into.buffer_address()
    _check(read(into), ta, tb)


def test_into_tensor_rejections(device, expect_error):
    """An output tile beside the tensor, and a tensor of another shape, dtype or memory config."""
    _, _, a, b = random_operands(device, (1, 1, 32, 64), (1, 1, 64, 128))
    right = _into(device, (1, 1, 32, 128))
    with expect_error(ValueError, "matmul: output_tile and optional_output_tensor are mutually exclusive"):
        matmul(a, b, output_tile=ttnn.Tile((32, 32)), optional_output_tensor=right)
    with expect_error(ValueError, "matmul: optional_output_tensor has shape"):
        matmul(a, b, optional_output_tensor=_into(device, (1, 1, 32, 64)))
    with expect_error(ValueError, "matmul: optional_output_tensor has dtype"):
        matmul(a, b, dtype=ttnn.bfloat16, optional_output_tensor=_into(device, (1, 1, 32, 128), ttnn.float32))
    with expect_error(ValueError, "memory_config names"):
        matmul(a, b, memory_config=ttnn.L1_MEMORY_CONFIG, optional_output_tensor=right)
    # The transposed shape is the one that counts: a stored [64, 32] is [32, 64] transposed.
    _, _, a_t, _ = random_operands(device, (1, 1, 64, 32), (1, 1, 64, 128))
    with expect_error(ValueError, "matmul: optional_output_tensor has shape"):
        matmul(a_t, b, transpose_a=True, optional_output_tensor=_into(device, (1, 1, 64, 128)))
    assert matmul(a_t, b, transpose_a=True, optional_output_tensor=right).buffer_address() == right.buffer_address()


def test_transpose_a_in_one_device_session(device):
    """The transposed path after another program and before tt-metal's own untilize, in one session."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 64), (1, 1, 128, 96))
    _check(read(matmul(a, b, transpose_a=True)), ta, tb)
    first = matmul(a, b, transpose_a=True)
    plain = matmul(put(ta.transpose(-2, -1).contiguous(), device), b)
    rm = ttnn.to_layout(first, ttnn.ROW_MAJOR_LAYOUT)
    _check(read(rm), ta, tb)
    _check(read(plain), ta, tb)
