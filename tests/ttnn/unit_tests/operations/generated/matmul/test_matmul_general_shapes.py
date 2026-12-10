# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The shapes tt-metal's general matmul (`ttnn.matmul`) is tested on, beyond the Quasar matmul's.

- transpose_b: b's stored tile (n, k) for the product's (k, n), transposed by the matmul unpacker, on every
  regime the reader has (the per-NEO regime with explicit and with implicit sync, the shared regime's strips, the
  multicast regime's strips, the staged transposed-a path), with a ragged K whose padding holds NaN;
- a vector a (vector_matrix: b^T a on the matrix-vector path) and the dot product, with a ragged K and NaN padding,
  and a b whose batch dimension becomes the result's tile rows (H > 1);
- ranks 5 and 6;
- an operand with a dimension of 0: zeros, from the zero-fill program, in DRAM and L1, and a result with no
  elements;
- these paths in one device session with other programs, before one of tt-metal's own.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    allocate,
    check,
    put,
    random_operands,
    read,
    read_untilized,
    reference,
    run_program,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import THREAD_PLAN, blocking, operand_roles


def _check(got, expected, pcc=0.998):
    """`check`, except for a dot product: one element has no correlation, so it is compared by value."""
    if expected.numel() != 1:
        return check(got, expected, pcc)
    assert list(got.shape) == list(expected.shape), (list(got.shape), list(expected.shape))
    assert torch.isfinite(got).all()
    x, y = got.double().flatten(), expected.double().flatten()
    assert torch.allclose(x, y, rtol=0.02, atol=0.05 * max(1.0, float(y.abs().max()))), (x, y)


# (a, b, transpose_a, transpose_b): transpose_b, a vector a, the dot product and ranks 5 and 6 on aligned shapes,
# then ragged and batched variants.
SHAPES = {
    "tb": ((1, 1, 32, 64), (1, 1, 128, 64), False, True),
    "tb_rank2_ragged_n": ((32, 64), (47, 64), False, True),
    "ta_tb_batched": ((2, 4, 64, 32), (2, 4, 96, 64), True, True),
    "tb_ragged_k": ((1, 1, 64, 50), (1, 1, 96, 50), False, True),
    "tb_broadcast_b": ((2, 3, 64, 128), (96, 128), False, True),
    "ta_tb_ragged": ((1, 1, 50, 17), (1, 1, 47, 50), True, True),
    "vm": ((64,), (64, 32), False, False),
    "vm_ragged": ((50,), (50, 47), False, False),
    "vm_rank4": ((64,), (1, 1, 64, 32), False, False),
    "vm_transposed_b": ((70,), (96, 70), False, True),
    "dot": ((64,), (64,), False, False),
    "dot_ragged": ((50,), (50,), False, False),
    "dot_long": ((4096,), (4096,), False, False),
    "rank5_single": ((1, 1, 1, 32, 64), (1, 1, 1, 64, 32), False, False),
    "rank5_batched": ((2, 1, 2, 32, 64), (2, 1, 2, 64, 32), False, False),
    "rank5_broadcast_b": ((2, 3, 1, 32, 64), (64, 32), False, False),
    "rank6_single": ((1, 1, 1, 1, 32, 64), (1, 1, 1, 1, 64, 32), False, False),
}


@pytest.mark.parametrize("pad_value", [None, float("nan")], ids=["zero_pad", "nan_pad"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_general_shapes(device, name, pad_value):
    """The public op. A padded K's padding holds NaN in the second run: it must add nothing."""
    sa, sb, transpose_a, transpose_b = SHAPES[name]
    ta, tb, a, b = random_operands(device, sa, sb, 0, pad_value)
    got = read(matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b))
    _check(got, reference(ta, tb, transpose_a, transpose_b))


def _run(ta, tb, a, b, transpose_a=False, transpose_b=False, **knobs):
    """The op's program with these planning knobs: (its blocking, the result on the host)."""
    out = allocate(a.device(), list(reference(ta, tb, transpose_a, transpose_b).shape))
    ra, rb, rta, rtb, _ = operand_roles(a, b, transpose_a, transpose_b)
    k = blocking(ra, rb, out, False, transpose_a=rta, transpose_b=rtb, **knobs)
    return k, read(run_program(a, b, out, transpose_a=transpose_a, transpose_b=transpose_b, **knobs))


# transpose_b on every regime and knob of the matrix path: (a, b [N, K], transpose_a, knobs, regime)
KNOBS = {
    "per_neo_c1": ((1, 1, 64, 256), (1, 1, 64, 256), False, {"shared": False, "k_block_tiles": 2}, "per_neo"),
    "per_neo_c4_sub_2x2": (
        (1, 1, 256, 128),
        (1, 1, 128, 128),
        False,
        {"threads": THREAD_PLAN, "sub_block": (2, 2), "k_block_tiles": 2},
        "per_neo",
    ),
    "per_neo_ragged_k_c4": (
        (1, 1, 128, 100),
        (1, 1, 64, 100),
        False,
        {"threads": THREAD_PLAN, "k_block_tiles": 1, "max_clusters": 1},
        "per_neo",
    ),
    "shared": ((1, 1, 128, 256), (1, 1, 256, 256), False, {"shared": (2, 2), "threads": (2, 4, 2)}, "shared"),
    "mcast": ((1, 1, 256, 256), (1, 1, 256, 256), False, {"mcast": (1, 4), "sub_block": (1, 1)}, "mcast"),
    "mcast_shared_b": ((1, 1, 256, 256), (1, 1, 256, 256), False, {"mcast": (4, 1), "sub_block": (1, 1)}, "mcast"),
    "staged_spill": (
        (1, 1, 256, 64),
        (1, 1, 128, 256),
        True,
        {"threads": THREAD_PLAN, "sub_block": (1, 2), "k_block_tiles": 2},
        "per_neo",
    ),
}


@pytest.mark.parametrize("name", list(KNOBS))
def test_transpose_b_knobs(device, name):
    sa, sb, transpose_a, knobs, regime = KNOBS[name]
    ta, tb, a, b = random_operands(device, sa, sb, 0, float("nan"))
    k, got = _run(ta, tb, a, b, transpose_a=transpose_a, transpose_b=True, **knobs)
    assert {"per_neo": (False, False), "shared": (True, False), "mcast": (True, True)}[regime] == (
        k["shared"],
        k["mcast"] is not None,
    )
    _check(got, reference(ta, tb, transpose_a, True))


# A vector a against a batch of b, through the op's program: b's dim -3 is the result's tile rows (H > 1, the
# matrix-vector path's row tiles built by the reader).
VECTOR_A_BATCHED_B = {
    "vm_batched_h": ((70,), (2, 40, 70, 96), False),
    "vm_batched_transposed_b": ((70,), (3, 96, 70), True),
}


@pytest.mark.parametrize("name", list(VECTOR_A_BATCHED_B))
def test_vector_a_batched_b_program(device, name):
    sa, sb, transpose_b = VECTOR_A_BATCHED_B[name]
    ta, tb, a, b = random_operands(device, sa, sb, 0, float("nan"))
    k, got = _run(ta, tb, a, b, transpose_b=transpose_b)
    assert k["form"] == "matrix_vector"
    _check(got, reference(ta, tb, False, transpose_b))


@pytest.mark.parametrize("where", ["dram", "l1"])
@pytest.mark.parametrize(
    "sa, sb, expected_shape",
    [
        ((1, 1, 32, 0), (1, 1, 0, 64), [1, 1, 32, 64]),  # K = 0: zeros
        ((3, 70, 0), (3, 0, 300), [3, 70, 300]),  # K = 0 over several clusters
        ((1, 1, 0, 64), (1, 1, 64, 32), [1, 1, 0, 32]),  # M = 0: no elements
        ((0, 64), (64, 32), [0, 32]),
        ((2, 0, 32, 64), (2, 0, 64, 32), [2, 0, 32, 32]),
    ],
)
def test_zero_volume(device, sa, sb, expected_shape, where):
    """An operand with a dimension of 0: the result's shape, every element zero, where memory_config says; the
    zero-fill program writes over a buffer that held NaN before (a result of the same size allocated and freed
    first)."""
    config = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[where]
    if 0 not in expected_shape:
        stale = put(torch.full(expected_shape, float("nan")), device, memory_config=config)
        stale.deallocate()
    a = put(torch.randn(sa, dtype=torch.bfloat16), device)
    b = put(torch.randn(sb, dtype=torch.bfloat16), device)
    got = matmul(a, b, memory_config=config)
    assert list(got.shape) == expected_shape
    assert got.dtype == ttnn.bfloat16 and got.layout == ttnn.TILE_LAYOUT
    assert got.memory_config().buffer_type == config.buffer_type
    assert torch.equal(read(got), torch.zeros(expected_shape))


def test_new_paths_in_one_device_session(device):
    """transpose_b, a vector a and the zero fill after another program and before tt-metal's own untilize."""
    ta, tb, a, b = random_operands(device, (1, 1, 64, 128), (1, 1, 96, 128))
    first = matmul(a, b, transpose_b=True)
    tv, _, v, _ = random_operands(device, (128,), (1,), 1)
    vm = matmul(v, b, transpose_b=True)
    zeros = matmul(put(torch.randn(1, 1, 32, 0), device), put(torch.randn(1, 1, 0, 64), device))
    _check(read_untilized(first), reference(ta, tb, False, True))
    _check(read_untilized(vm), reference(tv, tb, False, True))
    assert torch.equal(read_untilized(zeros), torch.zeros(1, 1, 32, 64))
