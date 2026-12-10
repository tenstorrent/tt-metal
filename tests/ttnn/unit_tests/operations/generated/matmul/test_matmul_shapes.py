# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The shapes tt-metal's Quasar matmul is tested on: ranks 2 and 3, a batch of pairs, one b for a batch of a,
M / K / N not multiples of 32, a vector b.

  - the public op on each shape, with the operands' tile padding filled with zero, with a large value and with NaN
    (`pad_value=`): a K tile's padding that reached a sum would show (the padding of a tile adds nothing);
  - the plan a broadcast b gets: the batch folded into one tall product;
  - a matrix-vector product and a padded K on several thread plans, units and K-chunks (explicit-sync rings in
    rotation);
  - the explicit-sync reader in one device session after another program and before one of tt-metal's own."""

import pytest
import torch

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
from ttnn.operations.generated.matmul.matmul_program_artifacts import blocking

SHAPES = {
    "batched_4d": ((2, 4, 32, 64), (2, 4, 64, 32)),
    "broadcast_b_4d": ((2, 4, 32, 64), (1, 1, 64, 128)),
    "broadcast_b_2d_b": ((2, 4, 32, 64), (64, 128)),
    "rank3_batched": ((4, 128, 512), (4, 512, 128)),
    "rank3_broadcast_b_m17": ((4, 8, 17, 64), (1, 1, 64, 32)),
    "rank2": ((128, 512), (512, 128)),
    "rank2_b_rank4": ((17, 64), (1, 1, 64, 32)),
    "k50": ((1, 1, 32, 50), (1, 1, 50, 64)),
    "k17": ((1, 1, 64, 17), (1, 1, 17, 32)),
    "mkn_ragged": ((1, 1, 101, 157), (1, 1, 157, 233)),
    "k47_batched": ((2, 1, 100, 47), (2, 1, 47, 64)),
    "attention_ragged": ((1, 12, 197, 197), (1, 12, 197, 64)),
    "mv_4d": ((1, 1, 32, 64), (64,)),
    "mv_rank2": ((32, 64), (64,)),
    "mv_batch_rows": ((2, 4, 32, 64), (64,)),
    "mv_k50": ((17, 50), (50,)),
    "mv_rows_40_k70": ((40, 96, 70), (70,)),
}


@pytest.mark.parametrize("pad_value", [None, 1000.0, float("nan")], ids=["zero_pad", "big_pad", "nan_pad"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_shapes(device, name, pad_value):
    """The public op on each shape. With a padded K, the padding holds 1000 or NaN: it must add nothing."""
    sa, sb = SHAPES[name]
    ta, tb, a, b = random_operands(device, sa, sb, 0, pad_value)
    check(read(matmul(a, b)), reference(ta, tb))


def test_broadcast_b_is_one_tall_product(device):
    """One b for a batch of a folds the images into M: a 2 x 4 batch of 32-row matrices is one 8-tile product."""
    a = put(torch.randn(2, 4, 32, 64, dtype=torch.bfloat16), device)
    b = put(torch.randn(1, 1, 64, 128, dtype=torch.bfloat16), device)
    out = allocate(device, [2, 4, 32, 128])
    k = blocking(a, b, out, False)
    assert (k["Mt"], k["Nt"], k["Kt"], k["batch"], k["b_image_tiles"]) == (8, 4, 2, 1, 0)


@pytest.mark.parametrize(
    "knobs",
    [
        {"threads": (4, 4, 2)},
        {"threads": (2, 4, 2), "max_clusters": 1},
        {"threads": (1, 1, 1), "k_block_tiles": 3},
        {"threads": (2, 2, 2), "sub_block": (1, 2), "max_clusters": 2},
    ],
    ids=["plan_4_4_2", "plan_2_4_2_one_cluster", "plan_1_1_1_kb3", "plan_2_2_2_sub_1x2"],
)
def test_matrix_vector_knobs(device, knobs):
    """Explicit-sync rings in rotation over several NEOs, several K-chunks per unit, a unit of two column tiles:
    a [3, 8, 64, 96] x [96] product (K' = 8 rows x 3 K tiles), padding = NaN."""
    ta, tb, a, b = random_operands(device, (3, 8, 64, 96), (96,), 1, float("nan"))
    out = allocate(device, [3, 8, 64])
    check(read(run_program(a, b, out, **knobs)), reference(ta, tb))


@pytest.mark.parametrize(
    "knobs",
    [
        {"threads": (4, 4, 2), "sub_block": (2, 2)},
        {"threads": (1, 4, 1), "sub_block": (1, 2), "max_clusters": 1},
    ],
    ids=["plan_4_4_2_sub_2x2", "plan_1_4_1_one_cluster"],
)
def test_k_padding_knobs(device, knobs):
    """Zeroed K padding on explicit-sync rings in rotation, units larger than a tile: K = 200 (7 tiles, 8 valid
    columns in the last), padding = NaN."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 200), (1, 1, 200, 128), 2, float("nan"))
    out = allocate(device, [1, 1, 128, 128])
    check(read(run_program(a, b, out, **knobs)), reference(ta, tb))


def test_one_device_session(device):
    """The explicit-sync reader after the implicit one and before tt-metal's own to_layout, in one session."""
    torch.manual_seed(3)
    ta, tb = torch.randn(1, 1, 64, 50, dtype=torch.bfloat16), torch.randn(1, 1, 50, 96, dtype=torch.bfloat16)
    tc, tv = torch.randn(2, 4, 32, 64, dtype=torch.bfloat16), torch.randn(64, dtype=torch.bfloat16)
    aligned_a = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16)
    check(read(matmul(put(aligned_a, device), put(aligned_a, device))), reference(aligned_a, aligned_a))
    out = matmul(put(ta, device), put(tb, device))
    check(read_untilized(out), reference(ta, tb))
    out = matmul(put(tc, device), put(tv, device))
    check(read_untilized(out), reference(tc, tv))
