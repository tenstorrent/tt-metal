# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The K split of matmul (`k_split`): a round's K is cut over k_split clusters, one round each. Cluster s of a
round reads the K slice [s, s + 1) * Kt / k_split of its units, a sender (s > 0) writes its NEOs' partial units into
the owner's partials ring (the owner is slice 0), and the owner's NEOs add them onto their own slice in DEST before
the activation and the one pack.

Pinned through the planning knobs of `create_program_artifacts` (`k_split`, `threads`, `shared`, `sub_block`):
  - the K split on the per-NEO regime (`per_neo+k_split`: per-NEO strips) at C = 1, 2, 4, and on the shared regime
    (`shared+k_split`: union strips in ALL rings, several readers);
  - an even and an odd number of partials (the owner pairs them; an odd last one goes through dest reuse);
  - units larger than a tile, several units and rounds (several owners), several K-chunks a slice;
  - an activation (the owner applies it once, to the finished sum), a transposed b, a batch of pairs;
  - the op's own picks on products of few units and a long K, and one device session with tt-metal's own programs.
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
    read_untilized,
    reference,
    run_program,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import blocking

# id -> (a's shape, b's shape, knobs, expected (k_split, plan, sub_block, shared, k_block_tiles, num_units))
CASES = {
    # 32 x 4096 x 32, one unit on one NEO a cluster: 1, 3 and 31 partials
    "s2_per_neo_32x4096x32": (
        (1, 1, 32, 4096),
        (1, 1, 4096, 32),
        {"k_split": 2, "threads": (1, 1, 1)},
        (2, (1, 1, 1), (1, 1), False, 32, 1),
    ),
    "s4_per_neo_32x4096x32": (
        (1, 1, 32, 4096),
        (1, 1, 4096, 32),
        {"k_split": 4, "threads": (1, 1, 1)},
        (4, (1, 1, 1), (1, 1), False, 16, 1),
    ),
    "s32_per_neo_32x4096x32": (
        (1, 1, 32, 4096),
        (1, 1, 4096, 32),
        {"k_split": 32, "threads": (1, 1, 1)},
        (32, (1, 1, 1), (1, 1), False, 2, 1),
    ),
    # an even number of partials (3 slices), several K-chunks a slice
    "s3_per_neo_32x384x32": (
        (1, 1, 32, 384),
        (1, 1, 384, 32),
        {"k_split": 3, "threads": (1, 1, 1), "k_block_tiles": 2},
        (3, (1, 1, 1), (1, 1), False, 2, 1),
    ),
    # four NEOs a cluster, one unit each (owner NEO t adds what sender NEO t sent), two writers
    "s8_plan442_64x4096x64": (
        (1, 1, 64, 4096),
        (1, 1, 4096, 64),
        {"k_split": 8, "threads": (4, 4, 2), "sub_block": (1, 1)},
        (8, (4, 4, 2), (1, 1), False, 8, 4),
    ),
    # a 2 x 2 unit (four DEST tiles combined), C = 1
    "s8_sub2x2_64x4096x64": (
        (1, 1, 64, 4096),
        (1, 1, 4096, 64),
        {"k_split": 8, "threads": (1, 1, 1), "sub_block": (2, 2)},
        (8, (1, 1, 1), (2, 2), False, 8, 1),
    ),
    # several rounds (owners) on 2 x 4 clusters, C = 2 (one writer drains both NEOs)
    "s4_plan222_128x512x64": (
        (1, 1, 128, 512),
        (1, 1, 512, 64),
        {"k_split": 4, "threads": (2, 2, 2), "sub_block": (1, 1)},
        (4, (2, 2, 2), (1, 1), False, 2, 8),
    ),
    "s4_plan121_128x512x64": (
        (1, 1, 128, 512),
        (1, 1, 512, 64),
        {"k_split": 4, "threads": (1, 2, 1), "sub_block": (1, 1)},
        (4, (1, 2, 1), (1, 1), False, 2, 8),
    ),
    # on the shared regime: four readers feeding one NEO a cluster, union chunks of a slice
    "s8_shared_plan411_32x4096x32": (
        (1, 1, 32, 4096),
        (1, 1, 4096, 32),
        {"k_split": 8, "threads": (4, 1, 1), "shared": (1, 1)},
        (8, (4, 1, 1), (1, 1), True, 2, 1),
    ),
    # on the shared regime with a 2 x 2 round of four NEOs
    "s4_shared_plan442_64x1024x64": (
        (1, 1, 64, 1024),
        (1, 1, 1024, 64),
        {"k_split": 4, "threads": (4, 4, 2), "shared": (2, 2), "sub_block": (1, 1)},
        (4, (4, 4, 2), (1, 1), True, 1, 4),
    ),
    # a batch of pairs: units of two images
    "s4_batched_2x32x1024x32": (
        (1, 2, 32, 1024),
        (1, 2, 1024, 32),
        {"k_split": 4, "threads": (1, 1, 1)},
        (4, (1, 1, 1), (1, 1), False, 4, 2),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_split_k(device, name):
    shape_a, shape_b, knobs, expected = CASES[name]
    ta, tb, a, b = random_operands(device, shape_a, shape_b)
    k = blocking(a, b, allocate_result(a, b), False, **knobs)
    assert (
        k["k_split"],
        k["threads"],
        (k["sub_block_m"], k["sub_block_n"]),
        k["shared"],
        k["k_block_tiles"],
        k["num_units"],
    ) == expected
    check(read(run_program(a, b, allocate_result(a, b), **knobs)), reference(ta, tb), 0.998)


def test_split_k_activation(device):
    """The owner applies the activation to the finished sum, once: a sender's partial is sent without it (a relu
    of each slice's partial would drop the negative parts of the sum)."""
    ta, tb, a, b = random_operands(device, (1, 1, 32, 2048), (1, 1, 2048, 64))
    got = read(run_program(a, b, allocate_result(a, b), activation="relu", k_split=8, threads=(1, 1, 1)))
    assert_with_pcc(reference(ta, tb, activation="relu"), got, 0.998)


def test_split_k_transpose_b(device):
    """A transposed b: the slice's K tiles are read from b's stored tile rows."""
    ta, tb, a, b = random_operands(device, (1, 1, 32, 2048), (1, 1, 64, 2048))
    out = allocate_result(a, b, transpose_b=True)
    got = read(run_program(a, b, out, transpose_b=True, k_split=4, threads=(1, 1, 1)))
    assert_with_pcc(reference(ta, tb, transpose_b=True), got, 0.998)


# The op's own picks (no knobs) on products of few units and a long K: the K split engages clusters the units leave
# idle.
DERIVED = {
    "derived_32x4096x32": ((1, 1, 32, 4096), (1, 1, 4096, 32)),
    "derived_long_k": ((1, 1, 64, 4096), (1, 1, 4096, 64)),
    "derived_3d_32x4096x64": ((1, 32, 4096), (1, 4096, 64)),
}


@pytest.mark.parametrize("name", list(DERIVED))
def test_split_k_derived(device, name):
    shape_a, shape_b = DERIVED[name]
    ta, tb, a, b = random_operands(device, shape_a, shape_b)
    assert blocking(a, b, allocate_result(a, b), False)["k_split"] > 1
    got = read(matmul(a, b, compute_kernel_config=HIFI4))
    assert_with_pcc(reference(ta, tb), got, 0.998)


def test_split_k_in_one_device_session(device):
    """The op with a K split after tt-metal's tilize and a first call, and before its untilize (to_layout), in one
    session: the writers hand the NoC tag back after the explicit-sync gather, and a second call's semaphore starts
    from zero."""
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 32, 4096, dtype=torch.bfloat16), torch.randn(1, 1, 4096, 32, dtype=torch.bfloat16)
    a = ttnn.to_layout(put(ta, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    b = ttnn.to_layout(put(tb, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert blocking(a, b, allocate_result(a, b), False)["k_split"] > 1
    ref = reference(ta, tb)
    first = read(matmul(a, b, compute_kernel_config=HIFI4))
    assert_with_pcc(ref, first, 0.998)
    second = matmul(a, b, compute_kernel_config=HIFI4)
    assert_with_pcc(ref, read_untilized(second), 0.998)
