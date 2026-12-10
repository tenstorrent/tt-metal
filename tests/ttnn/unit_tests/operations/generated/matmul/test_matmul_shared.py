# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The shared regime of matmul (`shared`): a round's C units cover a round_m x round_n rectangle of units, and the
round's union strips of a and b are read once into STRIDED -> ALL rings that every NEO of the cluster sees. Reader
hart p of R reads whole union K-chunks p, p + R, ... (a NEO takes one chunk per reader's region in rotation).

Pinned through the planning knobs of `create_program_artifacts` (`shared`, `threads`, `sub_block`, `max_clusters`,
`k_block_tiles`):
  - every rectangle of C = 4 and C = 2, and the 1 x 1 round (R readers feeding one NEO);
  - units larger than a tile, several K-chunks, several rounds per cluster (the chunk rotation crossing rounds),
    a chunk count the readers do not divide, fewer chunks than readers;
  - a batch of pairs and one b for a batch of a;
  - that every NEO computed its own unit of each round (`tag_threads`), and one device session with tt-metal's own
    programs before and after.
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
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    blocking,
    shared_plan_ladder,
    unit_origin,
    unit_owners,
)

# id -> (a's shape, b's shape, knobs, expected (plan, sub_block, round, k_block_tiles, num_units))
CASES = {
    # C = 4, every rectangle, one round on one cluster
    "rect2x2_64x256x64": (
        (1, 1, 64, 256),
        (1, 1, 256, 64),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (2, 2), 1, 4),
    ),
    "rect1x4_32x128x128": (
        (1, 1, 32, 128),
        (1, 1, 128, 128),
        {"shared": (1, 4), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (1, 4), 1, 4),
    ),
    "rect4x1_128x128x32": (
        (1, 1, 128, 128),
        (1, 1, 128, 32),
        {"shared": (4, 1), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (4, 1), 1, 4),
    ),
    # units larger than a tile under a shared round: each NEO's rows / columns at offsets > 0 of the union chunk
    "rect2x2_sub2x4_128x512x256": (
        (1, 1, 128, 512),
        (1, 1, 512, 256),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (2, 4)},
        ((4, 4, 2), (2, 4), (2, 2), 2, 4),
    ),
    "rect2x2_sub2x1_128x512x256": (
        (1, 1, 128, 512),
        (1, 1, 512, 256),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (2, 1)},
        ((4, 4, 2), (2, 1), (2, 2), 2, 16),
    ),
    # C = 2 with four readers (an ALL ring takes any R), both rectangles
    "rect2x1_plan422_128x256x64": (
        (1, 1, 128, 256),
        (1, 1, 256, 64),
        {"shared": (2, 1), "threads": (4, 2, 2), "sub_block": (1, 1)},
        ((4, 2, 2), (1, 1), (2, 1), 1, 8),
    ),
    "rect1x2_plan422_64x256x128": (
        (1, 1, 64, 256),
        (1, 1, 256, 128),
        {"shared": (1, 2), "threads": (4, 2, 2), "sub_block": (1, 1)},
        ((4, 2, 2), (1, 1), (1, 2), 1, 8),
    ),
    # the 1 x 1 round: four readers feed one NEO, chunk by chunk (long K)
    "rect1x1_plan411_32x4096x32": (
        (1, 1, 32, 4096),
        (1, 1, 4096, 32),
        {"shared": (1, 1), "threads": (4, 1, 1)},
        ((4, 1, 1), (1, 1), (1, 1), 16, 1),
    ),
    # several rounds per cluster: the readers' chunk rotation runs across rounds (8 rounds x 2 chunks, R = 4)
    "multi_round_2x2_max2": (
        (1, 1, 512, 64),
        (1, 1, 64, 128),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1), "max_clusters": 2},
        ((4, 4, 2), (1, 1), (2, 2), 1, 64),
    ),
    # chunks the readers do not divide (3 rounds x 3 chunks over 4 readers), and fewer chunks than readers (2)
    "uneven_chunks_3x3": (
        (1, 1, 192, 96),
        (1, 1, 96, 64),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1), "max_clusters": 1, "k_block_tiles": 1},
        ((4, 4, 2), (1, 1), (2, 2), 1, 12),
    ),
    "two_chunks_four_readers": (
        (1, 1, 64, 64),
        (1, 1, 64, 64),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (2, 2), 1, 4),
    ),
    # a batch of pairs (the attention heads) and one b for a batch of a (folded into M)
    "batched_1x16x64x128": (
        (1, 16, 64, 128),
        (1, 16, 128, 64),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (2, 2), 1, 64),
    ),
    # the shared regime's own picks, with only the other regimes excluded: a 2 x 2 round of 1 x 2 units at (4, 4, 2)
    # (`mcast=False`: left free, 128 x 512 x 256 runs in the multicast regime); four readers feeding one NEO on the
    # one-unit-per-cluster long-K shapes (`k_split=1`: left free, the op splits their K across clusters,
    # test_matmul_split_k.py); (2, 4, 2) with 2 x 4 units.
    # (The shared regime's K-chunk gives each reader >= IN_BUFFER_DEPTH chunks of a round.)
    "derived_128x512x256": ((1, 1, 128, 512), (1, 1, 512, 256), {"mcast": False}, ((4, 4, 2), (1, 2), (2, 2), 2, 16)),
    "derived_long_k": ((1, 1, 64, 4096), (1, 1, 4096, 64), {"k_split": 1}, ((4, 1, 1), (1, 1), (1, 1), 16, 4)),
    "derived_32x4096x32": ((1, 1, 32, 4096), (1, 1, 4096, 32), {"k_split": 1}, ((4, 1, 1), (1, 1), (1, 1), 16, 1)),
    # (left free, 512 x 128 x 512 runs in the multicast regime: the shared regime's own pick there, with
    # `mcast=False`)
    "derived_512x128x512": ((1, 1, 512, 128), (1, 1, 128, 512), {"mcast": False}, ((2, 4, 2), (2, 4), (2, 2), 1, 32)),
    "broadcast_b_2x4x64x64": (
        (2, 4, 64, 64),
        (1, 1, 64, 128),
        {"shared": (2, 2), "threads": (4, 4, 2), "sub_block": (1, 1)},
        ((4, 4, 2), (1, 1), (2, 2), 1, 64),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_shared(device, name):
    shape_a, shape_b, knobs, expected = CASES[name]
    ta, tb, a, b = random_operands(device, shape_a, shape_b)
    k = blocking(a, b, allocate_result(a, b), False, **knobs)
    assert k["shared"]
    assert (
        k["threads"],
        (k["sub_block_m"], k["sub_block_n"]),
        (k["round_m"], k["round_n"]),
        k["k_block_tiles"],
        k["num_units"],
    ) == expected
    check(read(run_program(a, b, allocate_result(a, b), **knobs)), reference(ta, tb), 0.998)


@pytest.mark.parametrize("plan", [p for p in shared_plan_ladder() if p[1] > 1], ids=str)
def test_each_neo_computes_its_own_unit_of_a_round(device, plan):
    """With tag_threads, odd NEOs issue every product twice. In the shared regime every NEO sees the whole union
    chunk, so only the index offsets say which unit it multiplies: each unit must come out as 1x or 2x the product
    according to the NEO the host dealt it to (unit_owners / unit_origin)."""
    M, K, N = 512, 64, 128
    knobs = {"threads": plan, "sub_block": (1, 1), "shared": True}
    ta, tb, a, b = random_operands(device, (1, 1, M, K), (1, 1, K, N))
    k, owner = unit_owners(a, b, allocate_result(a, b), False, **knobs)
    assert k["shared"] and k["threads"] == plan and set(owner.values()) == set(range(plan[1]))
    got = read(run_program(a, b, allocate_result(a, b), tag_threads=True, **knobs))
    ref = reference(ta, tb)
    for unit, neo in owner.items():
        _, m0, n0 = unit_origin(k, unit)
        at = (0, 0, slice(m0 * 32, (m0 + k["sub_block_m"]) * 32), slice(n0 * 32, (n0 + k["sub_block_n"]) * 32))
        factor = 2.0 if neo & 1 else 1.0
        assert torch.allclose(got[at], factor * ref[at], rtol=0.05, atol=0.5 * factor), (unit, neo)


def test_shared_in_one_device_session(device):
    """The op on a shape whose rounds read shared strips, after tt-metal's tilize and before its untilize (to_layout),
    in one session: the readers hand the NoC tag back after filling ALL rings."""
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 128, 512, dtype=torch.bfloat16), torch.randn(1, 1, 512, 256, dtype=torch.bfloat16)
    a = ttnn.to_layout(put(ta, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    b = ttnn.to_layout(put(tb, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert blocking(a, b, allocate_result(a, b), False)["shared"]  # the op's own pick on this shape reads shared strips
    ref = reference(ta, tb)
    first = read(matmul(a, b, compute_kernel_config=HIFI4))
    assert_with_pcc(ref, first, 0.998)
    second = matmul(a, b, compute_kernel_config=HIFI4)
    assert_with_pcc(ref, read_untilized(second), 0.998)
