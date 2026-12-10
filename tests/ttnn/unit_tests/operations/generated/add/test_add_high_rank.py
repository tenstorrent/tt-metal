# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ranks 5 to 7: the op broadcasts within the last six dimensions.

1. The broadcast walk's geometry: leading dims merged into at most MAX_IMAGE_DIMS groups, per-operand strides 0 on a
   group the operand broadcasts.
2. The public call on shapes of rank 5 to 7 and on shapes that make the walk use many groups, bfloat16 and float32,
   DRAM and L1: bfloat16 within one rounding of the float64 sum, float32 exact.
3. The walk passes only the call's groups (image_walk_args), and two FULL operands, one broadcast over a leading
   group, hold that one's tiles across the images that share it (RESIDENT_IMAGES): engaged where every cluster has
   RESIDENT_MIN_TILES tiles, or in DRAM on fewer clusters; values against the per-image path.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import TORCH_DTYPE
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    MAX_IMAGE_DIMS,
    broadcast_geometry,
    core_set_for,
    create_program_artifacts,
    image_walk_args,
    resident_group,
)


CASES = {
    # one of each rank
    "rank_5_each_leading": ((2, 1, 2, 32, 64), (1, 3, 2, 32, 64)),
    "rank_6_non_aligned": ((2, 2, 1, 2, 17, 50), (2, 2, 1, 2, 17, 50)),
    "rank_7_against_6": ((1, 2, 1, 1, 2, 32, 32), (2, 1, 1, 2, 32, 32)),
    # the walk: four alternating leading broadcasts (four groups) under a shared outer dim, with a row
    "rank_7_alternating_row": ((2, 3, 1, 2, 1, 1, 96), (2, 1, 2, 1, 3, 40, 96)),
    # five groups, column broadcast, non-aligned
    "rank_7_five_groups_col": ((2, 1, 3, 1, 2, 70, 1), (2, 2, 1, 2, 1, 70, 50)),
    # a scalar per image, rank 6
    "rank_6_scalar": ((2, 3, 2, 2, 64, 64), (1, 3, 1, 2, 1, 1)),
}


def test_geometry():
    # rank 5, each operand broadcasts one leading dim between two shared ones: three groups
    assert broadcast_geometry((2, 3, 2, 32, 64), (2, 1, 2, 32, 64), (1, 3, 2, 32, 64)) == (
        12,
        1,
        2,
        (1, 1, 1, 2, 3, 2),
        (0, 0, 0, 2, 0, 1),
        (0, 0, 0, 0, 2, 1),
    )
    # rank 7 against 6: the shorter one read with leading 1s, size-1 dims dropped
    assert broadcast_geometry((2, 2, 1, 1, 2, 32, 32), (1, 2, 1, 1, 2, 32, 32), (2, 1, 1, 1, 2, 32, 32))[3:] == (
        (1, 1, 1, 2, 2, 2),
        (0, 0, 0, 0, 2, 1),
        (0, 0, 0, 2, 0, 1),
    )
    # every shape of rank <= 8 that broadcasts within the last six dimensions fits the walk
    assert MAX_IMAGE_DIMS == 6
    out = (2, 2, 2, 2, 2, 2, 32, 32)
    a = (2, 1, 2, 1, 2, 1, 32, 32)
    b = (2, 2, 1, 2, 1, 2, 32, 32)
    n, _, _, extents, sa, sb = broadcast_geometry(out, a, b)
    assert n == 64 and extents == (2, 2, 2, 2, 2, 2) and sa == (4, 0, 2, 0, 1, 0) and sb == (8, 4, 0, 2, 0, 1)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["dram", "l1"])
@pytest.mark.parametrize("case", list(CASES))
def test_public_call(device, case, placement, dtype):
    a_shape, b_shape = CASES[case]
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(0)
    ta = torch.randn(a_shape).to(TORCH_DTYPE[dtype])
    tb = torch.randn(b_shape).to(TORCH_DTYPE[dtype])
    a = ttnn.from_torch(ta, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    b = ttnn.from_torch(tb, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = add(a, b)
    expected = ta.double() + tb.double()
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(expected.shape)
    if dtype == ttnn.float32:
        assert torch.equal(got, expected.to(torch.float32)), f"max |diff| {(got.double() - expected).abs().max()}"
    else:
        assert torch.allclose(
            got.double(), expected, rtol=2**-7, atol=2**-7
        ), f"max |diff| {(got.double() - expected).abs().max()}"


def test_walk_args_and_resident_group():
    _, _, _, extents, sa, sb = broadcast_geometry((2, 3, 2, 32, 64), (2, 1, 2, 32, 64), (1, 3, 2, 32, 64))
    # only the three groups the call has: 2 extents and 3 strides per operand
    assert image_walk_args(extents, {"a": sa, "b": sb}) == (
        3,
        {
            "img_e1": 3,
            "img_e2": 2,
            "a_img_s0": 2,
            "a_img_s1": 0,
            "a_img_s2": 1,
            "b_img_s0": 0,
            "b_img_s1": 2,
            "b_img_s2": 1,
        },
    )
    # a rank-2 call has one (padded) group
    _, _, _, extents, sa, sb = broadcast_geometry((64, 128), (64, 128), (1, 128))
    assert image_walk_args(extents, {"a": sa, "b": sb}) == (1, {"a_img_s0": 0, "b_img_s0": 0})
    # the held operand: a is broadcast over the group of extent 3, b over the one of extent 2: a, over 3 images
    assert resident_group((1, 1, 1, 2, 3, 2), (0, 0, 0, 2, 0, 1), (0, 0, 0, 0, 2, 1)) == (4, "a")
    # neither operand broadcast over a leading group: nothing to hold
    assert resident_group((1, 1, 1, 1, 1, 4), (0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 1)) is None


RESIDENT = {
    # (a shape, b shape, placement, held tiles across images?)
    "rank_5_mid_dram": ((2, 1, 2, 64, 96), (1, 3, 2, 64, 96), "dram", True),
    "rank_5_target_dram": ((2, 1, 2, 32, 64), (1, 3, 2, 32, 64), "dram", True),  # 24 tiles: on 12 clusters
    "rank_5_target_l1": ((2, 1, 2, 32, 64), (1, 3, 2, 32, 64), "l1", False),  # one tile per cluster: per image
    "b_rank_2_l1": ((4, 8, 32, 64), (32, 64), "l1", True),
    "a_held_non_aligned": ((1, 3, 1, 40, 70), (2, 1, 5, 40, 70), "dram", True),
    "rank_8_a_held": ((2, 3, 1, 4, 1, 2, 64, 64), (3, 1, 4, 5, 2, 64, 64), "l1", True),
}


@pytest.mark.parametrize("variant", ["plain", "relu_ab", "f32"])
@pytest.mark.parametrize("case", list(RESIDENT))
def test_resident_images(device, case, variant):
    a_shape, b_shape, placement, held = RESIDENT[case]
    dtype = ttnn.float32 if variant == "f32" else ttnn.bfloat16
    relu = (False, True, True) if variant == "relu_ab" else (False, False, False)
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(1)
    a, b = (
        ttnn.from_torch(torch.randn(s), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
        for s in (a_shape, b_shape)
    )
    out_shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    config, cores = default_compute_kernel_config(), core_set_for(device)
    outs = {}
    for resident in (True, False):
        out = ttnn.from_torch(
            torch.zeros(out_shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem
        )
        _, run_args, _ = create_program_artifacts(
            a, b, out, config, core_set=cores, activations=relu, resident_images=resident
        )
        common = run_args.kernel_run_args[0].common_runtime_arg_values
        assert ("res_rows" in common) == (resident and held), f"{case}: resident={resident}, common args {common}"
        _dispatch(a, b, out, config, cores, activations=relu, resident_images=resident)
        outs[resident] = ttnn.to_torch(out).double()
    xa, xb = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    if relu[1]:
        xa, xb = xa.clamp(min=0), xb.clamp(min=0)
    expected = xa + xb
    for resident, got in outs.items():
        if dtype == ttnn.float32:
            assert torch.equal(got, expected.float().double()), f"resident={resident}"
        else:
            assert torch.allclose(got, expected, rtol=2**-7, atol=2**-7), f"resident={resident}"
    assert torch.equal(outs[True], outs[False])  # the same arithmetic on the same tiles


def test_resident_session_after_and_before_tt_metal_programs(device):
    """The resident walk (concentrated on fewer clusters in DRAM, and on the grid in L1) after an implicit-sync
    tt-metal program (softmax) and before an untagged one (the untilize of to_layout), in one device session; an
    MX result from L1 operands under the L1 plan the same way."""
    torch.manual_seed(2)
    s = ttnn.from_torch(torch.randn(1, 1, 64, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(s, dim=-1))
    for (a_shape, b_shape), mem in (
        (((2, 1, 2, 32, 64), (1, 3, 2, 32, 64)), ttnn.DRAM_MEMORY_CONFIG),
        (((4, 8, 32, 64), (32, 64)), ttnn.L1_MEMORY_CONFIG),
    ):
        ta, tb = torch.randn(a_shape).to(torch.bfloat16), torch.randn(b_shape).to(torch.bfloat16)
        a, b = (
            ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
            for t in (ta, tb)
        )
        out = add(a, b)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).double()
        assert torch.allclose(row_major, ta.double() + tb.double(), rtol=2**-7, atol=2**-7)
    ta = torch.randn(1, 2, 12288)
    a, b = (
        ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        for t in (ta, -ta)
    )
    out = add(a, b, dtype=ttnn.mxfp4, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # L1 plan: the sum is exactly 0
    assert ttnn.to_torch(out).abs().max().item() == 0.0
    ttnn.to_torch(
        ttnn.to_layout(ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, device=device), ttnn.TILE_LAYOUT)
    )
