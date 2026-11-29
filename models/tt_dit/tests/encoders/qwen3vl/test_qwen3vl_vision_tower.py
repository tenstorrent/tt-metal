# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Qwen3-VL vision tower end to end on device against the HF reference: patch
# embed, position embeddings, every block, the output and deepstack mergers, at
# the released depth and only production grid shapes.

import time

import pytest
import torch
import transformers

import ttnn

from ....encoders.qwen3vl import vision_qwen3vl
from ....encoders.qwen3vl.vision_qwen3vl import Qwen3VlVisionModel, pad_patches_for_sp
from ....encoders.vision import fixed_length_cu_window, vision_cu_seqlens
from ....utils import tensor
from ....utils.check import assert_quality
from .common import (
    FABRIC,
    HIDDEN_ACT,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NORM_EPS,
    NUM_HEADS,
    NUM_POSITION_EMBEDDINGS,
    OUT_HIDDEN_SIZE,
    SPATIAL_MERGE_SIZE,
    VISION_PARAMS,
    resolve_parallel,
    skip_if_sp_misaligned,
    sp_shard,
    vision_config,
)

DEPTH = 27  # released tower: 27 blocks, deepstack taps at 8/16/24
DEEPSTACK_INDEXES = [8, 16, 24]

# Grids measured through the checkpoint's own image processor; orientation pairs catch h-vs-w swaps.
# The 4032-patch canvases are 31.5 x 128 rows, so SP=4 skips there (model geometry, not a port bug).
_CANVAS = {
    "canvas_1to1": [[1, 48, 48]],
    "canvas_4to3": [[1, 48, 64]],
    "canvas_3to4": [[1, 64, 48]],
    "canvas_16to9": [[1, 48, 84]],
    "canvas_9to16": [[1, 84, 48]],
    "canvas_4to1": [[1, 32, 126]],  # area cap binds first, short edge forced to 32
    "canvas_1to4": [[1, 126, 32]],
}
_REFERENCE = {
    "ref_1to1": [[1, 128, 128]],
    "ref_4to3": [[1, 128, 170]],
    "ref_3to4": [[1, 170, 128]],
    "ref_16to9": [[1, 128, 228]],
    "ref_9to16": [[1, 228, 128]],
    "ref_4to1": [[1, 128, 512]],
    "ref_1to4": [[1, 512, 128]],
}
# an image is one block, a video one block PER FRAME; a tower ignoring boundaries passes single-block grids
_MULTI = {
    "two_refs": [[1, 128, 128], [1, 128, 170]],
    "video_3_frames": [[3, 48, 48]],
    "image_and_video": [[1, 128, 128], [3, 48, 48]],
    "max_load": [[1, 128, 128]] * 9 + [[3, 48, 48]] * 3,  # documented ceiling: 9 ref images + 3 ref videos
}

GRIDS = {**_CANVAS, **_REFERENCE, **_MULTI}


@pytest.fixture(scope="module")
def reference():
    torch.manual_seed(0)
    config = vision_config(depth=DEPTH, deepstack_visual_indexes=DEEPSTACK_INDEXES)
    return transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel._from_config(config).eval()


def _tower(reference, submesh, parallel_config=None, ccl_manager=None):
    tower = Qwen3VlVisionModel(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        depth=DEPTH,
        intermediate_size=INTERMEDIATE_SIZE,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        num_position_embeddings=NUM_POSITION_EMBEDDINGS,
        out_hidden_size=OUT_HIDDEN_SIZE,
        hidden_act=HIDDEN_ACT,
        norm_eps=NORM_EPS,
        deepstack_visual_indexes=DEEPSTACK_INDEXES,
        mesh_device=submesh,
        parallel_config=parallel_config,
        ccl_manager=ccl_manager,
    )
    tower.load_torch_state_dict(reference.state_dict())
    return tower


# perf mode skips the quadratic CPU golden (shapes/finiteness only) and says nothing about accuracy
_PERF_GRIDS = ("max_load", "ref_4to1", "ref_1to4", "image_and_video")
assert all(name in GRIDS for name in _PERF_GRIDS)
# The largest grids' check-mode CPU golden exceeds the default 300 s pytest timeout.
_TIMEOUTS = {"ref_4to1": 900, "ref_1to4": 900, "max_load": 1800}
_CASES = [
    pytest.param(
        name, True, id=f"check-{name}", marks=[pytest.mark.timeout(_TIMEOUTS[name])] if name in _TIMEOUTS else []
    )
    for name in GRIDS
] + [pytest.param(name, False, id=f"perf-{name}") for name in _PERF_GRIDS]


@VISION_PARAMS
@pytest.mark.parametrize(("name", "check_pcc"), _CASES)
def test_tower_on_device(reference, mesh_device, submesh_shape, tp_axis, sp_axis, num_links, name, check_pcc):
    """The full tower through both outputs: merged tokens and one deepstack feature per tap."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    grid = torch.tensor(GRIDS[name], dtype=torch.long)
    total = sum(t * h * w for t, h, w in GRIDS[name])
    skip_if_sp_misaligned(total, submesh, sp_axis)
    patch_dim = 3 * 2 * 16 * 16

    torch.manual_seed(0)
    patches = torch.randn(total, patch_dim)
    golden_tokens, golden_deepstack = None, None
    if check_pcc:
        with torch.no_grad():
            ref_out = reference(patches, grid_thw=grid, return_dict=True)
        golden_tokens = ref_out.pooler_output.float()
        golden_deepstack = [f.float() for f in ref_out.deepstack_features]
        assert len(golden_deepstack) == len(DEEPSTACK_INDEXES), "reference did not emit one feature per index"

    cu_seqlens = vision_cu_seqlens(grid)
    assert len(cu_seqlens) - 1 == int(grid[:, 0].sum()), f"expected one block per frame, got {cu_seqlens}"
    assert cu_seqlens[0] == 0 and cu_seqlens[-1] == total, f"cu_seqlens must span [0, {total}]: {cu_seqlens}"

    tower = _tower(reference, submesh, *resolve_parallel(submesh, tp_axis, sp_axis, num_links))
    n_iters = 1 if check_pcc else 2
    for iteration in range(n_iters):
        print(f"Tower Forward ({iteration + 1}/{n_iters})")
        ttnn.synchronize_device(submesh)
        t_start = time.time()

        cos, sin = tower.prepare_rope(grid)
        pos = tower.prepare_pos_embeds(grid)
        tt_patches = sp_shard(patches, submesh, sp_axis)
        tt_pos = sp_shard(pos, submesh, sp_axis)
        tt_cos, tt_sin = sp_shard(cos, submesh, sp_axis), sp_shard(sin, submesh, sp_axis)
        ttnn.synchronize_device(submesh)
        t_prep_done = time.time()

        tokens, deepstack = tower.forward(
            tt_patches,
            pos_embeds=tt_pos,
            rope=(tt_cos, tt_sin),
            cu_seqlens=cu_seqlens,
        )
        ttnn.synchronize_device(submesh)
        t_end = time.time()

        print(
            f"iter {iteration + 1}/{n_iters}: "
            f"prep {(t_prep_done - t_start) * 1000:8.1f} ms (host build + H2D) | "
            f"op {(t_end - t_prep_done) * 1000:8.1f} ms (tower.forward) | "
            f"e2e {(t_end - t_start) * 1000:8.1f} ms"
        )

    merged = total // SPATIAL_MERGE_SIZE**2
    actual_tokens = tensor.to_torch(tokens, mesh_axes=[None, None])
    assert actual_tokens.shape[-2:] == (merged, OUT_HIDDEN_SIZE), f"{tuple(actual_tokens.shape)}"
    assert len(deepstack) == len(DEEPSTACK_INDEXES), f"expected {len(DEEPSTACK_INDEXES)} features"
    features = [tensor.to_torch(f, mesh_axes=[None, None]) for f in deepstack]
    for i, feature in enumerate(features):
        assert feature.shape[-2:] == (merged, OUT_HIDDEN_SIZE), f"deepstack {i}: {tuple(feature.shape)}"

    if check_pcc:
        assert_quality(golden_tokens, actual_tokens, pcc=0.99)
        for golden_feature, feature in zip(golden_deepstack, features):
            assert_quality(golden_feature, feature, pcc=0.99)
    else:
        assert torch.isfinite(actual_tokens).all(), "merged tokens contain NaN or Inf"
        for i, feature in enumerate(features):
            assert torch.isfinite(feature).all(), f"deepstack {i} contains NaN or Inf"

    # Routing by list index can yield the right count and shapes while tapping one layer twice.
    for i in range(len(features) - 1):
        assert not torch.allclose(
            features[i], features[i + 1], atol=1e-2
        ), f"deepstack features {i} and {i + 1} are identical; layer routing is wrong"


# 26,944 patches: misaligned for every SP factor here, so each config exercises pad_patches_for_sp.
_MISALIGNED_GRID = [[1, 128, 128], [1, 110, 96]]


@pytest.mark.parametrize(
    ("mesh_device", "submesh_shape", "tp_axis", "sp_axis", "num_links", "device_params"),
    [
        pytest.param((8, 4), (8, 4), 0, 1, 2, FABRIC, id="tp8_sp4"),
        pytest.param((4, 8), (4, 8), 0, 1, 2, FABRIC, id="tp4_sp8"),
        pytest.param((4, 32), (4, 32), 0, 1, 2, FABRIC, id="tp4_sp32"),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_tower_sp_padding(reference, mesh_device, submesh_shape, tp_axis, sp_axis, num_links):
    """A patch count not divisible by `sp * 32` runs via `pad_patches_for_sp` and still matches the reference."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    grid = torch.tensor(_MISALIGNED_GRID, dtype=torch.long)
    total = sum(t * h * w for t, h, w in _MISALIGNED_GRID)
    sp_factor = tuple(submesh.shape)[sp_axis]
    assert total % (sp_factor * 32) != 0, "grid is aligned; this test would not exercise the pad path"

    torch.manual_seed(0)
    patch_dim = 3 * 2 * 16 * 16
    patches = torch.randn(total, patch_dim)
    with torch.no_grad():
        ref_out = reference(patches, grid_thw=grid, return_dict=True)
    golden_tokens = ref_out.pooler_output.float()
    golden_deepstack = [f.float() for f in ref_out.deepstack_features]

    tower = _tower(reference, submesh, *resolve_parallel(submesh, tp_axis, sp_axis, num_links))
    cos, sin = tower.prepare_rope(grid)
    pos = tower.prepare_pos_embeds(grid)
    p_patches, p_pos, (p_cos, p_sin), p_cu, logical = pad_patches_for_sp(
        patches, pos, (cos, sin), vision_cu_seqlens(grid), sp_factor=sp_factor
    )
    assert logical == total and p_patches.shape[0] % (sp_factor * 32) == 0
    assert len(p_cu) == len(vision_cu_seqlens(grid)) + 1, "expected one phantom window for the pad"

    tokens, deepstack = tower.forward(
        sp_shard(p_patches, submesh, sp_axis),
        pos_embeds=sp_shard(p_pos, submesh, sp_axis),
        rope=(sp_shard(p_cos, submesh, sp_axis), sp_shard(p_sin, submesh, sp_axis)),
        cu_seqlens=p_cu,
    )

    merged = total // SPATIAL_MERGE_SIZE**2
    padded = p_patches.shape[0] // SPATIAL_MERGE_SIZE**2
    actual_tokens = tensor.to_torch(tokens, mesh_axes=[None, None])
    assert actual_tokens.shape[-2:] == (padded, OUT_HIDDEN_SIZE), f"{tuple(actual_tokens.shape)}"
    assert_quality(golden_tokens, actual_tokens[:merged], pcc=0.99)
    for golden_feature, feature_tt in zip(golden_deepstack, deepstack):
        feature = tensor.to_torch(feature_tt, mesh_axes=[None, None])
        assert feature.shape[-2:] == (padded, OUT_HIDDEN_SIZE), f"{tuple(feature.shape)}"
        assert_quality(golden_feature, feature[:merged], pcc=0.99)


def _host_patch_batch(total: int, windows: tuple[int, ...]):
    patches, pos = torch.randn(total, 4), torch.randn(total, 3)
    rope = (torch.randn(total, 2), torch.randn(total, 2))
    return patches, pos, rope, (0, *windows)


@pytest.mark.parametrize(
    "total, pad_to, phantom",
    [
        (2112, 3072, (3072,)),
        (3072, 3072, (3072,)),
        (4032, 3072, (4096,)),
        (3775, 5120, (4799, 5120)),
        (2112, 5120, (3136, 4160, 5120)),
    ],
)
def test_pad_patches_for_sp_pad_to_carves_the_pad_into_phantom_windows(total, pad_to, phantom):
    patches, pos, rope, cu = _host_patch_batch(total, (total,))
    p_patches, p_pos, (p_cos, p_sin), p_cu, logical = pad_patches_for_sp(
        patches, pos, rope, cu, sp_factor=32, pad_to=pad_to
    )
    padded = phantom[-1]
    assert logical == total
    assert p_patches.shape[0] == p_pos.shape[0] == p_cos.shape[0] == padded
    assert p_cu == (*cu, *phantom)
    assert torch.equal(p_patches[:total], patches)
    assert torch.all(p_cos[total:] == 1) and torch.all(p_sin[total:] == 0)


def test_pad_patches_for_sp_without_pad_to_keeps_an_aligned_batch_on_the_ring_path():
    patches, pos, rope, cu = _host_patch_batch(3072, (3072,))
    out = pad_patches_for_sp(patches, pos, rope, cu, sp_factor=32)
    assert out[0] is patches and out[3] == cu and out[4] == 3072


def test_pad_patches_for_sp_rejects_a_misaligned_pad_to(expect_error):
    patches, pos, rope, cu = _host_patch_batch(2112, (2112,))
    with expect_error(ValueError, "multiple of 1024"):
        pad_patches_for_sp(patches, pos, rope, cu, sp_factor=32, pad_to=3000)


def test_fixed_length_cu_window_repeats_the_last_boundary():
    cu = (0, 2112, 3136, 4096)
    out = fixed_length_cu_window(cu)
    assert len(out) == 1024
    assert out[: len(cu)] == cu
    assert set(out[len(cu) :]) == {4096}


def test_fixed_length_cu_window_rejects_more_than_one_tile(expect_error):
    with expect_error(ValueError, "at most 1024"):
        fixed_length_cu_window(tuple(range(1025)))


def test_prepare_pos_embeds_interpolates_a_grid_once_per_table(monkeypatch):
    interpolate, calls = vision_qwen3vl.vision_pos_embeds, []
    monkeypatch.setattr(
        vision_qwen3vl, "vision_pos_embeds", lambda *a, **kw: calls.append(a[1]) or interpolate(*a, **kw)
    )
    tower = object.__new__(Qwen3VlVisionModel)
    tower.num_grid_per_side, tower.spatial_merge_size, tower._pos_embeds = 4, 2, {}
    tower._prepare_torch_state({"pos_embed.weight": torch.randn(16, 8)})
    grid = torch.tensor([[1, 4, 6], [1, 2, 8]])

    first = tower.prepare_pos_embeds(grid)
    assert torch.equal(first, interpolate(tower._pos_embed_weight, grid, num_grid_per_side=4, spatial_merge_size=2))
    assert tower.prepare_pos_embeds(grid.clone()) is first
    assert len(calls) == 1
    assert tower.prepare_pos_embeds(grid[:1]).shape == (24, 8)

    # A table loaded later must not be answered from the one before it.
    tower._prepare_torch_state({"pos_embed.weight": torch.randn(16, 8)})
    assert not torch.equal(tower.prepare_pos_embeds(grid), first)

    for height in range(2, 42, 2):
        tower.prepare_pos_embeds(torch.tensor([[1, height, 2]]))
    assert len(tower._pos_embeds) == vision_qwen3vl._POS_EMBEDS_KEPT

    # A reference request is 1 GB of embeddings: above the patch limit nothing is kept.
    monkeypatch.setattr(vision_qwen3vl, "_POS_EMBEDS_KEPT_PATCHES", 47)
    assert tower.prepare_pos_embeds(torch.tensor([[1, 6, 8]])).shape == (48, 8)
    assert ((1, 6, 8),) not in tower._pos_embeds
