# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host tests of the Qwen3.5 PUP media module (vision/media.py): no chip.

The AutoProcessor comparisons need the PUP checkpoint's processor files: HF_MODEL (or PUP_HF_MODEL) = the checkpoint
directory; they skip without it.
"""

import io
import os

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")
from PIL import Image

from models.demos.blackhole.qwen36.vision import format as media_format
from models.demos.blackhole.qwen36.vision import media

IMAGE_PAD = 248056
HF_CONFIG = {
    "image_token_id": IMAGE_PAD,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "out_hidden_size": 4096,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}


@pytest.fixture(scope="module")
def module():
    return media.Qwen35Media(HF_CONFIG)


def _checkpoint():
    path = os.environ.get("PUP_HF_MODEL") or os.environ.get("HF_MODEL", "")
    if not os.path.isfile(os.path.join(path, "processor_config.json")):
        pytest.skip("needs the PUP checkpoint (HF_MODEL / PUP_HF_MODEL with processor_config.json)")
    return path


def _photo(h, w, seed):
    """A JPEG round-tripped RGB image (what a request carries), [h, w, 3] uint8."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) * 127 // (h + w))], -1)
    arr = np.clip(base + g.integers(-20, 20, (h, w, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=95)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def _pad_runs(ids):
    runs, i = [], 0
    while i < len(ids):
        if ids[i] == IMAGE_PAD:
            j = i
            while j < len(ids) and ids[j] == IMAGE_PAD:
                j += 1
            runs.append(j - i)
            i = j
        else:
            i += 1
    return runs


@pytest.mark.parametrize(
    "sizes",
    [
        [(1024, 1024)],
        [(1536, 2048)],  # over the 1-image cap: the policy scales it down
        [(704, 704)] * 2,
        [(512, 512)] * 3,
        [(512, 512)] * 10,
        [(400, 600), (768, 512), (200, 300)],  # off the 32 grid; 200 x 300 is under HF's 256^2 minimum
    ],
    ids=["1x1024", "1x1536x2048", "2x704", "3x512", "10x512", "3xodd"],
)
def test_prepare_matches_hf_autoprocessor(module, sizes):
    """pixel_values, image_grid_thw and the <|image_pad|> count per image equal HF AutoProcessor's (PUP's i2i chat
    template) on the reference policy's images, at the sizes PUP serves for 1, 2, 3 and 10 references."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(_checkpoint())
    images = [_photo(h, w, i) for i, (h, w) in enumerate(sizes)]
    n = len(images)
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": "make it a watercolor"}]
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    policy = [Image.fromarray(media.reference_policy(a, media.cap_bucket(n))) for a in images]
    ref = proc(text=text, images=policy, return_tensors="pt")

    items = [module.prepare("image", a, n_images=n) for a in images]
    assert torch.equal(torch.tensor([module.grid(it) for it in items]), ref["image_grid_thw"])
    got = torch.cat([media.pixel_values(it.patches) for it in items])
    assert got.shape == ref["pixel_values"].shape and torch.equal(got, ref["pixel_values"])
    assert _pad_runs(ref["input_ids"][0].tolist()) == [module.expansion(it)[0][1] for it in items]
    assert all(module.expansion(it) == [(IMAGE_PAD, it.n_tokens)] for it in items)
    assert np.array_equal(
        media.unpatchify_pixel_values(ref["pixel_values"]), np.concatenate([it.patches for it in items])
    )


@pytest.mark.parametrize("n_images, grid", [(1, (1, 64, 64)), (2, (1, 44, 44)), (3, (1, 32, 32)), (10, (1, 32, 32))])
def test_count_cap_gives_the_served_grids(module, n_images, grid):
    """A 1024^2 reference becomes PUP's served grid for the request's image count (1 -> 64^2, 2 -> 44^2, 3+ -> 32^2)."""
    item = module.prepare("image", _photo(1024, 1024, 0), n_images=n_images)
    assert module.grid(item) == grid and item.n_refs == min(n_images, 3)
    assert item.patches.shape == (grid[1] * grid[2], 768) and item.patches.dtype == np.uint8


def test_count_salt_follows_the_cap_bucket(module, expect_error):
    salts = {n: module.count_salt(n) for n in range(1, 11)}
    assert len({salts[1], salts[2], salts[3]}) == 3
    assert all(salts[n] == salts[3] for n in range(3, 11))
    with expect_error(ValueError, "1 to 10"):
        module.count_salt(11)
    with expect_error(ValueError, "1 to 10"):
        module.prepare("image", _photo(64, 64, 0), n_images=0)


def test_prepare_rejects(module, expect_error):
    with expect_error(ValueError, "does not accept"):
        module.prepare("video", _photo(64, 64, 0), n_images=1)
    with expect_error(ValueError, "uint8 RGB"):
        module.prepare("image", np.zeros((64, 64), np.uint8), n_images=1)
    with expect_error(ValueError, "aspect ratio"):
        module.prepare("image", np.zeros((4, 1000, 3), np.uint8), n_images=1)


def test_stub_encode_writes_the_prefill_format(module, expect_error):
    """encode's value parses with vision/format.py (what the prefill runner reads): grid, cap bucket, rows."""
    item = module.prepare("image", _photo(704, 704, 3), n_images=2)
    slot = bytearray(module.stored_nbytes(item))
    module.load(None, "", "image", {"stub_embeddings": True})
    try:
        module.encode([item], [memoryview(slot)])
    finally:
        module.close()
    header, rows = media_format.parse(memoryview(slot))
    assert header.grid_thw == (1, 44, 44) and header.n_refs == 2 and header.n_tokens == 484 == item.n_tokens
    assert rows.shape == (484, 4096) and rows.any()
    with expect_error(RuntimeError, "before load"):
        module.encode([item], [memoryview(bytearray(module.stored_nbytes(item)))])


def test_decode_rope_offset_from_the_grid(module):
    """The offset d-gen derives from the reply's grids, sum of max(t, h / 2, w / 2) - tokens, is HF get_rope_index's
    decode delta."""
    from types import SimpleNamespace

    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    items = [module.prepare("image", _photo(h, w, i), n_images=2) for i, (h, w) in enumerate([(704, 704), (480, 640)])]
    ids = [5] * 4
    for it in items:
        ids += [248053] + [IMAGE_PAD] * it.n_tokens + [248054, 6, 6]
    ids = torch.tensor([ids])

    class HfSelf:
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
        get_vision_position_ids = M.Qwen3_5Model.get_vision_position_ids

    grids = torch.tensor([module.grid(it) for it in items])
    _, delta = M.Qwen3_5Model.get_rope_index(HfSelf(), ids, (ids == IMAGE_PAD).long(), image_grid_thw=grids)
    # the encoder's position_grid: one merged (t, h, w) per image, t * h * w its tokens
    blocks = [module.position_grid(it) for it in items]
    assert all(len(b) == 1 and b[0][0] * b[0][1] * b[0][2] == it.n_tokens for b, it in zip(blocks, items))
    offset = sum(max(t, h, w) - t * h * w for [(t, h, w)] in blocks)
    assert int(delta.reshape(-1)[0]) == offset != 0
