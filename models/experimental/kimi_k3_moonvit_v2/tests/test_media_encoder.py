# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: the Kimi-K3 media module's load, encode and close on the ring, as the encoder service calls them, against
the fp32 reference. Images of different sizes go through the one encoder trace and the merge-and-project trace of one
frame; videos are chunked, and each chunk of 2 to 4 frames goes through the same encoder trace and the
merge-and-project trace of its frame count into its rows of the video's slot. encode's read (untilized on the chips,
each chip's rows copied into the slot) matches the untraced forward gathered on the host bit for bit."""

from __future__ import annotations

import copy
import json

import numpy as np
import torch
from safetensors.torch import save_file

import ttnn

from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import checkpoint_path
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.service.media import KIND_OF, KimiK3Media
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    MEDIA_CONFIG,
    REAL,
    REAL_MARK,
    RING_TRACE,
    SIMULATOR,
    SYNTHETIC,
    assert_quality,
    assert_same_as_untraced,
    quality,
    random_array,
    video_segments,
    write_synthetic_tokenizer,
)
from models.experimental.kimi_k3_moonvit_v2.tests.goldens import to_fp32
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import pixels_to_patches
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import ONE_DEVICE_MAX_PATCHES

SHARD = "model-00001-of-00001.safetensors"
# (height, width) in pixels: 4 x 6 and 10 x 4 patches after the padding, so the second image has a grid the trace
# was not captured with; then the first again, which must not keep any of the second's rows.
IMAGES = [(56, 84), (130, 50), (56, 84)]
# Videos, (frames, height, width) in pixels at 8 fps, so every frame is sampled, after the image VIDEO_IMAGE: 7 frames
# on that image's 12 x 14 grid, so only the frame count changes (chunks of 4 and 3), then 6 on a grid of their own (4
# and 2), then a third video with three independent blocks (4, 4 and 1). All are over the smallest frames a video may
# have (`MIN_CHUNK_TOKENS`).
VIDEO_IMAGE = (168, 196)
VIDEOS = [(7, 168, 196), (6, 196, 224), (9, 196, 224)]
# (frames, height, width) in patches. Each grid just crosses the first chip's 18,432 patch rows.
MULTICHIP_VIDEO_GRIDS = [(2, 96, 98), (3, 80, 78), (4, 70, 68)]
VIDEO_FPS = 8.0
# Relative RMSE of a video chunk against the fp32 reference, or the bf16 reference's own if that is larger. On a few
# small chunks of noise frames the fp32 reference is so sensitive that the bf16 reference is 27-40% off it (the device
# 9-13%, and within 0.6% on the chunks around them). Never exceed the full model's fp32 error budget.
VIDEO_RELATIVE_RMSE = 0.07
VIDEO_MAX_RELATIVE_RMSE = 0.17


def check_chunk_rows(media, reference, golden_model, chunk: np.ndarray, rows: torch.Tensor, label: str) -> None:
    """Compare against fp32 with a fixed ceiling even where bf16 is unusually far from the reference."""
    pixel_values, grid_thws = pixels_to_patches(chunk, media.config)
    with torch.no_grad():
        (golden,) = golden_model(pixel_values, grid_thws)
        (bf16,) = reference(pixel_values.bfloat16(), grid_thws)
    bound = min(VIDEO_MAX_RELATIVE_RMSE, max(VIDEO_RELATIVE_RMSE, quality(golden, bf16)["relative_rmse"]))
    assert_quality(golden, rows, relative_rmse=bound, label=label)


def write_checkpoint(reference, directory) -> str:
    """`reference`'s weights as a one-shard checkpoint folder, as `load_vision_state_dict` reads it."""
    state = {key: value.contiguous().clone() for key, value in reference.state_dict().items()}
    save_file(state, directory / SHARD)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: SHARD for k in state}}))
    return str(directory)


def encode(media: KimiK3Media, media_or_item):
    """Encode an image array (prepared here) or a prepared item; returns the item, its stored value and its rows."""
    item = media.prepare("image", media_or_item) if isinstance(media_or_item, np.ndarray) else media_or_item
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    media.encode([item], [buf])
    assert media_format.Header.read(buf).kind == KIND_OF[type(item)]
    rows = torch.from_numpy(media_format.embeddings(buf, media.hidden).copy()).view(torch.bfloat16)
    return item, bytes(buf), rows


def untraced_gather(media: KimiK3Media, pixels: np.ndarray, n_tokens: int) -> torch.Tensor:
    """The untraced forward on one grid (an image, or a video chunk), gathered on the host with `gather_output`:
    what encode's traced replay and `read_output` must match."""
    model = media._model
    out = model(**model.prepare_inputs(*pixels_to_patches(pixels, model.config)))
    try:
        return model.gather_output(out, logical_n=n_tokens).to(torch.bfloat16)
    finally:
        ttnn.deallocate(out)


@RING_TRACE
@SYNTHETIC
@REAL
def test_load_encode_close(mesh_device, sp_axis, num_links, weights, reference, tmp_path, expect_error):
    if weights == REAL_MARK:
        config, weights_path = MEDIA_CONFIG, str(checkpoint_path())
    else:
        config, weights_path = write_synthetic_tokenizer(tmp_path), write_checkpoint(reference, tmp_path)
    golden_model = to_fp32(copy.deepcopy(reference))
    media = KimiK3Media(config, weights_path=weights_path)

    media.load(mesh_device, weights_path, "image", {})
    try:
        values = []
        for hw in IMAGES:
            array = random_array(*hw)
            prepared = media.prepare("image", array)
            old = untraced_gather(media, prepared.pixels, prepared.n_tokens)
            item, value, rows = encode(media, array)
            values.append(value)
            assert rows.shape == (item.n_tokens, media.hidden)
            assert_same_as_untraced(old, rows, f"encode {hw}")
            with torch.no_grad():
                (golden,) = golden_model(*pixels_to_patches(item.pixels, media.config))
            assert_quality(golden, rows, relative_rmse=0.07)
        assert values[0] == values[2], "the same image after another gave a different value"

        # Two items in one call, and a slot that is not bytes.
        items = [media.prepare("image", random_array(*hw)) for hw in IMAGES[:2]]
        bufs = [memoryview(bytearray(media.stored_nbytes(items[0]))).cast("H")]
        bufs.append(memoryview(bytearray(media.stored_nbytes(items[1]))))
        media.encode(items, bufs)
        assert [bufs[0].tobytes(), bytes(bufs[1])] == values[:2]
    finally:
        media.close()
    media.close()  # a second close is a no-op

    item = media.prepare("image", random_array(*IMAGES[0]))
    with expect_error(RuntimeError, "encode before load"):
        media.encode([item], [memoryview(bytearray(media.stored_nbytes(item)))])


@RING_TRACE
@SYNTHETIC
@REAL
def test_encode_video(mesh_device, sp_axis, num_links, weights, reference, tmp_path):
    """Videos between images, as the service sends them (plan_video, prepare_video_segment on each segment, then
    encode): each segment's stored value matches the untraced forward on its frames bit for bit and the fp32
    reference, segments of every frame count, and an image after the videos gives the value it gave before them."""
    if weights == REAL_MARK:
        config, weights_path = MEDIA_CONFIG, str(checkpoint_path())
    else:
        config, weights_path = write_synthetic_tokenizer(tmp_path), write_checkpoint(reference, tmp_path)
    golden_model = to_fp32(copy.deepcopy(reference))
    media = KimiK3Media(config, weights_path=weights_path)

    media.load(mesh_device, weights_path, "image", {})
    try:
        image = random_array(*VIDEO_IMAGE)
        _, before, _ = encode(media, image)
        frame_counts = []
        for seed, (num_frames, height, width) in enumerate(VIDEOS):
            frames = np.stack([random_array(height, width, seed=seed * 10 + f) for f in range(num_frames)])
            for i, (segment, item) in enumerate(video_segments(media, frames, VIDEO_FPS)):
                _, value, rows = encode(media, item)
                assert len(value) == media.stored_nbytes(item) == 16 + segment.n_tokens * media.hidden * 2
                label = f"video {seed} segment {i} ({item.frames.shape[0]}x{height}x{width})"
                frame_counts.append(item.frames.shape[0])
                assert_same_as_untraced(untraced_gather(media, item.frames, item.n_tokens), rows, label)
                check_chunk_rows(media, reference, golden_model, item.frames, rows, label)
        assert sorted(set(frame_counts)) == [1, 2, 3, 4]
        # read_output copies from multiple chips here, unlike the small fp32-reference cases above. Compare
        # the service's complete stored payload with the independent untraced gather, including the last shard.
        patch = media.config.patch_size
        for t, h, w in MULTICHIP_VIDEO_GRIDS:
            frames = np.stack([random_array(h * patch, w * patch, seed=f) for f in range(t)])
            ((segment, item),) = video_segments(media, frames, VIDEO_FPS)
            assert len(segment.frame_indices) == t
            assert item.n_tokens * t * media.config.merge_area > ONE_DEVICE_MAX_PATCHES
            _, _, rows = encode(media, item)
            assert_same_as_untraced(untraced_gather(media, item.frames, item.n_tokens), rows, f"{t}x{h}x{w}")
        _, after, _ = encode(media, image)
        assert after == before, "an image after videos gave a different value"
    finally:
        media.close()


@SIMULATOR
def test_load_rejects_one_chip(mesh_device, sp_axis, num_links, tmp_path, expect_error):
    config = write_synthetic_tokenizer(tmp_path)
    media = KimiK3Media(config, weights_path=str(tmp_path))
    with expect_error(ValueError, r"sp factor 4 != mesh axis 1 size \(1, 1\)"):
        media.load(mesh_device, str(tmp_path), "image", {})
    media.load(None, "", "image", {"stub_embeddings": True})  # the failed load left nothing loaded
    media.close()
