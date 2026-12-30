# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: the Kimi-K3 media module's load, encode and close on the ring, as the encoder service calls them, with the
checkpoint's weights, against the fp32 reference.
Images of different sizes go through the encoder trace of their bucket and its merge-and-project
trace of one frame; videos are chunked, and each chunk of 2 to 4 frames goes through its bucket's encoder trace and the
merge-and-project trace of its frame count into its rows of the video's slot. encode's read (untilized on the chips,
each chip's rows copied into the slot) matches the untraced forward gathered on the host bit for bit."""

from __future__ import annotations

import copy

import numpy as np
import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import checkpoint_path
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.service.media import KIND_OF, KimiK3Media
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    CI,
    REAL,
    RING_TRACE,
    SIMULATOR,
    assert_quality,
    assert_same_as_untraced,
    quality,
)
from models.experimental.kimi_k3_moonvit_v2.tests.media_helpers import (
    MEDIA_CONFIG,
    random_array,
    video_segments,
    write_synthetic_tokenizer,
)
from models.experimental.kimi_k3_moonvit_v2.tests.goldens import to_fp32
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    SERVICE_INPUTS,
    SERVICE_VIDEO_FPS,
    bucket_grid,
    processor_reaches,
)
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import pixels_to_patches
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import BUCKETS

# Relative RMSE of a video chunk against the fp32 reference, or the bf16 reference's own if that is larger.
VIDEO_RELATIVE_RMSE = 0.10
# Relative RMSE of an image of SERVICE_INPUTS against the fp32 reference, or twice the bf16 reference's own if that is
# larger.
IMAGE_RELATIVE_RMSE = 0.07
# The ceiling on both, however large the bf16 reference's own error: the full model's fp32 error budget.
MAX_RELATIVE_RMSE = 0.17


def check_rows(
    media, reference, golden_model, pixels: np.ndarray, rows: torch.Tensor, label: str, limit: float, bf16_factor: int
) -> None:
    """Compare the rows of an image or a video chunk against fp32: relative RMSE within `limit`, or `bf16_factor` times
    the bf16 reference's own if that is larger, with a fixed ceiling even where bf16 is unusually far from fp32."""
    pixel_values, grid_thws = pixels_to_patches(pixels, media.config)
    with torch.no_grad():
        (golden,) = golden_model(pixel_values, grid_thws)
        (bf16,) = reference(pixel_values.bfloat16(), grid_thws)
    bound = min(MAX_RELATIVE_RMSE, max(limit, bf16_factor * quality(golden, bf16)["relative_rmse"]))
    assert_quality(golden, rows, relative_rmse=bound, label=label)


def build_media() -> tuple[KimiK3Media, str]:
    """The media module, not loaded, and the path of the checkpoint it loads its weights from."""
    weights_path = str(checkpoint_path())
    return KimiK3Media(MEDIA_CONFIG, weights_path=weights_path), weights_path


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
    out = model(*model.prepare_inputs(*pixels_to_patches(pixels, model.config)))
    try:
        return model.gather_output(out, logical_n=n_tokens).to(torch.bfloat16)
    finally:
        ttnn.deallocate(out)


@RING_TRACE
@REAL
def test_load_encode_close(mesh_device, reference, expect_error):
    """Load, encode images of every bucket the processor's images go to, close, then all of it again on the same mesh,
    with the same values."""
    media, weights_path = build_media()
    golden_model = to_fp32(copy.deepcopy(reference))
    images = SERVICE_INPUTS["images"]

    media.load(mesh_device, weights_path, "image", {})
    try:
        values = []
        for hw in images:
            array = random_array(*hw)
            prepared = media.prepare("image", array)
            old = untraced_gather(media, prepared.pixels, prepared.n_tokens)
            item, value, rows = encode(media, array)
            values.append(value)
            assert rows.shape == (item.n_tokens, media.hidden)
            assert_same_as_untraced(old, rows, f"encode {hw}")
            check_rows(
                media, reference, golden_model, item.pixels, rows, f"image {hw}", IMAGE_RELATIVE_RMSE, bf16_factor=2
            )
        assert values[0] == values[2], "the same image after another gave a different value"

        patch = media.config.patch_size
        bucket_images, bucket_values = [], []
        for bucket in BUCKETS:
            if not processor_reaches(bucket, 1):
                continue
            ((_, h, w),) = bucket_grid(bucket, "large")
            hw = (h * patch, w * patch)
            item = media.prepare("image", random_array(*hw))
            old = untraced_gather(media, item.pixels, item.n_tokens)
            _, value, rows = encode(media, item)
            bucket_images.append(hw)
            bucket_values.append(value)
            assert_same_as_untraced(old, rows, f"encode {hw} in {bucket.padded_length} rows")
        assert encode(media, random_array(*images[0]))[1] == values[0], "an image after the longer buckets differs"

        # Two items in one call, and a slot that is not bytes.
        items = [media.prepare("image", random_array(*hw)) for hw in images[:2]]
        bufs = [memoryview(bytearray(media.stored_nbytes(items[0]))).cast("H")]
        bufs.append(memoryview(bytearray(media.stored_nbytes(items[1]))))
        media.encode(items, bufs)
        assert [bufs[0].tobytes(), bytes(bufs[1])] == values[:2]
    finally:
        media.close()
    media.close()  # a second close is a no-op

    media.load(mesh_device, weights_path, "image", {})
    try:
        for hw, value in zip(bucket_images + images, bucket_values + values):
            assert encode(media, random_array(*hw))[1] == value, f"{hw} after a second load"
    finally:
        media.close()

    item = media.prepare("image", random_array(*images[0]))
    with expect_error(RuntimeError, "encode before load"):
        media.encode([item], [memoryview(bytearray(media.stored_nbytes(item)))])


@CI
@RING_TRACE
@REAL
def test_encode_video(mesh_device, reference):
    """Videos between images, as the service sends them (plan_video, prepare_video_segment on each segment, then
    encode): each segment's stored value matches the untraced forward on its frames bit for bit and the fp32
    reference, segments of every frame count, and an image after the videos gives the value it gave before them."""
    media, weights_path = build_media()
    golden_model = to_fp32(copy.deepcopy(reference))

    media.load(mesh_device, weights_path, "image", {})
    try:
        image = random_array(*SERVICE_INPUTS["video_image"])
        _, before, _ = encode(media, image)
        frame_counts = []
        for seed, (num_frames, height, width) in enumerate(SERVICE_INPUTS["videos"]):
            frames = np.stack([random_array(height, width, seed=seed * 10 + f) for f in range(num_frames)])
            for i, (segment, item) in enumerate(video_segments(media, frames, SERVICE_VIDEO_FPS)):
                _, value, rows = encode(media, item)
                assert len(value) == media.stored_nbytes(item) == 16 + segment.n_tokens * media.hidden * 2
                label = f"video {seed} segment {i} ({item.frames.shape[0]}x{height}x{width})"
                frame_counts.append(item.frames.shape[0])
                assert_same_as_untraced(untraced_gather(media, item.frames, item.n_tokens), rows, label)
                check_rows(media, reference, golden_model, item.frames, rows, label, VIDEO_RELATIVE_RMSE, bf16_factor=1)
        assert sorted(set(frame_counts)) == [1, 2, 3, 4]
        # Chunks of 2 to 4 frames in every bucket the processor's go to, each with real rows on every chip, so
        # read_output copies from all of them.
        patch = media.config.patch_size
        for bucket in BUCKETS:
            for t in bucket.frame_counts:
                if t == 1 or not processor_reaches(bucket, t):
                    continue  # t = 1 is an image: `test_load_encode_close`
                ((_, h, w),) = bucket_grid(bucket, "large", t)
                frames = np.stack([random_array(h * patch, w * patch, seed=f) for f in range(t)])
                ((segment, item),) = video_segments(media, frames, SERVICE_VIDEO_FPS)
                assert len(segment.frame_indices) == t
                _, _, rows = encode(media, item)
                label = f"{t}x{h}x{w} in {bucket.padded_length} rows"
                assert_same_as_untraced(untraced_gather(media, item.frames, item.n_tokens), rows, label)
        _, after, _ = encode(media, image)
        assert after == before, "an image after videos gave a different value"
    finally:
        media.close()


@SIMULATOR
def test_load_rejects_one_chip(mesh_device, tmp_path, expect_error):
    config = write_synthetic_tokenizer(tmp_path)
    media = KimiK3Media(config, weights_path=str(tmp_path))
    with expect_error(ValueError, r"sp factor 4 != mesh axis 1 size \(1, 1\)"):
        media.load(mesh_device, str(tmp_path), "image", {})
    media.load(None, "", "image", {"stub_embeddings": True})  # the failed load left nothing loaded
    media.close()
