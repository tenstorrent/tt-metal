# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The input shapes of the tests, grouped by what they test. A grid is (t, h, w) in patches, t = 1 for an image, or
(h, w) in a table that is already split by frame count. h and w are even, as the processor's 28 px padding guarantees.

  BUCKET_GRIDS     device: the grids of each bucket
  SHARED_GRIDS     device: small grids that run in every bucket that holds them
  SERVICE_INPUTS   device: the media module's small images and videos, in pixels
  FULL_SIZE_IMAGES device: test_full_size.py, against saved outputs
  PERF_CASES       device: the traced model's grids and time limits in each bucket
  SIMULATOR_GRID   device: the `_small` tests, sized for ttsim
  HOST_PREP_GRIDS  CPU: the host prep, which does not depend on the bucket

Shapes that only make sense next to their test (invalid grids, resize examples, one-off inputs) stay there."""

from __future__ import annotations

from typing import NamedTuple

import pytest

from models.experimental.kimi_k3_moonvit_v2.tests.common import GALAXY_SHAPE, LOUDBOX_SHAPE
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import (
    BUCKETS,
    MEDIUM_BUCKET_LENGTH,
    LONG_BUCKET_LENGTH,
    SHORT_BUCKET_LENGTH,
    BucketConfig,
)


def bucket_id(bucket: BucketConfig) -> str:
    return str(bucket.padded_length)


def grid_id(grid: list[tuple[int, int, int]]) -> str:
    """`<h>x<w>` for an image, `<t>x<h>x<w>` for a video chunk."""
    ((t, h, w),) = grid
    return f"{h}x{w}" if t == 1 else f"{t}x{h}x{w}"


def _grid_params(grids: list[tuple[int, int, int]]):
    """Parametrizes `grid`, as `grid_thws` rows, over `grids`."""
    return pytest.mark.parametrize("grid", [[grid] for grid in grids], ids=grid_id)


# Every bucket of the model, for tests that take `bucket`. A test names the bucket, so a small image also runs in
# the longer ones, where it is mostly padding.
EACH_BUCKET = pytest.mark.parametrize("bucket", BUCKETS, ids=bucket_id)

# The grids of each bucket, by frame count: {padded length: {t: {name: (h, w)}}}. The tests that run bucket by bucket
# take theirs from here. A new bucket needs a "large" grid for every frame count it serves, and the other names for
# t = 1. On one P150 a test runs one ring chip's quarter of the grid (`ChipRows`).
# The model picks this bucket for all but the small ones (`test_buckets.py`).
#   full:      fills the bucket exactly; real rows on every ring chip, no padding
#   max_side:  also fills it, with the longest side the processor allows (512); in the longest bucket, a little over the
#              largest grid the processor makes (510x132) and the largest video chunk (71,424 patches)
#   large:     too large for a shorter bucket, and a grid the processor makes, so the service does not resize it. For an
#              image the real rows end inside a tile (not a multiple of 32) on the last chip. In the longest bucket,
#              t = 4 is the largest chunk (MAX_CHUNK_PATCHES)
#   small:     mostly padding, all real rows on the first chip; a shorter bucket may hold it, so only tests that name
#              the bucket use it
BUCKET_GRIDS = {
    SHORT_BUCKET_LENGTH: {
        1: {"full": (64, 96), "max_side": (512, 12), "large": (70, 86), "small": (16, 20)},
        2: {"large": (48, 64), "small": (8, 12)},
        3: {"large": (40, 44)},
        4: {"large": (32, 46)},
    },
    MEDIUM_BUCKET_LENGTH: {
        1: {"full": (128, 192), "max_side": (512, 48), "large": (150, 150), "small": (40, 40)},
        2: {"large": (96, 128), "small": (8, 12)},
        3: {"large": (84, 90)},
        4: {"large": (92, 52)},
    },
    LONG_BUCKET_LENGTH: {
        1: {"full": (256, 288), "max_side": (512, 144), "large": (250, 250), "small": (40, 100)},
        2: {"large": (128, 100), "small": (8, 12)},
        3: {"large": (100, 94)},
        4: {"large": (496, 36)},
    },
}


def bucket_grid(bucket: BucketConfig, size: str, t: int = 1) -> list[tuple[int, int, int]]:
    """The `t`-frame grid named `size` of `bucket` in BUCKET_GRIDS, as `grid_thws` rows (t, h, w)."""
    return [(t, *BUCKET_GRIDS[bucket.padded_length][t][size])]


def alternating_grids() -> list[list[tuple[int, int, int]]]:
    """The cases of `test_replay_alternates_buckets`: in each, the "large" grid of every bucket, in BUCKETS order, at
    a frame count that moves on by one from bucket to bucket and from case to case, so over the cases every bucket
    gets every frame count it serves. With three buckets of 1 to 4 frames, the frame counts are (1, 2, 3), (2, 3, 4),
    (3, 4, 1) and (4, 1, 2)."""
    cases = []
    for case in range(max(len(bucket.frame_counts) for bucket in BUCKETS)):
        grids = []
        for i, bucket in enumerate(BUCKETS):
            t = bucket.frame_counts[(case + i) % len(bucket.frame_counts)]
            grids += bucket_grid(bucket, "large", t)
        cases.append(grids)
    return cases


def _bucket_image_params(*sizes: str):
    """Parametrizes `bucket` and `size` over every bucket and `sizes` of its images, ids `<padded_length>-<size>`."""
    cases = [pytest.param(bucket, size, id=f"{bucket_id(bucket)}-{size}") for bucket in BUCKETS for size in sizes]
    return pytest.mark.parametrize(("bucket", "size"), cases)


def _bucket_video_params():
    """Parametrizes `bucket`, `t` and `size` over every bucket's video chunks, ids `<padded_length>-t<t>-<size>`."""
    cases = [
        pytest.param(bucket, t, size, id=f"{bucket_id(bucket)}-t{t}-{size}")
        for bucket in BUCKETS
        for t, grids in BUCKET_GRIDS[bucket.padded_length].items()
        if t > 1
        for size in grids
    ]
    return pytest.mark.parametrize(("bucket", "t", "size"), cases)


# For the parts that work on each row alone (everything but attention). Their CPU golden grows only with the row count,
# so it runs at the full padded length in seconds.
BUCKET_IMAGES = _bucket_image_params("full", "max_side", "large", "small")
# For those whose input depends only on the number of patches, not on h and w: "max_side" is the same input as "full".
BUCKET_PATCH_COUNTS = _bucket_image_params("full", "large", "small")
BUCKET_VIDEOS = _bucket_video_params()
# Attention and block tests with real rows on every chip of the ring. The CPU golden at the longest bucket's length is
# too slow for every query row, so it computes `ring_layer.SAMPLED_ROWS_PER_CHIP` query rows of each chip, each against
# every key (`goldens.use_sampled_attention`), and each chip's rows are checked on their own.
BUCKET_IMAGES_ON_EVERY_CHIP = _bucket_image_params("full", "max_side", "large")

# The grids that belong to no one bucket: attention, block and full model tests run each in every bucket that holds it,
# and check every row. Their CPU golden builds L x L scores per head, which rules out the longest bucket's length here.
# All but 4x70x68 fit in every bucket. Grouped by the tests that run them.
SHARED_GRIDS = {
    # test_vision_attention.py, test_vision_block.py and `test_vision_model`
    "attention_block_model": [(1, 64, 64), (1, 40, 100)],
    # `test_vision_model_small_image`: 2,304 patches, 576 after the 2x2 merge
    "model_small_image": [(1, 48, 48)],
    # `test_vision_model_video`: a chunk of every t, then one of 19,040 rows, which has real rows on every chip of the
    # medium bucket and on two chips of the longest
    "model_video": [(2, 24, 24), (3, 16, 20), (4, 24, 24), (4, 70, 68)],
}
ATTENTION_GRIDS = _grid_params(SHARED_GRIDS["attention_block_model"])
MODEL_SMALL_IMAGE_GRIDS = _grid_params(SHARED_GRIDS["model_small_image"])
MODEL_VIDEO_GRIDS = _grid_params(SHARED_GRIDS["model_video"])

# test_media_encoder.py, compared with the CPU reference. In pixels, since the tests also cover the padding to whole
# patches and the split of a video into chunks. All run in the short bucket (`test_buckets.py`); the tests also run the
# "large" grids of every bucket (BUCKET_GRIDS), compared with the untraced forward only.
SERVICE_INPUTS = {
    # `test_load_encode_close`, (height, width): 4 x 6 and 10 x 4 patches after the padding, so the second image has a
    # grid the trace was not captured with; then the first again, which must not keep any of the second's rows.
    "images": [(56, 84), (130, 50), (56, 84)],
    # `test_encode_video`: the image encoded before and after the videos.
    "video_image": (168, 196),
    # `test_encode_video`, (frames, height, width), every frame sampled: 7 frames on that image's 12 x 14 grid, so only
    # the frame count changes (chunks of 4 and 3), then 6 on a grid of their own (4 and 2), then a third video with
    # three independent blocks (4, 4 and 1). All are over the smallest frames a video may have (`MIN_CHUNK_TOKENS`).
    "videos": [(7, 168, 196), (6, 196, 224), (9, 196, 224)],
}
# The frame rate of the videos: every frame is sampled.
SERVICE_VIDEO_FPS = 8.0

# test_full_size.py: images, (h, w), all in the longest bucket (`test_buckets.py`), with real rows on every chip, each
# checked against its own saved outputs (`goldens.case_dir`).
FULL_SIZE_IMAGES = {
    "256x256": (256, 256),  # 65,536 of the 73,728 padded rows real
    "510x132": (510, 132),  # 67,320 real rows, the largest grid the processor makes (`MAX_PROCESSOR_PATCHES`)
    "144x496": (144, 496),  # 71,424 real rows, the patch count of the largest video chunk, as one image
}


class PerfCase(NamedTuple):
    """A grid `test_model_trace_perf` times, and the (lower, upper) limits in ms on one traced replay of it, per system
    mesh. A time below the lower limit means the model got faster (or skipped work): check it and tighten both limits.
    With no limits for the system mesh, the time is only logged."""

    grid: tuple[int, int, int]
    limits_ms: dict[tuple[int, int], tuple[float, float]]


# `test_model_trace_perf`: an image and a 4-frame video chunk of each bucket, {padded length: {name: case}}, with real
# rows on every chip. A new bucket needs both, and the model must pick that bucket for them (`test_buckets.py`).
# CI runs that test on `bh_sc1`, the 8 kW (power-capped) Galaxy pool; the ring joint SDPA perf job runs on the 14 kW
# pool, `bh_sc1_high_power`.
PERF_CASES = {
    SHORT_BUCKET_LENGTH: {
        "image": PerfCase((1, 64, 96), {LOUDBOX_SHAPE: (35, 47)}),
        "video": PerfCase((4, 32, 46), {LOUDBOX_SHAPE: (37, 49)}),
    },
    MEDIUM_BUCKET_LENGTH: {
        "image": PerfCase((1, 128, 192), {LOUDBOX_SHAPE: (390, 435)}),
        "video": PerfCase((4, 92, 52), {LOUDBOX_SHAPE: (330, 365)}),
    },
    # As many patches as the largest video chunk, and that chunk (`MAX_CHUNK_PATCHES`).
    LONG_BUCKET_LENGTH: {
        "image": PerfCase((1, 144, 496), {LOUDBOX_SHAPE: (2830, 3130), GALAXY_SHAPE: (3410, 3770)}),
        "video": PerfCase((4, 496, 36), {LOUDBOX_SHAPE: (2830, 3130), GALAXY_SHAPE: (3410, 3770)}),
    },
}

# The `_small` tests (`common.SIMULATOR`), in a test bucket of their own: 120 rows, all in the first chip's quarter (128
# rows), so the real rows end inside a tile, padding after them.
SIMULATOR_BUCKET = BucketConfig(padded_length=512, op_configs=BUCKETS[0].op_configs, frame_counts=(1,))
SIMULATOR_GRID = [(1, 6, 20)]

# CPU checks of the host prep, by frame count: {t: [(h, w)]}. Non-square both ways, 64x64, the only size that skips the
# position table's interpolation, and the extremes of the side limit, which stress the RoPE tables.
HOST_PREP_GRIDS = {
    1: [(8, 8), (6, 20), (20, 6), (64, 64), (2, 2), (100, 6), (2, 512), (512, 2), (148, 148)],
    2: [(8, 8), (6, 20)],
    3: [(6, 20), (20, 6)],
    4: [(20, 6), (64, 64), (2, 512)],
}


def _host_prep_params(*frame_counts: int):
    """Parametrizes `grid`, as `grid_thws` rows, over the grids of `frame_counts` in HOST_PREP_GRIDS."""
    return _grid_params([(t, h, w) for t in frame_counts for h, w in HOST_PREP_GRIDS[t]])


HOST_PREP_IMAGES = _host_prep_params(1)
HOST_PREP_VIDEOS = _host_prep_params(2, 3, 4)
HOST_PREP_IMAGES_AND_VIDEOS = _host_prep_params(1, 2, 3, 4)
# `test_forward_shape` runs the whole CPU reference, L x L scores included, so it takes only small images.
REFERENCE_IMAGES = _grid_params([(1, 8, 8), (1, 6, 20), (1, 20, 6), (1, 64, 64)])
