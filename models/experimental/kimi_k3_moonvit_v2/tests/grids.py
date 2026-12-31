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
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import BUCKETS, BucketConfig
from models.experimental.kimi_k3_moonvit_v2.tt.host_config import (
    LONGEST_BUCKET_LENGTH,
    MAX_FRAME_PATCHES,
    MAX_PROCESSOR_PATCHES,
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


def _bucket_grid_params(grids: list[tuple[int, int, int]]):
    """Parametrizes `bucket` and `grid`, as `grid_thws` rows, over every bucket and those of `grids` it holds, ids
    `<padded_length>-<grid>`."""
    cases = [
        pytest.param(bucket, [grid], id=f"{bucket_id(bucket)}-{grid_id([grid])}")
        for bucket in BUCKETS
        for grid in grids
        if bucket.holds(*grid)
    ]
    return pytest.mark.parametrize(("bucket", "grid"), cases)


# Every bucket of the model, for tests that take `bucket`.
EACH_BUCKET = pytest.mark.parametrize("bucket", BUCKETS, ids=bucket_id)

# The grids of each bucket, by frame count: {padded length: {t: {name: (h, w)}}}. The tests that run bucket by bucket
# take theirs from here. A new bucket needs a "large" grid for every frame count it serves, and the other names for
# t = 1. On one P150 a test runs one ring chip's quarter of the grid (`ChipRows`).
# The model picks this bucket for all but the small ones (`test_buckets.py`).
#   full:      fills the bucket exactly; real rows on every ring chip, no padding
#   max_side:  also fills it, with the longest side the processor allows (512)
#   large:     too large for a shorter bucket that serves t, with real rows on every ring chip. For an image they end
#              inside a tile (not a multiple of 32) on the last chip. The service's resize leaves it in this bucket,
#              where the processor makes grids that go there (`processor_reaches`). In the longest bucket, t = 4 is the
#              largest chunk (MAX_CHUNK_PATCHES)
#   small:     mostly padding, all real rows on the first chip; a shorter bucket may hold it, so only tests that name
#              the bucket use it
BUCKET_GRIDS = {
    1024: {
        1: {"full": (16, 64), "max_side": (512, 2), "large": (26, 38), "small": (10, 14)},
        2: {"large": (18, 26), "small": (8, 12)},
    },
    2048: {
        1: {"full": (32, 64), "max_side": (512, 4), "large": (38, 52), "small": (16, 20)},
        2: {"large": (28, 34), "small": (8, 12)},
        4: {"large": (20, 24)},
    },
    4096: {
        1: {"full": (32, 128), "max_side": (512, 8), "large": (62, 62), "small": (22, 30)},
        2: {"large": (44, 46), "small": (8, 12)},
        4: {"large": (30, 34)},
    },
    6144: {
        1: {"full": (64, 96), "max_side": (512, 12), "large": (70, 86), "small": (16, 20)},
        2: {"large": (48, 64), "small": (8, 12)},
        3: {"large": (40, 44)},
        4: {"large": (32, 46)},
    },
    8192: {
        1: {"full": (64, 128), "max_side": (512, 16), "large": (90, 86), "small": (30, 34)},
        2: {"large": (60, 66), "small": (8, 12)},
        4: {"large": (40, 50)},
    },
    10240: {
        1: {"full": (80, 128), "max_side": (512, 20), "large": (98, 102), "small": (30, 50)},
        2: {"large": (70, 72), "small": (8, 12)},
        4: {"large": (36, 62)},
    },
    12288: {
        1: {"full": (96, 128), "max_side": (512, 24), "large": (78, 138), "small": (40, 40)},
        2: {"large": (72, 84), "small": (8, 12)},
        3: {"large": (60, 66)},
        4: {"large": (54, 56)},
    },
    16384: {
        1: {"full": (64, 256), "max_side": (512, 32), "large": (126, 126), "small": (40, 60)},
        2: {"large": (86, 94), "small": (8, 12)},
        4: {"large": (60, 68)},
    },
    20480: {
        1: {"full": (128, 160), "max_side": (512, 40), "large": (138, 138), "small": (40, 80)},
        2: {"large": (96, 104), "small": (8, 12)},
        4: {"large": (92, 52)},
    },
    24576: {
        1: {"full": (128, 192), "max_side": (512, 48), "large": (150, 150), "small": (40, 40)},
        2: {"large": (96, 128), "small": (8, 12)},
        3: {"large": (84, 90)},
        4: {"large": (74, 82)},
    },
    30720: {
        1: {"full": (160, 192), "max_side": (512, 60), "large": (170, 174), "small": (40, 100)},
        2: {"large": (128, 100), "small": (8, 12)},
        3: {"large": (100, 94)},
        4: {"large": (84, 90)},
    },
    36864: {
        1: {"full": (144, 256), "max_side": (512, 72), "large": (186, 190), "small": (40, 100)},
        2: {"large": (128, 126), "small": (8, 12)},
        3: {"large": (108, 112)},
        4: {"large": (94, 96)},
    },
    45056: {
        1: {"full": (176, 256), "max_side": (512, 88), "large": (156, 276), "small": (40, 100)},
        2: {"large": (148, 150), "small": (8, 12)},
        4: {"large": (78, 138)},
    },
    55296: {
        1: {"full": (216, 256), "max_side": (512, 108), "large": (230, 234), "small": (40, 100)},
        2: {"large": (160, 170), "small": (8, 12)},
        3: {"large": (126, 130)},
        4: {"large": (112, 120)},
    },
    67584: {
        1: {"full": (256, 264), "max_side": (512, 132), "large": (250, 250), "small": (40, 100)},
        2: {"large": (180, 184), "small": (8, 12)},
        3: {"large": (148, 150)},
        4: {"large": (122, 124)},
    },
    LONGEST_BUCKET_LENGTH: {
        1: {"full": (256, 288), "max_side": (512, 144), "large": (266, 266), "small": (40, 100)},
        2: {"large": (190, 192), "small": (8, 12)},
        3: {"large": (152, 158)},
        4: {"large": (496, 36)},
    },
}


def bucket_grid(bucket: BucketConfig, size: str, t: int = 1) -> list[tuple[int, int, int]]:
    """The `t`-frame grid named `size` of `bucket` in BUCKET_GRIDS, as `grid_thws` rows (t, h, w)."""
    return [(t, *BUCKET_GRIDS[bucket.padded_length][t][size])]


def processor_reaches(bucket: BucketConfig, t: int) -> bool:
    """Whether the processor makes images (t = 1) or video chunks of t frames that go to `bucket`: whether its largest
    is too large for every shorter bucket that serves t."""
    largest = MAX_PROCESSOR_PATCHES if t == 1 else t * MAX_FRAME_PATCHES
    shorter = [
        other.padded_length
        for other in BUCKETS
        if t in other.frame_counts and other.padded_length < bucket.padded_length
    ]
    return t in bucket.frame_counts and largest > max(shorter, default=0)


def alternating_grids() -> list[list[tuple[int, int, int]]]:
    """The cases of `test_replay_alternates_buckets`: in each, the "large" grid of every bucket, in BUCKETS order, at
    a frame count that moves on by one from bucket to bucket and from case to case, so over the cases every bucket
    gets every frame count it serves."""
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
# A test names the bucket, so a small grid also runs in the longer ones, where it is mostly padding. Every bucket holds
# one of each frame count it serves. Grouped by the tests that run them.
SHARED_GRIDS = {
    # test_vision_attention.py, test_vision_block.py and `test_vision_model`
    "attention_block_model": [(1, 28, 32), (1, 64, 64), (1, 40, 100)],
    # `test_vision_model_small_image`: 896 patches, which every bucket holds, and 2,304
    "model_small_image": [(1, 28, 32), (1, 48, 48)],
    # `test_vision_model_video`: a chunk of every t, then one of 19,040 rows, which has real rows on every chip of the
    # 20,480 and 24,576 buckets and on two chips of the longest
    "model_video": [(2, 20, 24), (3, 16, 20), (4, 20, 24), (4, 70, 68)],
}
ATTENTION_GRIDS = _grid_params(SHARED_GRIDS["attention_block_model"])
BUCKET_ATTENTION_GRIDS = _bucket_grid_params(SHARED_GRIDS["attention_block_model"])
MODEL_SMALL_IMAGE_GRIDS = _grid_params(SHARED_GRIDS["model_small_image"])
MODEL_VIDEO_GRIDS = _grid_params(SHARED_GRIDS["model_video"])

# test_media_encoder.py, compared with the CPU reference. In pixels, since the tests also cover the padding to whole
# patches and the split of a video into chunks. Each runs in the shortest bucket that serves its frame count
# (`test_buckets.py`); the tests also run the "large" grids of every bucket and frame count the processor reaches
# (`processor_reaches`), compared with the untraced forward only.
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

# test_full_size.py: images, (h, w), the first two in the 67,584 bucket and the last in the longest (`test_buckets.py`),
# with real rows on every chip, each checked against its own saved outputs (`goldens.case_dir`).
FULL_SIZE_IMAGES = {
    "256x256": (256, 256),  # 65,536 real rows, the processor's `in_patch_limit`
    "510x132": (510, 132),  # 67,320 real rows, the largest grid the processor makes (`MAX_PROCESSOR_PATCHES`)
    "144x496": (144, 496),  # 71,424 real rows, the patch count of the largest video chunk, as one image
}


class PerfCase(NamedTuple):
    """A grid `test_model_trace_perf` times, and the (lower, upper) limits in ms on one traced replay of it, per system
    mesh. A time below the lower limit means the model got faster (or skipped work): check it and tighten both limits.
    With no limits for the system mesh, the time is only logged."""

    grid: tuple[int, int, int]
    limits_ms: dict[tuple[int, int], tuple[float, float]]


# `test_model_trace_perf`: an image and a video chunk of each bucket, {padded length: {name: case}}, with real rows on
# every chip, the chunk at the most frames the bucket serves. A new bucket needs both, and the model must pick that
# bucket for them (`test_buckets.py`).
# CI runs that test on `bh_sc1`, the 8 kW (power-capped) Galaxy pool; the ring joint SDPA perf job runs on the 14 kW
# pool, `bh_sc1_high_power`.
PERF_CASES = {
    # The Galaxy limits are estimates in every bucket but the longest.
    1024: {
        "image": PerfCase((1, 16, 64), {LOUDBOX_SHAPE: (8, 11), GALAXY_SHAPE: (8, 14)}),
        "video": PerfCase((2, 18, 26), {LOUDBOX_SHAPE: (8, 11), GALAXY_SHAPE: (8, 14)}),
    },
    2048: {
        "image": PerfCase((1, 32, 64), {LOUDBOX_SHAPE: (11, 15), GALAXY_SHAPE: (11, 19)}),
        "video": PerfCase((4, 20, 24), {LOUDBOX_SHAPE: (11, 15), GALAXY_SHAPE: (11, 19)}),
    },
    4096: {
        "image": PerfCase((1, 32, 128), {LOUDBOX_SHAPE: (20, 27), GALAXY_SHAPE: (20, 34)}),
        "video": PerfCase((4, 30, 34), {LOUDBOX_SHAPE: (21, 28), GALAXY_SHAPE: (21, 35)}),
    },
    6144: {
        "image": PerfCase((1, 64, 96), {LOUDBOX_SHAPE: (33, 45), GALAXY_SHAPE: (33, 56)}),
        "video": PerfCase((4, 32, 46), {LOUDBOX_SHAPE: (35, 48), GALAXY_SHAPE: (35, 60)}),
    },
    8192: {
        "image": PerfCase((1, 64, 128), {LOUDBOX_SHAPE: (60, 67), GALAXY_SHAPE: (60, 84)}),
        "video": PerfCase((4, 40, 50), {LOUDBOX_SHAPE: (61, 68), GALAXY_SHAPE: (61, 85)}),
    },
    10240: {
        "image": PerfCase((1, 80, 128), {LOUDBOX_SHAPE: (82, 91), GALAXY_SHAPE: (82, 114)}),
        "video": PerfCase((4, 36, 62), {LOUDBOX_SHAPE: (80, 88), GALAXY_SHAPE: (80, 110)}),
    },
    12288: {
        "image": PerfCase((1, 96, 128), {LOUDBOX_SHAPE: (114, 126), GALAXY_SHAPE: (114, 158)}),
        "video": PerfCase((4, 54, 56), {LOUDBOX_SHAPE: (113, 125), GALAXY_SHAPE: (113, 156)}),
    },
    16384: {
        "image": PerfCase((1, 64, 256), {LOUDBOX_SHAPE: (178, 197), GALAXY_SHAPE: (178, 246)}),
        "video": PerfCase((4, 60, 68), {LOUDBOX_SHAPE: (181, 200), GALAXY_SHAPE: (181, 250)}),
    },
    20480: {
        "image": PerfCase((1, 128, 160), {LOUDBOX_SHAPE: (258, 285), GALAXY_SHAPE: (258, 356)}),
        "video": PerfCase((4, 92, 52), {LOUDBOX_SHAPE: (245, 271), GALAXY_SHAPE: (245, 339)}),
    },
    24576: {
        "image": PerfCase((1, 128, 192), {LOUDBOX_SHAPE: (368, 407), GALAXY_SHAPE: (368, 509)}),
        "video": PerfCase((4, 74, 82), {LOUDBOX_SHAPE: (367, 406), GALAXY_SHAPE: (367, 508)}),
    },
    30720: {
        "image": PerfCase((1, 160, 192), {LOUDBOX_SHAPE: (573, 633), GALAXY_SHAPE: (573, 791)}),
        "video": PerfCase((4, 84, 90), {LOUDBOX_SHAPE: (565, 624), GALAXY_SHAPE: (565, 780)}),
    },
    36864: {
        "image": PerfCase((1, 144, 256), {LOUDBOX_SHAPE: (796, 880), GALAXY_SHAPE: (796, 1100)}),
        "video": PerfCase((4, 94, 96), {LOUDBOX_SHAPE: (777, 858), GALAXY_SHAPE: (777, 1070)}),
    },
    45056: {
        "image": PerfCase((1, 176, 256), {LOUDBOX_SHAPE: (1140, 1260), GALAXY_SHAPE: (1140, 1580)}),
        "video": PerfCase((4, 78, 138), {LOUDBOX_SHAPE: (1090, 1200), GALAXY_SHAPE: (1090, 1500)}),
    },
    55296: {
        "image": PerfCase((1, 216, 256), {LOUDBOX_SHAPE: (1610, 1770), GALAXY_SHAPE: (1610, 2220)}),
        "video": PerfCase((4, 112, 120), {LOUDBOX_SHAPE: (1540, 1700), GALAXY_SHAPE: (1540, 2130)}),
    },
    67584: {
        "image": PerfCase((1, 256, 264), {LOUDBOX_SHAPE: (2390, 2640), GALAXY_SHAPE: (2390, 3300)}),
        "video": PerfCase((4, 122, 124), {LOUDBOX_SHAPE: (2140, 2370), GALAXY_SHAPE: (2140, 2960)}),
    },
    # As many patches as the largest video chunk, and that chunk (`MAX_CHUNK_PATCHES`).
    LONGEST_BUCKET_LENGTH: {
        "image": PerfCase((1, 144, 496), {LOUDBOX_SHAPE: (2740, 3030), GALAXY_SHAPE: (3410, 3770)}),
        "video": PerfCase((4, 496, 36), {LOUDBOX_SHAPE: (2730, 3010), GALAXY_SHAPE: (3410, 3770)}),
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
