# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: which bucket a grid runs in, which bucket lists the model accepts, and that the shapes of `grids.py` are in
the bucket, and of the kind, they are listed under."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from models.experimental.kimi_k3_moonvit_v2.tests.common import ChipRows
from models.experimental.kimi_k3_moonvit_v2.tests.ring_layer import SAMPLED_ROWS_PER_CHIP, sampled_rows
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_GRIDS,
    BUCKET_IMAGES,
    BUCKET_IMAGES_ON_EVERY_CHIP,
    EACH_BUCKET,
    FULL_SIZE_IMAGES,
    PERF_CASES,
    SERVICE_INPUTS,
    SERVICE_VIDEO_FPS,
    bucket_grid,
    processor_reaches,
)
from models.experimental.kimi_k3_moonvit_v2.tt.ccl import ParallelFactor
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import resize_plan
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import (
    ALL_FRAME_COUNTS,
    BUCKETS,
    LONGEST_BUCKET_LENGTH,
    RING_SIZE,
    TILE_SIZE,
    BucketConfig,
    bucket_length_multiple,
    check_buckets,
    select_bucket,
)
from models.experimental.kimi_k3_moonvit_v2.tt.host_config import check_grid
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.video_prep import frame_config, plan_video

OP_CONFIGS = BUCKETS[0].op_configs
# The shortest length that serves every frame count: 6,144.
ALL_FRAMES_LENGTH = bucket_length_multiple(ALL_FRAME_COUNTS)
# `resolve_parallel`'s mesh, factor and CCL for the ring, with no device.
RING_ARGUMENTS = (SimpleNamespace(shape=(1, RING_SIZE)), ParallelFactor(RING_SIZE, 1), object())
EACH_FRAME_COUNT = pytest.mark.parametrize("t", ALL_FRAME_COUNTS)


def grids_around(t: int, padded_length: int, max_side: int) -> tuple[tuple[int, int, int], ...]:
    """The t-frame grids with the most patches under `padded_length`, exactly that many, and the fewest over it."""
    sides = range(2, max_side + 1, 2)
    grids = [(t, h, w) for h in sides for w in sides]
    patches = lambda grid: grid[0] * grid[1] * grid[2]  # noqa: E731
    return (
        max((grid for grid in grids if patches(grid) < padded_length), key=patches),
        next(grid for grid in grids if patches(grid) == padded_length),
        min((grid for grid in grids if patches(grid) > padded_length), key=patches),
    )


def test_the_ring_takes_the_buckets(config):
    """The model's buckets, in order of length, pass the checks of a load on the ring."""
    lengths = [bucket.padded_length for bucket in config.buckets]
    assert lengths == sorted(lengths)
    check_buckets(config)
    assert resolve_parallel(*RING_ARGUMENTS, config).sp_factor == RING_SIZE


@EACH_FRAME_COUNT
def test_select_bucket_at_a_buckets_length(config, t):
    """At the length of each bucket that serves t frames but the longest: a grid of that many patches or fewer goes to
    it, and a larger one to the next bucket that serves t."""
    lengths = [bucket.padded_length for bucket in config.buckets if t in bucket.frame_counts]
    for padded_length, next_length in zip(lengths, lengths[1:]):
        under, exact, over = grids_around(t, padded_length, config.max_side_patches)
        assert select_bucket(config, *under).padded_length == padded_length
        assert select_bucket(config, *exact).padded_length == padded_length
        assert select_bucket(config, *over).padded_length == next_length


@EACH_BUCKET
def test_bucket_grids_are_routed_to_their_bucket(config, bucket):
    """The model picks `bucket` for each of its grids in `grids.BUCKET_GRIDS` but the small ones, and there is
    a large one of each frame count it serves."""
    grids = BUCKET_GRIDS[bucket.padded_length]
    assert set(grids) == set(bucket.frame_counts)
    for t, sizes in grids.items():
        assert "large" in sizes, t
        for size in sizes:
            if size != "small":
                assert select_bucket(config, *bucket_grid(bucket, size, t)[0]) == bucket, (t, size)


@EACH_BUCKET
def test_the_service_keeps_large_grids_in_their_bucket(config, bucket):
    """The "large" grids `test_media_encoder.py` sends through the service, those of the frame counts the processor
    reaches `bucket` with, are still the bucket's after the processor's resize."""
    for t in bucket.frame_counts:
        if not processor_reaches(bucket, t):
            continue
        ((_, h, w),) = bucket_grid(bucket, "large", t)
        p = config.patch_size
        plan = resize_plan(w * p, h * p, config if t == 1 else frame_config(config))
        assert select_bucket(config, t, plan.grid_h, plan.grid_w) == bucket, t


def test_buckets_the_processor_does_not_reach():
    """The buckets and frame counts no image or video chunk of the processor goes to."""
    unreached = {
        (bucket.padded_length, t) for bucket in BUCKETS for t in bucket.frame_counts if not processor_reaches(bucket, t)
    }
    assert unreached == {
        (45056, 2),
        (55296, 2),
        (67584, 2),
        (67584, 3),
        (LONGEST_BUCKET_LENGTH, 1),
        (LONGEST_BUCKET_LENGTH, 2),
        (LONGEST_BUCKET_LENGTH, 3),
    }


def test_service_inputs_go_to_the_shortest_bucket_of_their_frame_count(config):
    images = [resize_plan(w, h, config) for h, w in (*SERVICE_INPUTS["images"], SERVICE_INPUTS["video_image"])]
    grids = [(1, plan.grid_h, plan.grid_w) for plan in images]
    for num_frames, h, w in SERVICE_INPUTS["videos"]:
        plan = plan_video(num_frames, SERVICE_VIDEO_FPS, w, h, config)
        grids += [(len(chunk), plan.frame.grid_h, plan.frame.grid_w) for chunk in plan.chunks]
    for grid in grids:
        shortest = min(bucket.padded_length for bucket in config.buckets if grid[0] in bucket.frame_counts)
        assert select_bucket(config, *grid).padded_length == shortest, grid


def test_full_size_images_go_to_the_two_longest_buckets(config):
    lengths = {name: select_bucket(config, 1, h, w).padded_length for name, (h, w) in FULL_SIZE_IMAGES.items()}
    assert lengths == {"256x256": 67584, "510x132": 67584, "144x496": LONGEST_BUCKET_LENGTH}


@EACH_BUCKET
def test_perf_cases_are_routed_to_their_bucket(config, bucket):
    cases = PERF_CASES[bucket.padded_length]
    assert set(cases) == {"image", "video"}
    for name, case in cases.items():
        assert select_bucket(config, *case.grid) == bucket, name
    assert cases["image"].grid[0] == 1 and cases["video"].grid[0] == max(bucket.frame_counts)


@BUCKET_IMAGES
def test_bucket_images_are_what_their_names_say(config, bucket, size):
    """Each row-wise device grid is a valid image, and its shape and the quarter one P150 runs of it
    are what its name promises."""
    (grid,) = bucket_grid(bucket, size)
    _, h, w = check_grid(torch.tensor([grid]), config)
    chip = ChipRows(h * w, bucket.padded_length)
    real = chip.real_slice.stop - chip.real_slice.start
    last_chip = bucket.padded_length - chip.share
    if size in ("full", "max_side"):
        assert h * w == bucket.padded_length
        assert (chip.start, real) == (last_chip, chip.share)
    if size == "max_side":
        assert max(h, w) == config.max_side_patches
    if size == "large":
        assert chip.start == last_chip and real % TILE_SIZE and real < chip.share
    if size == "small":
        assert chip.start == 0 and real == h * w < chip.share


@BUCKET_IMAGES_ON_EVERY_CHIP
def test_sampled_rows_of_bucket_images(config, bucket, size):
    """The BUCKET_IMAGES_ON_EVERY_CHIP sizes put real rows on every ring chip, and `sampled_rows` takes
    SAMPLED_ROWS_PER_CHIP distinct real rows of each chip, or all of them where it has fewer, its first and last real
    rows among them (on `large`, the last chip's end inside a tile)."""
    (grid,) = bucket_grid(bucket, size)
    _, h, w = check_grid(torch.tensor([grid]), config)
    n, share = h * w, bucket.padded_length // RING_SIZE
    chips = sampled_rows(n, bucket.padded_length)
    assert len(chips) == RING_SIZE
    for chip, rows in enumerate(chips):
        first, last = chip * share, min((chip + 1) * share, n) - 1
        assert len(rows) == len(rows.unique()) == min(SAMPLED_ROWS_PER_CHIP, last - first + 1), chip
        assert torch.equal(rows, rows.sort().values), chip
        assert rows[0] == first and rows[-1] == last, chip
    if size == "large":
        assert (n - (RING_SIZE - 1) * share) % TILE_SIZE


def test_select_bucket_skips_buckets_that_do_not_serve_the_frame_count(config, expect_error):
    """A small grid goes to the shortest bucket that serves its frame count, past shorter ones that do not."""
    assert [select_bucket(config, t, 8, 8).padded_length for t in ALL_FRAME_COUNTS] == [1024, 1024, 6144, 2048]
    with expect_error(ValueError, "no bucket holds grid 5x8x8"):
        select_bucket(config, 5, 8, 8)


@pytest.mark.parametrize(
    "frame_counts, multiple", [((1,), 512), ((1, 2), 1024), ((1, 2, 4), 2048), ((1, 2, 3, 4), 6144)]
)
def test_bucket_length_multiple(config, expect_error, frame_counts, multiple):
    """The ring takes a bucket of that length for those frame counts, and not one 256 rows longer."""
    assert bucket_length_multiple(frame_counts) == multiple

    def with_length(padded_length: int):
        return dataclasses.replace(config, buckets=(BucketConfig(padded_length, OP_CONFIGS, frame_counts),))

    assert resolve_parallel(*RING_ARGUMENTS, with_length(multiple)).sp_factor == RING_SIZE
    with expect_error(ValueError, f"must be a multiple of {multiple}"):
        resolve_parallel(*RING_ARGUMENTS, with_length(multiple + 256))


@pytest.mark.parametrize("name", ["q_chunk_size", "k_chunk_size"])
def test_rejects_chunks_that_are_not_whole_tiles(config, expect_error, name):
    bucket = BucketConfig(ALL_FRAMES_LENGTH, op_configs=OP_CONFIGS._replace(**{name: 100}))
    with expect_error(ValueError, f"{name}=100 of the 6144-row bucket"):
        resolve_parallel(*RING_ARGUMENTS, dataclasses.replace(config, buckets=(bucket,)))


def test_check_buckets_rejects(config, expect_error):
    longest = BucketConfig(LONGEST_BUCKET_LENGTH, OP_CONFIGS)
    with expect_error(ValueError, "two buckets of the same length"):
        check_buckets(dataclasses.replace(config, buckets=(longest, longest)))
    # Every frame count needs a bucket for its largest grid.
    with expect_error(ValueError, "patches of 3-frame grids: the longest that serves them has 6144 rows"):
        buckets = (
            BucketConfig(ALL_FRAMES_LENGTH, OP_CONFIGS),
            BucketConfig(LONGEST_BUCKET_LENGTH, OP_CONFIGS, frame_counts=(1, 2, 4)),
        )
        check_buckets(dataclasses.replace(config, buckets=buckets))


@pytest.mark.parametrize("frame_counts", [(), (0, 1), (1, 5), (1, 1)], ids=str)
def test_check_buckets_rejects_frame_counts(config, expect_error, frame_counts):
    """No frame count, one outside 1 to `pos_emb_time`, or one given twice."""
    buckets = (
        BucketConfig(ALL_FRAMES_LENGTH, OP_CONFIGS, frame_counts),
        BucketConfig(LONGEST_BUCKET_LENGTH, OP_CONFIGS),
    )
    with expect_error(ValueError, "of the 6144-row bucket: expected one or more distinct counts from 1 to 4"):
        check_buckets(dataclasses.replace(config, buckets=buckets))
