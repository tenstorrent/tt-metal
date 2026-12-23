# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the single- and multi-reference rules and the reference token layout. No device needed.

The canvas sizes are BFL's own (reference/src/flux3/pipeline.py reference_canvas and prepare_multi_reference, evaluated
on these inputs). A reference padded to its token bucket must put every masked row (text past attended_text_length,
the bucket's pad, alignment) after every attended row, and a reference that fills its bucket must keep the unpadded
layout.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from ....models.transformers.flux3_klein.transformer_flux3_klein import TOKEN_MODES, Flux3KleinSequenceLayout
from ....models.vae.vae_flux3_klein import Flux3KleinVae
from ....pipelines.flux3_klein.pipeline_flux3_klein import (
    MAX_REFERENCES,
    MULTI_REFERENCE_TOKEN_BUCKETS,
    REFERENCE_TOKEN_BUCKETS,
    prepare_multi_reference,
    prepare_reference,
    reference_bucket,
    reference_canvas,
)

BFL_CANVAS = {
    (1024, 1024): ((1024, 1024), (1024, 1024)),
    (4000, 3000): ((2341, 1756), (2352, 1760)),
    (1600, 900): ((1600, 900), (1600, 912)),
    (900, 1600): ((900, 1600), (912, 1600)),
    (5000, 5000): ((2048, 2048), (2048, 2048)),
    (4096, 1024): ((4096, 1024), (4096, 1024)),
    (8000, 1000): ((4096, 512), (4096, 512)),
    (300, 200): ((300, 200), (304, 208)),
    (50, 40): ((50, 40), (64, 64)),
    (2048, 2048): ((2048, 2048), (2048, 2048)),
    (1366, 768): ((1366, 768), (1376, 768)),
    (3840, 2160): ((2717, 1528), (2720, 1536)),
}

BFL_MULTI = {
    (1024, 1024): (1024, 1024),
    (2048, 2048): (1024, 1024),
    (4000, 3000): (1168, 880),
    (1600, 900): (1360, 768),
    (300, 200): (288, 192),
    (3840, 2160): (1360, 768),
    (1366, 768): (1360, 752),
    (50, 40): (48, 32),
}


@pytest.mark.parametrize("size", list(BFL_CANVAS))
def test_reference_canvas_matches_bfl(size):
    assert reference_canvas(*size) == BFL_CANVAS[size]


@pytest.mark.parametrize("size", [(1600, 900), (300, 200), (2048, 2048), (3840, 2160)])
def test_prepare_reference(size):
    torch.manual_seed(0)
    pixels = torch.randint(0, 256, (size[1], size[0], 3), dtype=torch.uint8).numpy()
    out = prepare_reference(Image.fromarray(pixels))
    fit, canvas = BFL_CANVAS[size]
    assert out.size == canvas
    tokens = (canvas[0] // 16) * (canvas[1] // 16)
    assert tokens <= REFERENCE_TOKEN_BUCKETS[-1]
    if fit == size and canvas != size:
        left, top = (canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2
        inner = torch.from_numpy(np.asarray(out))[top : top + size[1], left : left + size[0]]
        assert torch.equal(inner, torch.from_numpy(pixels))


def test_reference_bucket(expect_error):
    assert reference_bucket(1) == REFERENCE_TOKEN_BUCKETS[0]
    assert reference_bucket(4096) == 4096
    assert reference_bucket(4097) == REFERENCE_TOKEN_BUCKETS[1]
    assert reference_bucket(16384) == 16384
    with expect_error(ValueError, "16385 reference tokens exceed 16384"):
        reference_bucket(16385)


def test_encode_refuses_a_side_off_the_16_pixel_grid(expect_error):
    with expect_error(ValueError, "reference sides must be multiples of 16, got 1032x1024"):
        Flux3KleinVae.encode(None, Image.new("RGB", (1032, 1024)))


@pytest.mark.parametrize("size", list(BFL_MULTI))
def test_prepare_multi_reference_matches_bfl(size):
    assert prepare_multi_reference(Image.new("RGB", size)).size == BFL_MULTI[size]


def test_multi_reference_buckets(expect_error):
    assert MAX_REFERENCES == 10
    assert MULTI_REFERENCE_TOKEN_BUCKETS == (4096, 8192, 16384, 40960)
    for n in (1, 2, 4, 10):
        assert reference_bucket(n * 4096, MULTI_REFERENCE_TOKEN_BUCKETS) == n * 4096
    assert reference_bucket(4097, MULTI_REFERENCE_TOKEN_BUCKETS) == 8192
    assert reference_bucket(3 * 4096, MULTI_REFERENCE_TOKEN_BUCKETS) == 16384
    with expect_error(ValueError, "40961 reference tokens exceed 40960"):
        reference_bucket(40961, MULTI_REFERENCE_TOKEN_BUCKETS)


def _layout(
    attended_reference_length: int,
    reference_length: int,
    text: int = 512,
    attended_text_length: int = 300,
    image: int = 4096,
    sp: int = 8,
):
    return Flux3KleinSequenceLayout(
        sp,
        {"image": image, "image_cond": reference_length, "text": text},
        attended_text_length,
        attended_reference_length,
    )


@pytest.mark.parametrize(
    "attended_reference_length, reference_length",
    [(4096, 4096), (2584, 4096), (10625, 16384), (16384, 16384), (0, 0), (8192, 8192), (12288, 16384), (40960, 40960)],
)
def test_masked_rows_after_attended(attended_reference_length, reference_length):
    layout = _layout(attended_reference_length, reference_length)
    rows = layout.single_rows()
    assert len(rows) == layout.total
    attended = layout.attended()
    assert attended == 4096 + attended_reference_length + 300
    head = rows[:attended]
    assert sum(m == "image" for m, _ in head) == 4096
    assert sorted(i for m, i in head if m == "image_cond") == list(range(attended_reference_length))
    assert sorted(i for m, i in head if m == "text") == list(range(300))
    ids = layout.mode_ids()
    assert len(ids) == layout.total_padded
    assert ids[: layout.total].tolist() == [TOKEN_MODES.index(m) for m, _ in rows]
    assert len(layout.single_stage_gather_indices()) == layout.total_padded


def test_full_bucket_keeps_unpadded_layout():
    full = _layout(4096, 4096)
    legacy = Flux3KleinSequenceLayout(8, {"image": 4096, "image_cond": 4096, "text": 512}, 300)
    assert full.single_rows() == [(m, i) for m in legacy.modes for i in range(legacy.lengths[m])]
    assert torch.equal(full.single_stage_gather_indices(), legacy.single_stage_gather_indices())
    assert torch.equal(full.mode_ids(), legacy.mode_ids())
