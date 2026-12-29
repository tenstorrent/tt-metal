# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the output resize behind demo_i2i.py --infer-align-image-size. No device needed."""

import pytest
from PIL import Image

from models.experimental.hunyuan_image_3_0.ref.image_processor import HunyuanImage3ImageProcessor


@pytest.fixture(scope="module")
def proc():
    return HunyuanImage3ImageProcessor({"vit_type": "siglip2-so400m-patch16-naflex"})


def _run(proc, cond_size, *, infer_align, out_size=None):
    """Sizes of the generated image before and after postprocess_outputs, for one cond image of cond_size."""
    cond, _ = proc.get_image_with_size(
        Image.new("RGB", cond_size), return_type="vae_vit", random_crop="resize" if infer_align else "center"
    )
    bucket = out_size or tuple(int(v) for v in proc.vae_reso_group.get_target_size(*cond_size))
    out = proc.postprocess_outputs([Image.new("RGB", bucket)], [[cond]], infer_align_image_size=infer_align)[0]
    return bucket, out.size


@pytest.mark.parametrize("cond_size", [(1280, 1024), (1080, 1350), (1200, 800), (2560, 1080), (1170, 2532)])
def test_output_takes_cond_aspect(proc, cond_size):
    bucket, size = _run(proc, cond_size, infer_align=True)
    assert size != bucket
    assert size[0] / size[1] == pytest.approx(cond_size[0] / cond_size[1], rel=2e-3)
    assert size[0] * size[1] == pytest.approx(1024 * 1024, rel=2e-3)


@pytest.mark.parametrize(
    "cond_size, out_size, infer_align",
    [
        ((1280, 1024), None, False),
        ((1024, 1024), None, True),
        ((1280, 1024), (1024, 1024), True),
    ],
    ids=["option_off", "aspect_already_matches", "other_bucket"],
)
def test_output_size_is_kept(proc, cond_size, out_size, infer_align):
    bucket, size = _run(proc, cond_size, infer_align=infer_align, out_size=out_size)
    assert size == bucket
