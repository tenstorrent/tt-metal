# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the output resize behind demo_i2i.py --infer-align-image-size. No device needed."""

import pytest
import torch
from PIL import Image

from models.experimental.hunyuan_image_3_0.demo.demo_i2i import _load_cond_images, _save_output
from models.experimental.hunyuan_image_3_0.ref.image_processor import HunyuanImage3ImageProcessor


@pytest.fixture(scope="module")
def proc():
    return HunyuanImage3ImageProcessor({"vit_type": "siglip2-so400m-patch16-naflex"})


def _run(proc, tmp_path, cond_size, *, infer_align, out_size=None):
    """Sizes of the decoded image and of the file the demo saves for it, for one cond image of cond_size."""
    cond_path, out_path = tmp_path / "cond.png", tmp_path / "out.png"
    Image.new("RGB", cond_size).save(cond_path)
    cond_list, _ = _load_cond_images(proc, [str(cond_path)], infer_align=infer_align)
    width, height = out_size or (int(v) for v in proc.vae_reso_group.get_target_size(*cond_size))
    _save_output(proc, torch.zeros(1, 3, height, width), cond_list, str(out_path), infer_align=infer_align)
    with Image.open(out_path) as saved:
        return (width, height), saved.size


@pytest.mark.parametrize("cond_size", [(1280, 1024), (1080, 1350), (1200, 800), (2560, 1080), (1170, 2532)])
def test_output_takes_cond_aspect(proc, tmp_path, cond_size):
    bucket, size = _run(proc, tmp_path, cond_size, infer_align=True)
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
def test_output_size_is_kept(proc, tmp_path, cond_size, out_size, infer_align):
    bucket, size = _run(proc, tmp_path, cond_size, infer_align=infer_align, out_size=out_size)
    assert size == bucket
