# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from PIL import Image

from models.experimental.vad.demo.dataset import SequenceFrame
from models.experimental.vad.demo.demo import IMAGE_HEIGHT, IMAGE_MEAN_BGR, IMAGE_WIDTH, _load_manifest_images


@pytest.mark.parametrize(
    "source_size, resized_size",
    [
        ((1920, 1080), (640, 360)),
        ((2048, 900), (640, 281)),
        ((1280, 1024), (480, 384)),
        ((1601, 904), (640, 362)),
    ],
)
def test_load_manifest_images_fit_canvas(tmp_path, source_size, resized_size):
    path = tmp_path / "camera.png"
    rgb = (32, 96, 160)
    Image.new("RGB", source_size, rgb).save(path)
    source_matrix = ((1000, 0, 800, 10), (0, 1000, 450, 20), (0, 0, 1, 0), (0, 0, 0, 1))
    frame = SequenceFrame("frame", "scene", 0, (path,), (source_matrix,), (0.0,) * 18)

    images, matrices = _load_manifest_images(frame)

    width, height = resized_size
    source_width, source_height = source_size
    assert images.shape == (1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    np.testing.assert_allclose(images[0, :, height - 1, width - 1].numpy(), np.subtract(rgb[::-1], IMAGE_MEAN_BGR))
    assert images[0, :, height:, :].count_nonzero().item() == 0
    assert images[0, :, :, width:].count_nonzero().item() == 0
    assert len(matrices) == 1
    row_scales = np.array([width / source_width, height / source_height, 1, 1])
    expected_matrix = np.asarray(source_matrix) * row_scales[:, None]
    np.testing.assert_allclose(matrices[0], expected_matrix)
