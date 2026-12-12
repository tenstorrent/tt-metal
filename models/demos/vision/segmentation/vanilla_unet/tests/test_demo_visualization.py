# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch

from models.demos.vision.segmentation.vanilla_unet.demo import demo


def test_demo_keeps_contours_at_the_probability_threshold(monkeypatch, tmp_path):
    logits = torch.full((1, 1, 3, 3), -0.1)
    logits[0, 0, 1, 1] = 0.1
    mask = torch.zeros_like(logits)
    monkeypatch.setattr(demo, "PRED_DIR", tmp_path)
    monkeypatch.setattr(demo, "get_weights_path", lambda _: None)
    monkeypatch.setattr(demo, "load_reference_model", lambda _: None)
    monkeypatch.setattr(demo.demo_utils, "data_loader", lambda _: [(torch.zeros((1, 1, 3, 3, 3)), mask)])
    monkeypatch.setattr(demo, "run_torch_inference", lambda *_: logits)
    images = []
    monkeypatch.setattr(demo, "imsave", lambda _, image: images.append(image))
    save_visualization = demo.save_visualization

    def check_probabilities(probabilities, truth, output_path):
        expected = torch.sigmoid(logits).numpy()
        np.testing.assert_allclose(probabilities, expected)
        save_visualization(probabilities, truth, output_path)
        np.testing.assert_array_equal(probabilities, expected)

    monkeypatch.setattr(demo, "save_visualization", check_probabilities)
    demo.run_unet_demo_single_image(None, None, None, True, 1, resolution=(3, 3))

    (image,) = images
    expected_contour = np.zeros((3, 3), dtype=bool)
    expected_contour[1, 1] = True
    np.testing.assert_array_equal((image == [255, 0, 0]).all(axis=-1), expected_contour)
