# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from models.experimental.yunet.demo import demo


@pytest.fixture
def decode(monkeypatch, tmp_path):
    weights = tmp_path / "weights.pth"
    weights.touch()
    monkeypatch.setattr(demo, "get_default_weights_path", lambda: weights)
    monkeypatch.setattr(demo, "load_torch_model", lambda _: SimpleNamespace(to=lambda dtype: None))
    monkeypatch.setattr(demo, "create_yunet_model", lambda *args: lambda tensor: (None, None, None, None))
    monkeypatch.setattr(demo.cv2, "imread", lambda _: np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(demo.cv2, "imwrite", lambda *args: True)
    monkeypatch.setattr(demo.ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(demo.ttnn, "synchronize_device", lambda _: None)
    decode = Mock(return_value=[])
    monkeypatch.setattr(demo, "decode_detections", decode)
    return decode


@pytest.mark.parametrize("kwargs, expected", [({}, 0.35), ({"threshold": 0.75}, 0.75)])
def test_demo_threshold_reaches_decoder(decode, kwargs, expected):
    demo.run_yunet_demo(None, "unused.jpg", input_size=2, **kwargs)
    assert decode.call_args.kwargs["threshold"] == expected


def test_cli_threshold_reaches_decoder(decode, monkeypatch, tmp_path):
    image = tmp_path / "input.jpg"
    image.touch()
    monkeypatch.setattr(sys, "argv", ["demo.py", "--input", str(image), "--iterations", "1", "--threshold", "0.85"])
    monkeypatch.setattr(demo.ttnn, "open_device", lambda **kwargs: None)
    monkeypatch.setattr(demo.ttnn, "close_device", lambda _: None)
    assert demo.main() == 0
    assert decode.call_args.kwargs["threshold"] == 0.85
