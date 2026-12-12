# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from PIL import Image

from models.common.llama_models import encode_content


def test_encode_content_preserves_images_in_nested_lists():
    image = Image.new("RGB", (1, 1))
    images = []
    content = ["hello", [{"type": "text", "text": "world"}, image]]
    assert encode_content(content, images, "<image>") == "hello\nworld\n<image>"
    assert images == [image]
