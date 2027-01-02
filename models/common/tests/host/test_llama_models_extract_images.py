# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.common.llama_models import extract_images_from_messages


def test_extract_images_ignores_string_message_content():
    messages = [{"role": "user", "content": "describe this image"}]
    assert extract_images_from_messages(messages) == []


def test_extract_images_accepts_single_content_dict():
    image = object()
    messages = [{"role": "user", "content": {"type": "image", "image": image}}]
    assert extract_images_from_messages(messages) == [image]


def test_extract_images_from_list_content():
    image = object()
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "image": image}]}]
    assert extract_images_from_messages(messages) == [image]
