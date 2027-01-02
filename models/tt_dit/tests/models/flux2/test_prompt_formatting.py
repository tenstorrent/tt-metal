# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from models.tt_dit.pipelines.flux2.prompt_encoder import _format_input


def test_mistral3_prompt_formatting_removes_image_placeholders() -> None:
    conversations = _format_input(["A [IMG]red cat[IMG]", "A blue dog"], system_message="Describe the scene.")

    assert [user["content"] for _, user in conversations] == [
        [{"type": "text", "text": "A red cat"}],
        [{"type": "text", "text": "A blue dog"}],
    ]
