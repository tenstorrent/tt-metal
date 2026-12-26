# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from PIL import Image

from models.tt_dit.pipelines.fibo.vlm import Vlm, VlmOutput


@pytest.mark.parametrize("edit", [True, False], ids=["edit", "non_edit"])
def test_generate_caption_json_fields(monkeypatch, edit: bool) -> None:
    fields = {
        "objects": '[{"name": "cat", "color": ""}]',
        "lighting": {"type": "daylight"},
        "aesthetics": '{"palette": "warm"}',
        "context": "[]",
        "short_description": "A cat in sunlight.",
    }
    if edit:
        fields["edit_instruction"] = "Make the cat orange."

    vlm = Vlm.__new__(Vlm)
    vlm._edit = edit
    output = VlmOutput(text=json.dumps(fields), prompt_tokens=0, completion_tokens=0)
    monkeypatch.setattr(vlm, "generate_raw", lambda *args, **kwargs: output)

    with Image.new("RGB", (1, 1)) as image:
        caption = json.loads(vlm.generate("Make the cat orange.", image=image, seed=0, traced=False))

    if edit:
        assert caption == {
            "objects": [{"name": "cat"}],
            "lighting": {"type": "daylight"},
            "aesthetics": {"palette": "warm"},
            "short_description": "A cat in sunlight.",
            "edit_instruction": "Make the cat orange.",
        }
    else:
        assert caption == fields
