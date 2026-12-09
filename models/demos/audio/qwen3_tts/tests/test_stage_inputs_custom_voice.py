# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""A vLLM-Omni CustomVoice request's `additional_information` -> the pipeline's prompt.

Host only. Needs the CustomVoice checkpoint at the ambient size, for its speakers.

Run:
    pytest -svv models/demos/audio/qwen3_tts/tests/test_stage_inputs_custom_voice.py
"""

import pytest
import torch

from models.demos.audio.qwen3_tts import stage_inputs
from models.demos.audio.qwen3_tts.tests.checkpoints import use_release
from models.demos.audio.qwen3_tts.tt.ttnn_qwen3_pipeline import (
    HostEmbeddings,
    build_custom_voice_prefill,
    build_streaming_prefill,
)

TEXT = "This voice is one of the checkpoint's own speakers."
SPEAKER = "ryan"
LANGUAGE = "English"


@pytest.fixture(scope="module")
def custom_voice_checkpoint():
    yield from use_release("custom_voice")


@pytest.fixture(scope="module")
def tables(custom_voice_checkpoint):
    return HostEmbeddings()


def _info(**fields):
    info = {"task_type": ["CustomVoice"], "text": [TEXT], "language": [LANGUAGE], "speaker": [SPEAKER]}
    info.update({key: [value] for key, value in fields.items()})
    return info


@pytest.mark.parametrize(
    "fields, builder, streams",
    [
        ({}, build_custom_voice_prefill, False),
        ({"non_streaming_mode": True}, build_custom_voice_prefill, False),
        ({"non_streaming_mode": False}, build_streaming_prefill, True),
        ({"non_streaming_mode": False, "instruct": "Speak slowly."}, build_streaming_prefill, True),
    ],
)
def test_the_payload_selects_the_builder_upstream_would(tables, fields, builder, streams):
    """CustomVoice sends the whole text up front unless told to stream it, as upstream does."""
    expected = builder(TEXT, SPEAKER, LANGUAGE, tables, fields.get("instruct"))[0]
    length = expected.shape[1]

    embeddings, feed = stage_inputs.build_stage_prefill(_info(**fields), None, length, tables)

    assert torch.equal(embeddings, expected)
    assert (feed is not None) == streams


def test_a_request_without_a_task_type_is_custom_voice(tables):
    info = _info(non_streaming_mode=False)
    del info["task_type"]
    expected, _ = build_streaming_prefill(TEXT, SPEAKER, LANGUAGE, tables)

    embeddings, _ = stage_inputs.build_stage_prefill(info, None, expected.shape[1], tables)

    assert torch.equal(embeddings, expected)


def test_a_request_without_a_speaker_is_refused(tables, expect_error):
    info = _info()
    del info["speaker"]
    with expect_error(ValueError, "needs a speaker"):
        stage_inputs.build_stage_prefill(info, None, 64, tables)


def test_an_unknown_speaker_is_refused(tables, expect_error):
    with expect_error(ValueError, "unknown speaker"):
        stage_inputs.build_stage_prefill(_info(speaker="nobody"), None, 64, tables)
