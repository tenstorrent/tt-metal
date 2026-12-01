# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import time

import librosa
import pytest
import torch
from loguru import logger
from transformers import AutoFeatureExtractor, WhisperModel

import ttnn

from ....pipelines.longcat_avatar.whisper_encoder import WhisperGroupedEncoder
from ....utils.check import assert_quality

CHECKPOINT_DIR = os.environ.get("LONGCAT_AVATAR_DIR", "")
EXAMPLES_DIR = os.environ.get("LONGCAT_AVATAR_EXAMPLES", "")


@pytest.mark.parametrize("mesh_device", [(4, 8), (1, 1)], ids=["4x8", "1x1"], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_longcat_avatar_whisper(mesh_device: ttnn.MeshDevice) -> None:
    if not CHECKPOINT_DIR or not EXAMPLES_DIR:
        pytest.skip("set LONGCAT_AVATAR_DIR and LONGCAT_AVATAR_EXAMPLES")

    whisper_dir = os.path.join(CHECKPOINT_DIR, "whisper-large-v3")
    extractor = AutoFeatureExtractor.from_pretrained(whisper_dir)
    encoder = WhisperModel.from_pretrained(whisper_dir).float().eval().encoder

    speech, sample_rate = librosa.load(
        os.path.join(EXAMPLES_DIR, "single", "man.mp3"), sr=16000, offset=5.0, duration=5.0
    )
    mel = extractor(speech, sampling_rate=sample_rate, return_tensors="pt").input_features

    with torch.no_grad():
        t0 = time.time()
        hidden = torch.stack(encoder(mel, output_hidden_states=True).hidden_states, dim=2)
        logger.info(f"host encoder {time.time() - t0:.2f} s")
    expected = torch.stack([*(hidden[:, :, i : i + 8].mean(dim=2) for i in (0, 8, 16, 24)), hidden[:, :, 32]], dim=2)

    tt_encoder = WhisperGroupedEncoder(encoder, mesh_device)
    for run in ("cold", "warm", "warm"):
        t0 = time.time()
        actual = tt_encoder(mel)
        logger.info(f"device encoder ({run}) {time.time() - t0:.3f} s")

    # only the frames covering the speech are used; the rest is padding up to 30 s
    used = len(speech) * 50 // sample_rate
    for g in range(expected.shape[2]):
        logger.info(f"group {g}:")
        assert_quality(expected[:, :used, g], actual[:, :used, g], pcc=0.99)
