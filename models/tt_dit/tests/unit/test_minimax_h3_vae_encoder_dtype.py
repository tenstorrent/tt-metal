# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only check of the dtype the H3 pipeline builds its VAE encoder in. In bfloat16 a start picture's latent
loses gain (0.9865 against the float32 encode), which still produces video, so the default is pinned here."""

import inspect

import pytest

import ttnn

from ...pipelines.minimax_h3 import pipeline_minimax_h3 as pipeline


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, ttnn.float32), ("0", ttnn.float32), ("", ttnn.float32), ("1", ttnn.bfloat16)],
)
def test_vae_encoder_dtype(monkeypatch, value, expected):
    monkeypatch.delenv(pipeline._VAE_ENCODER_BF16_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(pipeline._VAE_ENCODER_BF16_ENV, value)
    assert pipeline._vae_encoder_dtype() == expected


def test_the_pipeline_builds_its_vae_with_that_dtype():
    assert "dtype=_vae_encoder_dtype()" in inspect.getsource(pipeline.MiniMaxH3Pipeline)
