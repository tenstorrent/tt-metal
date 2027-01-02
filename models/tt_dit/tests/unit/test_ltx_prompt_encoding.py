# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import torch

from models.tt_dit.pipelines.ltx.pipeline_ltx import LTXPipeline


def test_encode_prompts_strips_whitespace_and_reuses_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_DIT_CACHE_DIR", str(tmp_path))
    pipeline = LTXPipeline.__new__(LTXPipeline)
    pipeline.checkpoint_name = None
    pipeline.gemma_path = None
    pipeline.mode = "av"
    embeddings = [(torch.tensor([1.0]), None), (torch.tensor([2.0]), None)]
    pipeline.gemma_encoder_pair = Mock()
    pipeline.gemma_encoder_pair.encode.return_value = embeddings

    prompts = ["A cat  playing piano", "blurry video"]
    padded_prompts = [" A cat  playing piano\n", "\tblurry video  "]
    assert pipeline.encode_prompts(padded_prompts) is embeddings
    pipeline.gemma_encoder_pair.encode.assert_called_once_with(prompts)

    assert pipeline._device_embed_cache_path(padded_prompts) == pipeline._device_embed_cache_path(prompts)
    cached = pipeline.encode_prompts(prompts)
    torch.testing.assert_close(cached, embeddings)
    pipeline.gemma_encoder_pair.encode.assert_called_once_with(prompts)
