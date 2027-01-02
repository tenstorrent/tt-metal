# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

from models.tt_dit.parallel.config import EncoderParallelConfig
from models.tt_dit.pipelines.motif import text_encoder


def test_motif_text_encoder_preserves_padding_embeddings(monkeypatch):
    clip_encoder = Mock()
    t5_encoder = Mock()
    monkeypatch.setattr(text_encoder, "CLIPTokenizerEncoderPair", clip_encoder)
    monkeypatch.setattr(text_encoder, "T5TokenizerEncoderPair", t5_encoder)

    text_encoder.TextEncoder(
        ccl_manager=SimpleNamespace(mesh_device=None),
        parallel_config=EncoderParallelConfig.from_tuple((1, 0)),
        enable_t5=True,
        use_torch_clip_encoder=True,
        use_torch_t5_encoder=True,
    )

    masking = [call.kwargs["zero_masking"] for call in clip_encoder.call_args_list + t5_encoder.call_args_list]
    assert masking == [False, False, False]
