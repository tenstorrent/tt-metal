# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from models.experimental.vibevoice.tt import ttnn_vibevoice_lm as lm_module


# This test runs on mocks, so it must not wait for the downloads in conftest.py.
@pytest.fixture(scope="session", autouse=True)
def vibevoice_demo_resources():
    pass


@pytest.fixture(scope="session", autouse=True)
def vibevoice_model_weights():
    pass


def test_one_token_prefill_tail_uses_full_prefix(monkeypatch):
    ttnn = Mock()
    monkeypatch.setattr(lm_module, "ttnn", ttnn)

    def tensor(shape):
        return SimpleNamespace(shape=shape, dtype=ttnn.bfloat16)

    def slice_tensor(_, start, end, **kwargs):
        return tensor([last - first for first, last in zip(start, end)])

    def passthrough(x, *args, **kwargs):
        return x

    ttnn.slice.side_effect = slice_tensor
    ttnn.linear.side_effect = passthrough
    ttnn.rms_norm.side_effect = passthrough
    ttnn.add.side_effect = passthrough
    ttnn.experimental.nlp_create_qkv_heads.side_effect = lambda x, **kwargs: (x, x, x)
    monkeypatch.setattr(lm_module, "_apply_rope_interleaved_ttnn", passthrough)

    lm = lm_module.TTVibeVoiceLM.__new__(lm_module.TTVibeVoiceLM)
    lm.cfg = lm_module.DecoderConfig(num_hidden_layers=1)
    lm.w = Mock()
    lm.w.layers = [Mock(qkv_bias=None)]
    lm._cos_tt = lm._sin_tt = lm._rope_trans_f32 = None
    lm._mask_tt = None
    lm.scale = 1.0
    lm._causal_mask = Mock()
    lm._ffn_layer = passthrough
    lm._decode_attn_row0_on_b2 = Mock()

    keys, values = object(), object()
    cache = lm_module.KVCache([keys], [values], max_seq=320, batch=2)

    lm.prefill_embeds(tensor([1, 1, 257, lm.cfg.hidden_size]), kv_cache=cache)

    assert lm._causal_mask.call_args_list == [call(256, 256), call(1, 257)]
    assert [(args[0], args[2], kwargs["update_idx"]) for args, kwargs in ttnn.fill_cache.call_args_list] == [
        (keys, 0, 0),
        (values, 0, 0),
        (keys, 0, 256),
        (values, 0, 256),
    ]
    lm._decode_attn_row0_on_b2.assert_not_called()

    monkeypatch.setattr(lm, "_embed", passthrough)
    lm.decode_step(tensor([1, 1, 1, lm.cfg.hidden_size]), start_pos=257, kv_cache=cache)
    lm._decode_attn_row0_on_b2.assert_called_once()
