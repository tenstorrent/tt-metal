# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer


def test_runtime_kv_positions_forwarded_to_attention():
    class FakeAttention:
        def __init__(self):
            self.calls = []

        def forward_prefill(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "attention_output"

    class FakeLayer:
        is_linear = False
        attention = FakeAttention()

    layer = FakeLayer()
    position_tensor = object()

    result = Qwen38FlashNextDecoderLayer._attend(
        layer,
        x="hidden",
        mode="prefill",
        cos="cos",
        sin="sin",
        position_tensor=None,
        position=None,
        chunk_size=2048,
        valid_len=None,
        start=2048,
        runtime_kv_positions=position_tensor,
    )

    assert result == "attention_output"
    assert len(layer.attention.calls) == 1

    args, kwargs = layer.attention.calls[0]
    assert kwargs["start"] == 2048
    assert kwargs["runtime_kv_positions"] is position_tensor
