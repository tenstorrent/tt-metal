# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from models.demos.multimodal.lfm25_vl.tt.e2e_model import Lfm25VlMultimodalGenerator
from models.demos.multimodal.lfm25_vl.tt.short_conv import TtLfm2ShortConv
from models.ttt_compat.tt.generator import Generator


def test_cold_prefill_preserves_request_length(monkeypatch):
    conv = TtLfm2ShortConv.__new__(TtLfm2ShortConv)
    conv.L_cache = 3
    conv.max_batch_size = 1
    conv._conv_state_host = torch.zeros(1, 2, 1)
    conv._replicated_to_torch = lambda rows: rows

    generator = Lfm25VlMultimodalGenerator.__new__(Lfm25VlMultimodalGenerator)
    generator.model = [
        SimpleNamespace(args=SimpleNamespace(max_batch_size=1), set_prefill_valid_lens=conv.set_prefill_valid_len)
    ]
    generator.data_parallel = 1
    generator.already_warmed_up_prefill = False
    rows = torch.arange(128, dtype=torch.float32).reshape(1, 128, 1)

    def prefill(self, tokens, *, warmup_prefill, **kwargs):
        if warmup_prefill and not self.already_warmed_up_prefill:
            self.already_warmed_up_prefill = True
            self.prefill_forward_text(tokens, prompt_lens=[128], warmup_prefill=False)
        conv._update_state_from_prefill(rows, user_id=0)

    monkeypatch.setattr(Generator, "prefill_forward_text", prefill)
    generator.prefill_forward_text(torch.zeros((1, 128), dtype=torch.long), prompt_lens=[100])
    torch.testing.assert_close(conv._conv_state_host, rows[:, 98:100])


def test_short_conv_consumes_prompt_length_override():
    conv = TtLfm2ShortConv.__new__(TtLfm2ShortConv)
    conv.L_cache = 3
    conv.max_batch_size = 1
    conv._conv_state_host = torch.zeros(1, 2, 1)
    conv._replicated_to_torch = lambda rows: rows
    rows = torch.arange(128, dtype=torch.float32).reshape(1, 128, 1)

    conv.set_prefill_valid_len({0: 100})
    conv._update_state_from_prefill(rows, user_id=0)
    torch.testing.assert_close(conv._conv_state_host, rows[:, 98:100])

    conv.reset_conv_state()
    conv._update_state_from_prefill(rows, user_id=0)
    torch.testing.assert_close(conv._conv_state_host, rows[:, 126:128])
