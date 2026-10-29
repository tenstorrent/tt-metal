# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PLEUserState n-gram context on the host: a right-padded prefill keeps the context of its real tokens."""

import torch

from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState

EOS = 0


class ContextNGram:
    """Stand-in for Qwen38NGramEmbedding.forward: the next context is the last ngram_size - 1 ids it saw."""

    def forward(self, ids, previous_context):
        context = torch.cat([previous_context, ids], dim=1)[:, -previous_context.shape[1] :]
        return None, context


def test_ngram_context_ends_at_the_last_token():
    state = PLEUserState.empty(EOS, batch_size=2)

    state.ngram_forward(ContextNGram(), torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]))

    assert state.token_context.tolist() == [[3, 4], [7, 8]]


def test_ngram_context_of_a_padded_prefill_ends_at_the_last_real_token():
    state = PLEUserState.empty(EOS, batch_size=2)

    state.ngram_forward(ContextNGram(), torch.tensor([[1, 2, 3, 9], [5, 6, 7, 9]]), valid_len=3)

    assert state.token_context.tolist() == [[2, 3], [6, 7]]


def test_ngram_context_of_a_one_token_prompt_keeps_the_start_context():
    state = PLEUserState.empty(EOS, batch_size=1)

    state.ngram_forward(ContextNGram(), torch.tensor([[4, 9, 9, 9]]), valid_len=1)

    assert state.token_context.tolist() == [[EOS, 4]]
