# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-request state for Qwen3.8 Flash-Next n-gram hashing and TTNN PLE.

The n-gram context stays on CPU (integer hashing). PLE convolution history
stays on the TT device, as returned by ``Qwen38PLE.forward``. Do not share a
state instance between concurrent requests.
"""
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class PLEUserState:
    """State compatible with Qwen38NGramEmbedding and Qwen38PLE.

    token_context: [B, ngram_size-1] CPU int64 tensor, oldest first.
    conv_history: TTNN tensor [1,1,history_len,C] ROW_MAJOR, or None.
    """

    token_context: torch.Tensor
    conv_history: Optional[Any] = None

    @classmethod
    def empty(cls, eos_token_id: int, *, batch_size: int = 1, ngram_size: int = 3):
        if batch_size < 1 or ngram_size < 2:
            raise ValueError("batch_size must be positive and ngram_size >= 2")
        return cls(torch.full((batch_size, ngram_size - 1), int(eos_token_id), dtype=torch.long))

    def ngram_forward(self, ngram, input_ids):
        """Run host hashing/sparse lookup and return a TTNN embedding tensor."""
        embeddings, next_context = ngram.forward(input_ids, previous_context=self.token_context)
        self.token_context = next_context.detach().to(device="cpu", dtype=torch.long).clone()
        return embeddings

    def ple_forward(self, ple, hyper_input, ngram_embeddings, *, conv_mask=None):
        """Run TTNN PLE, save new convolution history, return injection tensor.

        The caller must add the injection to the four-stream residual once.
        """
        injection, next_history = ple.forward(
            hyper_input=hyper_input,
            ngram_embeddings=ngram_embeddings,
            history=self.conv_history,
            conv_mask=conv_mask,
        )
        old_history = self.conv_history
        self.conv_history = next_history
        if old_history is not None and old_history is not next_history:
            import ttnn

            ttnn.deallocate(old_history)
        return injection

    def reset(self, eos_token_id: int, *, release_device: bool = True):
        """Reset request boundaries. Releasing device history is optional."""
        self.token_context.fill_(int(eos_token_id))
        if release_device and self.conv_history is not None:
            import ttnn

            ttnn.deallocate(self.conv_history)
        self.conv_history = None


class PLEStateBank(dict):
    """Manage isolated state for independent request IDs (not thread-safe)."""

    def get_or_create(self, request_id, eos_token_id: int, *, batch_size=1, ngram_size=3):
        if request_id not in self:
            self[request_id] = PLEUserState.empty(eos_token_id, batch_size=batch_size, ngram_size=ngram_size)
        return self[request_id]

    def release(self, request_id, eos_token_id: int):
        state = self.pop(request_id, None)
        if state is not None:
            state.reset(eos_token_id)
