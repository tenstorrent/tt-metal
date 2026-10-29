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
    conv_history: row-sharded TTNN tensor with local shape
    [1,1,history_len,C] ROW_MAJOR, or None.
    Each DP mesh row maintains independent convolution history.
    """

    token_context: torch.Tensor
    conv_history: Optional[Any] = None

    @classmethod
    def empty(cls, eos_token_id: int, *, batch_size: int = 1, ngram_size: int = 3):
        if batch_size < 1 or ngram_size < 2:
            raise ValueError("batch_size must be positive and ngram_size >= 2")
        return cls(torch.full((batch_size, ngram_size - 1), int(eos_token_id), dtype=torch.long))

    def ngram_forward(self, ngram, input_ids, valid_len=None):
        """Run host hashing/sparse lookup and return a TTNN embedding tensor.

        valid_len: the first valid_len ids are real, the rest right padding; the next context ends at the last real
        id (n-grams look back, so the padding does not change the real positions' embeddings)."""
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu")
        if ids.ndim != 2:
            raise ValueError("Expected input_ids [B,T]")
        if ids.shape[0] != self.token_context.shape[0]:
            raise ValueError(
                f"Input batch size {ids.shape[0]} does not match "
                f"token-context batch size {self.token_context.shape[0]}"
            )

        embeddings, next_context = ngram.forward(ids, previous_context=self.token_context)
        if valid_len is not None:
            next_context = torch.cat([self.token_context, ids[:, :valid_len]], dim=1)[:, -next_context.shape[1] :]
        self.token_context = next_context.detach().to(device="cpu", dtype=torch.long).clone()
        return embeddings

    def ple_forward(self, ple, hyper_input, ngram_embeddings, *, conv_mask=None, valid_len=None):
        """Run TTNN PLE, save new convolution history, return injection tensor.

        The caller must add the injection to the four-stream residual once.
        valid_len: real positions of a right-padded prefill; the saved history ends at the last real one.
        """
        injection, next_history = ple.forward(
            hyper_input=hyper_input,
            ngram_embeddings=ngram_embeddings,
            history=self.conv_history,
            conv_mask=conv_mask,
            valid_len=valid_len,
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

    def get_or_create(self, request_id, eos_token_id: int, *, batch_size: int, ngram_size: int = 3):
        """Get or create request state with an explicit number of DP streams.

        On Galaxy, batch_size must match the number of DP mesh rows.
        Existing states cannot be reused with incompatible dimensions.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if ngram_size < 2:
            raise ValueError("ngram_size must be >= 2")

        if request_id not in self:
            self[request_id] = PLEUserState.empty(
                eos_token_id,
                batch_size=batch_size,
                ngram_size=ngram_size,
            )
        else:
            state = self[request_id]
            expected_shape = (batch_size, ngram_size - 1)
            if tuple(state.token_context.shape) != expected_shape:
                raise ValueError(
                    f"Existing state for request {request_id!r} has "
                    f"token_context shape {tuple(state.token_context.shape)}, "
                    f"expected {expected_shape}"
                )

        return self[request_id]

    def release(self, request_id, eos_token_id: int):
        state = self.pop(request_id, None)
        if state is not None:
            state.reset(eos_token_id)
