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
    [1,1,history_len,C] (TILE fp32 with the tiled PLE conv, else ROW_MAJOR bf16), or None.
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

    def ple_forward(self, ple, hyper_input, ngram_embeddings, *, conv_mask=None, valid_len=None, history_select=None):
        """Run TTNN PLE, save new convolution history, return injection tensor.

        The caller must add the injection to the four-stream residual once.
        valid_len: real positions of a right-padded prefill; the saved history ends at the last real one.
        history_select: see Qwen38PLE._conv (per-row history for rows whose sequence ends inside the chunk, or that
        only wait); overrides valid_len.
        """
        injection, next_history = ple.forward(
            hyper_input=hyper_input,
            ngram_embeddings=ngram_embeddings,
            history=self.conv_history,
            conv_mask=conv_mask,
            valid_len=valid_len,
            history_select=history_select,
        )
        self.keep_history(next_history)
        return injection

    def keep_history(self, next_history):
        """Make next_history the conv history: always copied into the history's own buffer, so the history keeps its
        device address (a captured decode trace reads and writes it there). The buffer is allocated when there is
        none of next_history's shape yet: the eager step that does so still runs the copy, so a traced step (which
        finds the buffer and only copies) has its program compiled."""
        import ttnn

        old = self.conv_history
        if old is next_history:
            return
        same = (
            old is not None
            and tuple(old.shape) == tuple(next_history.shape)
            and old.dtype == next_history.dtype
            and old.layout == next_history.layout
        )
        if not same:
            if old is not None:
                ttnn.deallocate(old)
            old = self.conv_history = ttnn.zeros_like(next_history)
        ttnn.copy(next_history, old)
        ttnn.deallocate(next_history)

    def ngram_forward_rows(self, ngram, input_ids, valid):
        """ngram_forward for rows of different lengths: row r's context afterwards is the one after its first
        valid[r] tokens (0: unchanged, the row only waits). The embeddings past valid[r] are unused."""
        before = self.token_context.clone()
        embeddings = self.ngram_forward(ngram, input_ids)
        ids = torch.as_tensor(input_ids, dtype=torch.long)
        n = before.shape[1]
        for r, v in enumerate(torch.as_tensor(valid).tolist()):
            if v < ids.shape[1]:
                self.token_context[r] = torch.cat([before[r], ids[r, :v]])[-n:]
        return embeddings

    def restart_rows(self, eos_token_id: int, rows):
        """New sequences on these rows (bool [B]): their n-gram context starts over (the device history of those rows
        is reset by the caller's history_select)."""
        self.token_context[torch.as_tensor(rows, dtype=torch.bool)] = int(eos_token_id)

    def reset(self, eos_token_id: int, *, release_device: bool = True):
        """Reset request boundaries. release_device=False keeps the device history (the buffer and this state's
        handle to it: a captured step writes there, and a replay does not call keep_history); its contents are
        stale until the next prefill writes them."""
        self.token_context.fill_(int(eos_token_id))
        if not release_device:
            return
        if self.conv_history is not None:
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
