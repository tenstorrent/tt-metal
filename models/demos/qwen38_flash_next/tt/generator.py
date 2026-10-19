# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator for Qwen3.8-Flash-Next on Blackhole Galaxy: prefill + batched decode, one user per mesh row.

Mirrors the qwen36 generator contract (prefill_forward / decode_forward returning host logits) for the
data-parallel layout of Qwen38FlashNextModel: the batch is the 8 mesh rows, every row its own user. Per-user
decode state stays in the model's layers: GDN recurrent / conv state, attention KV cache, and the PLE n-gram
context (host) and conv history (device), each held per mesh row.

Bring-up limits (see tt/model.py): prompts of equal length, a multiple of 128; lockstep decode; greedy sampling on
the host. No tracing, paging or vLLM wrapper yet.
"""

import time
from typing import NamedTuple

import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs


class Generation(NamedTuple):
    tokens: torch.Tensor  # [batch, n] generated ids, n <= max_new_tokens; a row's tokens after its EOS are that EOS
    finished: list  # [batch] whether the row reached an EOS
    prefill_s: float
    decode_s: float
    decode_steps: int  # n - 1: the prefill produces the first token

    def row(self, i):
        """Row i's generated ids up to (excluding) its EOS."""
        ids = self.tokens[i].tolist()
        return ids[: ids.index(ids[-1])] if self.finished[i] else ids


def eos_token_ids(checkpoint_dir):
    """All EOS ids of the checkpoint: generation_config.json lists both <|im_end|> and <|endoftext|>, config.json
    and the tokenizer only one of them."""
    from transformers import AutoConfig, GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(checkpoint_dir).eos_token_id
    except OSError:
        eos = AutoConfig.from_pretrained(checkpoint_dir).get_text_config().eos_token_id
    return tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)


class Qwen38FlashNextGenerator:
    def __init__(self, model: Qwen38FlashNextModel, eos_token_ids=()):
        self.model = model
        self.batch_size = model.rows
        self.eos_token_ids = tuple(eos_token_ids)

    @classmethod
    def from_pretrained(cls, mesh, n_layers=None, max_seq_len=2048, use_cache=True):
        """The checkpoint at HF_MODEL, streamed layer by layer; device weights cached under
        args.weight_cache_path() unless use_cache=False."""
        # max_batch_size counts users per mesh row; the generator's batch is the mesh rows (see the ModelArgs).
        args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=max_seq_len)
        cache_dir = args.weight_cache_path() if use_cache else None
        model = Qwen38FlashNextModel(mesh, args, args.checkpoint(), n_layers=n_layers, cache_dir=cache_dir)
        return cls(model, eos_token_ids(args.CKPT_DIR))

    def prefill_forward(self, tokens):
        """tokens [batch, T] (one prompt per mesh row) -> last-token logits [batch, vocab]; starts new sequences."""
        return self.model.prefill(tokens)

    def decode_forward(self, tokens):
        """tokens [batch] (each user's next token) -> logits [batch, vocab]."""
        return self.model.decode(tokens)

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens, stop_at_eos=True):
        """Greedy decoding: tokens [batch, T] -> Generation with ids [batch, n], n <= max_new_tokens.

        Decode is lockstep, so a row that reaches an EOS keeps decoding with the others (its later ids are replaced by
        that EOS); with stop_at_eos, generation stops as soon as every row has reached one of self.eos_token_ids."""
        assert max_new_tokens >= 1, f"max_new_tokens={max_new_tokens}"
        eos = torch.tensor(self.eos_token_ids, dtype=torch.long)
        t0 = time.perf_counter()
        logits = self.prefill_forward(tokens)
        prefill_s = time.perf_counter() - t0
        out = []
        end = torch.full((logits.shape[0],), -1, dtype=torch.long)  # the EOS each row ended with, -1 while running
        t0 = time.perf_counter()
        while True:
            next_tokens = logits.argmax(dim=-1)
            out.append(torch.where(end >= 0, end, next_tokens))
            end = torch.where((end < 0) & torch.isin(next_tokens, eos), next_tokens, end)
            if len(out) == max_new_tokens or (stop_at_eos and bool((end >= 0).all())):
                break
            logits = self.decode_forward(next_tokens)
        decode_s = time.perf_counter() - t0
        return Generation(torch.stack(out, dim=1), (end >= 0).tolist(), prefill_s, decode_s, len(out) - 1)
