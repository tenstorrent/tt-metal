# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the pinned vllm-tt-plugin. No mesh is opened at import time."""

import logging
import os
from pathlib import Path
from typing import Protocol

import torch

logger = logging.getLogger(__name__)

BLOCK_SIZE = 128
VOCAB = 200058
PADDED_VOCAB = 201024


class GeneratorProtocol(Protocol):
    """All index tensors are int32 on CPU. Cache addresses are physical block IDs.

    Every piece of history (including convolution state) must be recoverable via
    the block table. Rows can move without notice between calls. The generator
    retains the allocated cache and returns its handle for identity checks.
    """

    def __init__(self, mesh_device, checkpoint: Path, max_batch_size: int, max_seq_len: int):
        ...

    def allocate_cache(self, num_blocks: int, block_size: int) -> object:
        ...

    def prefill(
        self, tokens: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, page_table: torch.Tensor
    ) -> torch.Tensor:
        """Process tokens[row, starts[row]:ends[row]] at absolute positions. Return [B,V] last logits."""
        ...

    def decode(
        self, tokens: torch.Tensor, positions: torch.Tensor, page_table: torch.Tensor, *, trace: bool
    ) -> torch.Tensor:
        """Process [B,1] at positions[B]. Skip writes for positions=-1. Return [B,V] logits."""
        ...

    def warmup_prefill(self) -> None:
        ...

    def warmup_decode(self, *, trace: bool) -> None:
        ...

    def close(self) -> None:
        ...


def _logits(x: torch.Tensor, batch: int):
    if x.shape not in ((batch, VOCAB), (batch, PADDED_VOCAB)) or x.device.type != "cpu":
        raise ValueError(f"Expected host [B,V] logits, got {x.shape} on {x.device}")
    # Exclude the padding rows from softmax and logprobs.
    return x[:, None, :VOCAB].contiguous()


class Inkling2ForCausalLM:
    model_capabilities = {
        "supports_chunked_prefill": True,
        "supports_prefix_caching": True,
        "supports_async_decode": False,
        "supports_sample_on_device": False,
        "supports_device_penalties": False,
    }
    decode_input_update_contract = 1

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None
    ):
        if tuple(mesh_device.shape) != (1, 4) or tt_data_parallel != 1:
            raise ValueError("Inkling 2 Mini requires a TP4 mesh (1,4)")
        if hf_config.vocab_size != VOCAB or not 1 <= max_seq_len <= 1048576 or not 1 <= max_batch_size <= 16:
            raise ValueError("Unexpected Inkling 2 Mini vocabulary, context or batch capacity")
        if hf_config.inkling_standin:
            from ..serving.standin import RandomGenerator as Generator

            logger.warning("Loading the random TT stand-in. This is not the Inkling checkpoint.")
        else:
            from .generator import Generator
        return cls(Generator(mesh_device, Path(hf_config.inkling_checkpoint), max_batch_size, max_seq_len))

    def __init__(self, generator: GeneratorProtocol, *, vllm_config=None):
        self.generator = generator
        self.cache = None
        self.decode_steps = 0
        self.prefill_tokens = 0

    # Upstream model registry inspection. Execution goes through the plugin.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use prefill_forward and decode_forward")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use prefill_forward and decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("Generator owns the LM head")

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len, **kwargs):
        pool = int(os.environ.get("INKLING_KV_TOKENS", max_model_len))
        if pool < max_model_len:
            raise ValueError("The KV pool must hold at least one full context")
        return pool

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        pages, heads, block, dim = kv_cache_shape
        if (heads, block, dim, num_layers) != (2, BLOCK_SIZE, 128, 48):
            raise ValueError(f"Wrong TP4 cache layout {kv_cache_shape=} {num_layers=}")
        self.cache = self.generator.allocate_cache(pages, block)
        self._check_cache(self.cache)
        return self.cache

    def _check_cache(self, kv_cache):
        if self.cache is None or self.cache is not kv_cache:
            raise ValueError("Cache changed after allocation")

    def warmup_model_prefill(self, *, kv_cache, can_sample_on_device, enable_trace):
        self._check_cache(kv_cache)
        if enable_trace or can_sample_on_device:
            raise ValueError("Use eager prefill with vLLM host sampling")
        self.generator.warmup_prefill()

    def warmup_model_decode(self, *, kv_cache, max_batch_size, num_blocks, can_sample_on_device, enable_trace):
        self._check_cache(kv_cache)
        if can_sample_on_device:
            raise ValueError("Use vLLM host sampling")
        self.generator.warmup_decode(trace=enable_trace)

    def prefill_forward(
        self, *, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=False, empty_slots=None
    ):
        self._check_cache(kv_cache)
        if enable_trace:
            raise ValueError("Prefill uses eager execution")
        starts = torch.as_tensor(start_pos, dtype=torch.int32)
        ends = torch.as_tensor(prompt_lens, dtype=torch.int32)
        self.prefill_tokens += int((ends - starts).sum())
        # empty_slots is unnecessary because history lives in paged storage.
        out = self.generator.prefill(tokens.int(), starts, ends, page_table.int())
        return _logits(out, len(tokens))

    def decode_forward(
        self,
        *,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        enable_trace=False,
        read_from_device=True,
        slot_remap=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
    ):
        self._check_cache(kv_cache)
        if not reload_inputs or reload_page_table:
            raise ValueError("Host-sampled decode requires authoritative token and page inputs")
        # Both front-packed and synchronous decode accept host torch tensors.
        # The page table already identifies each row's history after a remap.
        out = self.generator.decode(tokens.int(), start_pos.int(), page_table.int(), trace=enable_trace)
        self.decode_steps += 1
        return _logits(out, len(tokens))

    def release_persistent_capture(self):
        logger.info(
            "Inkling sampling total_decode_steps=%d host_decode_steps=%d computed_prefill_tokens=%d",
            self.decode_steps,
            self.decode_steps,
            self.prefill_tokens,
        )
        self.generator.close()
