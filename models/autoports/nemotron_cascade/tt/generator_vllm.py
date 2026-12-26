# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM TT plugin adapter for the TP4 Nemotron-H Cascade checkpoint."""

import json
import os
import struct
from pathlib import Path

from .generator import build_generator


class CascadeForCausalLM:
    MAX_CONTEXT = 1048576
    MAX_USERS = 16
    model_capabilities = {
        "supports_chunked_prefill": True,
        "preserve_prefill_state_slots": True,
        "supports_prefix_caching": False,
        "supports_async_decode": False,
        "supports_sample_on_device": False,
    }
    factory = staticmethod(build_generator)

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, **kwargs):
        if tuple(mesh_device.shape) != (1, 4) or tt_data_parallel != 1:
            raise ValueError("Cascade requires a 1x4 QB2 mesh with TP4")
        if not 1 <= max_batch_size <= cls.MAX_USERS or not 1 <= max_seq_len <= cls.MAX_CONTEXT:
            raise ValueError("Cascade capacity exceeded")
        if (hf_config.hidden_size, hf_config.vocab_size, hf_config.num_hidden_layers) != (2688, 131072, 52):
            raise ValueError("Unexpected model configuration")
        return cls(cls.factory(mesh_device, hf_config, max_batch_size, max_seq_len))

    @classmethod
    def get_max_tokens_all_users(cls, **kwargs):
        return cls.MAX_CONTEXT

    def __init__(self, generator):
        self.generator = generator
        self.physical = list(range(generator.batch_size))
        self.tt_supported_decode_batch_sizes = tuple(sorted({1, generator.batch_size}))
        self.host_steps = 0
        self.total_steps = 0
        path = os.environ.get("CASCADE_SAMPLING_COUNTS")
        self.counts = Path(path).open("wb", buffering=0) if path else None

    # Methods inspected by the vLLM registry. The TT runner invokes the separate
    # prefill/decode calls below, which include embedding and output projection.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the vLLM TT plugin")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use the vLLM TT plugin")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("Use the vLLM TT plugin")

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        pages, heads, block, dim = kv_cache_shape
        if (heads, block, dim) != (1, 128, 128):
            raise ValueError(f"Unexpected TP4 cache dimensions: {kv_cache_shape}")
        return self.generator.allocate_cache(pages, block)

    def _check_cache(self, kv_cache):
        if kv_cache is None or kv_cache is not self.generator.cache:
            raise ValueError("Invalid model cache")

    def prefill_forward(
        self,
        tokens,
        start_pos,
        prompt_lens,
        page_table,
        kv_cache,
        empty_slots=None,
        sampling_params=None,
        enable_trace=False,
        **kwargs,
    ):
        self._check_cache(kv_cache)
        if sampling_params is not None or enable_trace:
            raise ValueError("This path only returns eager logits")
        batch = tokens.shape[0]
        logical = list(range(batch)) if empty_slots is None else list(map(int, empty_slots))
        if len(logical) != batch or len(set(logical)) != batch or not set(logical).issubset(range(len(self.physical))):
            raise ValueError("Invalid prefill destinations")
        positions = list(map(int, start_pos))
        chunks = []
        for row, pos, end in zip(tokens, positions, prompt_lens, strict=True):
            if not 0 <= pos < end <= row.numel():
                raise ValueError("Invalid prefill history")
            chunks.append(row[pos : int(end)])
        return self.generator.prefill(chunks, positions, [self.physical[s] for s in logical], page_table)

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        slot_remap=None,
        sampling_params=None,
        enable_trace=False,
        read_from_device=True,
        **kwargs,
    ):
        self._check_cache(kv_cache)
        if sampling_params is not None or enable_trace:
            raise ValueError("This path only returns eager logits")
        # Only permute the small ownership map, including slots outside the submitted
        # bucket. This avoids copying hundreds of MB of SSM state on compaction.
        physical = self.physical
        if slot_remap is not None:
            order = list(map(int, slot_remap))
            if sorted(order) != list(range(len(physical))):
                raise ValueError("Incomplete scheduler slot permutation")
            physical = [physical[s] for s in order]
        output = self.generator.decode(tokens, start_pos, physical[: tokens.shape[0]], page_table)
        self.physical = physical
        self.total_steps += 1
        self.host_steps += int(sampling_params is None)
        if self.counts:
            self.counts.seek(0)
            self.counts.write(struct.pack("<QQ", self.host_steps, self.total_steps))
        return output

    def release_request(self, slot):
        self.generator.ends[self.physical[slot]] = 0

    def warmup_model_prefill(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        self._check_cache(kv_cache)
        if can_sample_on_device or enable_trace:
            raise ValueError("Incompatible warmup mode")
        self.generator.warmup_prefill()

    def warmup_model_decode(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        self._check_cache(kv_cache)
        if can_sample_on_device or enable_trace:
            raise ValueError("Incompatible warmup mode")
        self.generator.warmup_decode(self.tt_supported_decode_batch_sizes)

    def release_persistent_capture(self):
        self.generator.close()
        if self.counts:
            self.counts.close()
        print("Cascade decode counts", json.dumps({"host": self.host_steps, "total": self.total_steps}), flush=True)
