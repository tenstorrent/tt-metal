"""vllm-tt-plugin adapter for NemoChonk-Nano (registered as NemoChonkForCausalLM through TT_MODEL_CLASS_OVERRIDES).

Interface: serving/README.md (plugin 67e1fac docs/MODEL_INTERFACE.md, DECODE_RELOAD_CONTRACT.md).
vLLM sees 8 attention layers of (blocks, 1, block_size, 256) (config.json num_hidden_layers = 8); the KV and DSA
indexer caches of the 8 MQA blocks are allocated by the model with the same block count, so vLLM's block ids index
them; GDP recurrent/conv state is slot-owned inside the model.
Host-vs-device sampled decode steps are counted and written every 20 steps to $NEMOCHONK_STATS_PATH (json).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

import ttnn

from .common import fabric_router_config
from .generator import NemoGenerator

KV_BYTES_PER_TOKEN_PER_CHIP = 8 * (512 * 2 + 128)  # 8 MQA blocks x (K+V bf16 + indexer key bfp8~) - replicated


def _log(msg):
    print("[nemochonk] " + msg, flush=True)


class NemoChonkForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "max_device_top_k": 32,
        "supports_device_penalties": False,
        "supports_original_prompt_lens": True,
        "supports_prefill_sampling_mask": True,
        "preserve_prefill_state_slots": True,
        "fabric_config": {"config": ttnn.FabricConfig.FABRIC_1D_RING, "router_config": fabric_router_config()},
    }
    decode_input_update_contract = 1

    # vLLM's registry wants a generative-model shape; the TT plugin never calls these.
    def compute_logits(self, hidden_states, sampling_metadata=None):
        raise NotImplementedError

    def embed_input_ids(self, input_ids):
        raise NotImplementedError

    def forward(self, input_ids, positions):
        raise NotImplementedError

    # ------------------------------------------------------------------ class hooks
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len=None, tt_data_parallel=1,
                              optimizations=None, **kwargs):
        if tt_data_parallel != 1:
            raise ValueError("NemoChonk runs DP=1 on the whole mesh")
        torch.set_num_threads(8)
        max_seq_len = int(max_seq_len or 1048576)
        gen = NemoGenerator(mesh_device, max_batch=max_batch_size, max_seq_len=max_seq_len,
                            block_size=int(os.environ.get("NEMOCHONK_BLOCK_SIZE", "128")))
        return cls(gen)

    @classmethod
    def get_max_tokens_all_users(cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=None,
                                 max_num_seqs=None, **kwargs) -> int:
        """KV pool in tokens. MQA caches are replicated on every chip (1 KV head); sized from the DRAM left after
        weights (measured: NEMOCHONK_KV_TOKENS overrides)."""
        env = os.environ.get("NEMOCHONK_KV_TOKENS")
        if env:
            return int(env)
        # measured (job model_prefill5): 5.86 GiB free per chip after weights; MQA KV + indexer keys are sequence-
        # sharded at 2.32 KB/token/chip; ~2.5 GiB kept for prefill workspace (8192-token chunks) and traces
        # -> 9216 blocks of 128 = 1,179,648 tokens (covers one 1M-token request)
        return 9216 * 128

    def __init__(self, generator: NemoGenerator, vllm_config=None):
        self.gen = generator
        self.mesh_device = generator.mesh
        self.max_batch_size = generator.B
        self.tt_supported_decode_batch_sizes = [generator.B]
        self.model_capabilities = dict(type(self).model_capabilities)
        self.kv_cache = None
        self.stats_path = os.environ.get("NEMOCHONK_STATS_PATH")
        self.n_host = 0
        self.n_dev = 0

    # ------------------------------------------------------------------ KV
    def allocate_kv_cache(self, shape, dtype, num_layers):
        num_blocks, heads, block_size, head = shape
        if heads != 1 or head != 256 or num_layers != 8 or block_size != self.gen.block_size:
            raise ValueError(f"unexpected KV spec {shape} layers={num_layers}")
        _log(f"allocate caches: {num_blocks} blocks x {block_size} tokens")
        self.kv_cache = self.gen.allocate_caches(num_blocks)
        return self.kv_cache

    # ------------------------------------------------------------------ sampling params
    def _set_sampling(self, sp, slots, positions):
        def per_slot(name, default):
            v = getattr(sp, name, None)
            v = v if isinstance(v, list) else [v] * len(slots)
            out = [default] * self.gen.B
            for s, x in zip(slots, v):
                out[s] = default if x is None else x
            return out

        seeds = per_slot("seed", None)
        seeds = [int(s) if s is not None else int(torch.randint(0, 2**30, ())) for s in seeds]
        self.gen.set_sampling(top_k=per_slot("top_k", 1), top_p=per_slot("top_p", 1.0),
                              temperature=per_slot("temperature", 0.0), seed=seeds, seed_positions=positions)

    # ------------------------------------------------------------------ prefill
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=False,
                        empty_slots=None, sampling_params=None, original_prompt_lens=None,
                        prefill_sampling_mask=None, page_tables_per_layer=None, **kwargs):
        B = tokens.shape[0]
        slots = list(range(B)) if empty_slots is None else [int(s) for s in empty_slots]
        starts = [int(x) for x in torch.as_tensor(start_pos).reshape(-1)[:B]] if start_pos is not None else [0] * B
        ends = [int(x) for x in torch.as_tensor(prompt_lens).reshape(-1)[:B]]
        origs = ends if original_prompt_lens is None else [int(x) for x in original_prompt_lens]
        mask = [e >= o for e, o in zip(ends, origs)] if prefill_sampling_mask is None else \
            [bool(x) for x in prefill_sampling_mask]
        rows = self.gen.prefill(tokens, starts, ends, slots, page_table, mask)
        if sampling_params is not None:
            pos = torch.full((self.gen.B,), 0, dtype=torch.int64)
            for s, e in zip(slots, ends):
                pos[s] = e - 1
            self._set_sampling(sampling_params, slots, pos)
            ids = self.gen.sample_prefill(slots) if rows else torch.zeros(len(slots), dtype=torch.int64)
            return ids.reshape(-1, 1)
        out = torch.zeros(B, 1, self.gen.vshard * self.gen.tp)
        if rows:
            lg = self.gen.read_logits_rows(slots)
            for i in range(B):
                out[i, 0] = lg[i]
        return out

    # ------------------------------------------------------------------ decode
    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace=True, read_from_device=True,
                       sampling_params=None, reload_inputs=True, reload_page_table=False,
                       reload_sampling_params=False, reset_sampling_state=False, slot_remap=None,
                       prompt_tokens=None, output_tokens=None, page_tables_per_layer=None, **kwargs):
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract=1 requires reload_inputs, not reset_batch")
        if reset_sampling_state and not reload_inputs:
            raise ValueError("reset_sampling_state requires reload_inputs")
        if slot_remap is not None:
            self.gen.remap_slots(slot_remap)
        sample = sampling_params is not None
        if reload_inputs or not sample:
            self.gen.refresh_inputs(tokens, start_pos, page_table)
        elif reload_page_table:
            self.gen.refresh_page_table(page_table)
        if sample and (reload_sampling_params or reset_sampling_state):
            pos = torch.as_tensor(start_pos).reshape(-1)
            self._set_sampling(sampling_params, list(range(len(pos))), pos)
        out = self.gen.decode(sample=sample)
        if sample:
            self.n_dev += 1
        else:
            self.n_host += 1
        n = self.n_dev + self.n_host
        if n == 1 or n % 20 == 0:
            self._report()
        if read_from_device:
            return self.process_decode_output_host(self.gen.read_output(out), is_tokens=sample)
        return out

    def _report(self):
        n = self.n_dev + self.n_host
        rec = dict(decode_steps=n, host_sampled=self.n_host, device_sampled=self.n_dev,
                   host_share=self.n_host / max(n, 1))
        _log(f"sampling stats {rec}")
        if self.stats_path:
            Path(self.stats_path).write_text(json.dumps(rec))

    def read_decode_output(self, output, async_read=False):
        return self.gen.read_output(output, async_read=async_read)

    def process_decode_output_host(self, output, is_tokens=True):
        host = self.gen.output_to_host(output, is_tokens=is_tokens)
        return host.reshape(-1, 1) if is_tokens else host.reshape(self.gen.B, 1, -1)

    # ------------------------------------------------------------------ warmup / lifecycle
    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=None, enable_trace=False, **kwargs):
        _log("warmup prefill: compiled on first use (eager ttnn ops, program cache)")

    def warmup_model_decode(self, kv_cache=None, max_batch_size=None, num_blocks=None, can_sample_on_device=None,
                            enable_trace=True, **kwargs):
        self.gen.prepare_traces()

    def release_request(self, slot):
        pass  # slot state is reinitialised by the next prefill into that slot (start_pos 0)

    def note_state_slots_moved(self, moves):
        self.gen.move_slots(moves)

    def release_persistent_capture(self):
        self._report()
        self.gen.release_traces()
