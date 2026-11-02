# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM wrapper for Qwen3.8-Flash-Next on a Blackhole Galaxy (8x4), serving one request at a time.

vllm-tt-plugin registers Qwen4ExpForConditionalGeneration (and its TT-prefixed alias) to this class. It wraps
Qwen38FlashNextModel as it is: prefill runs a new sequence on every mesh row at once and decode is lockstep, so
until the model can prefill and decode rows independently this serves a single request. Its prompt is copied to all
8 rows and row 0's logits are returned; the other rows repeat the same work.

The model keeps its own per-row state (GDN recurrent / conv state, attention KV, PLE context), so the paged KV cache
and page tables vLLM passes in are accepted but unused, as in qwen36_vllm. Prompts are right-padded to a multiple of
PREFILL_CHUNK and prefilled with valid_len = the prompt length, so the model keeps the padding out of the prompt's
logits and of its decode state, and decode continues at vLLM's own positions. The model prefills long prompts in
chunks itself (one vLLM call, no supports_chunked_prefill).

Context: up to the positions of the served RoPE, i.e. 1,048,576 with the YaRN --hf-overrides of the serving spec
(262,144 without them). vLLM's hf_config (overrides applied) goes to the model args, so the model runs the served
RoPE. The model's caches cover --max-model-len rounded up to a multiple of PREFILL_CHUNK (the padded prefill).

Serve with --max_num_seqs 1 (no --data_parallel_size), on MESH_DEVICE="(8,4)" with the FABRIC_2D_TORUS_XY fabric and
l1_small_size GDN_CONV1D_L1_SMALL_SIZE.
"""

import os

import torch
from loguru import logger

from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import DEFAULT_HF_MODEL, Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.rope import RopeConfig

MESH_SHAPE = (8, 4)


def served_max_position(hf_config):
    """Positions the served RoPE covers (YaRN: original x factor), as Qwen38FlashNextModelArgs checks them."""
    text_config = hf_config.get_text_config()
    return RopeConfig.from_text_config(text_config).max_position or text_config.max_position_embeddings


def model_seq_len(max_model_len):
    """The model's max_seq_len for vLLM's max_model_len: the right-padded prefill of the longest prompt fits (the
    padding is overwritten by decode, so it takes no context)."""
    return -(-max_model_len // PREFILL_CHUNK) * PREFILL_CHUNK


def check_serving_config(mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, max_position):
    """Reject the vLLM settings this wrapper cannot serve, before any weights load."""
    if tuple(mesh_shape) != MESH_SHAPE:
        raise ValueError(
            f'Qwen3.8-Flash-Next needs an {MESH_SHAPE} mesh (MESH_DEVICE="(8,4)"), got {tuple(mesh_shape)}'
        )
    if tt_data_parallel != 1 or max_batch_size != 1:
        raise ValueError(
            "Qwen3.8-Flash-Next serves one request at a time until the model prefills and decodes rows "
            f"independently: use --max_num_seqs 1 and no --data_parallel_size (got max_num_seqs={max_batch_size}, "
            f"data parallel={tt_data_parallel})"
        )
    if max_seq_len > max_position:
        raise ValueError(
            f"--max-model-len {max_seq_len} > {max_position} positions of the served RoPE; contexts beyond 262,144 "
            "need the YaRN --hf-overrides"
        )


class Qwen38FlashNextForCausalLM:
    """vLLM-compatible wrapper for Qwen3.8-Flash-Next (text only), one request at a time."""

    # The model owns its RoPE: text only, so the M-RoPE deltas are 0 and the plugin neither expects them from prefill
    # nor passes them to decode. Nothing else is enabled yet: no lane DP (one request), no vLLM chunked prefill (the
    # model chunks a prompt itself, from position 0), no async decode or prefix caching (GDN state), host sampling.
    model_capabilities = {
        "supports_tt_lane_dp": False,
        "supports_chunked_prefill": False,
        "supports_async_decode": False,
        "supports_prefix_caching": False,
        "supports_sample_on_device": False,
        "supports_topk_logprobs": False,
        "supports_model_owned_rope_deltas": True,
    }

    def __init__(self, model, pad_token_id, **kwargs):
        # **kwargs: vLLM's protocol check wants an __init__ that takes vllm_config (see the shim below).
        self.model = model
        self.pad_token_id = pad_token_id

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len, max_num_seqs=None, **kwargs):
        """vLLM's paged KV pool only has to cover the one request; the model keeps its own state."""
        return int(max_model_len) * int(max_num_seqs or 1)

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        max_position = served_max_position(hf_config)
        check_serving_config(mesh_device.shape, max_batch_size, max_seq_len, tt_data_parallel, max_position)
        os.environ.setdefault("HF_MODEL", getattr(hf_config, "_name_or_path", None) or DEFAULT_HF_MODEL)
        # max_batch_size counts users per mesh row; the 8 rows run the same request. hf_config carries the served
        # RoPE (--hf-overrides), which replaces config.json's.
        args = Qwen38FlashNextModelArgs(
            mesh_device, max_batch_size=1, max_seq_len=model_seq_len(max_seq_len), hf_config=hf_config
        )
        model = Qwen38FlashNextModel(mesh_device, args, args.checkpoint(), cache_dir=args.weight_cache_path())

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.CKPT_DIR)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        return cls(model, pad)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """The model holds its own KV / GDN / PLE state per mesh row; nothing to allocate."""
        return []

    def prefill_forward(self, tokens, page_table, kv_cache, prompt_lens, start_pos=None, empty_slots=None, **kwargs):
        """Start the request on every row. tokens [1, T] (right-padded by vLLM to the batch) -> [1, 1, vocab] logits
        of the last prompt token (no M-RoPE deltas: the model owns its RoPE, see model_capabilities)."""
        if tokens.shape[0] != 1:
            raise ValueError(f"one request at a time (--max_num_seqs 1), got a prefill of {tokens.shape[0]}")
        if start_pos is not None and int(torch.as_tensor(start_pos).reshape(-1)[0]) != 0:
            raise ValueError("prefill must start at position 0: chunked prefill and prefix caching are not supported")
        length = int(prompt_lens[0]) if prompt_lens is not None else tokens.shape[1]
        padded = -(-length // PREFILL_CHUNK) * PREFILL_CHUNK
        rows = torch.full((self.model.rows, padded), self.pad_token_id, dtype=torch.long)
        rows[:, :length] = tokens[0, :length].to(torch.long)
        logits = self.model.prefill(rows, valid_len=length)
        logger.info(f"Prefilled {length} tokens (right-padded to {padded}) on all {self.model.rows} rows")
        return logits[:1].unsqueeze(1)

    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, **kwargs):
        """One step of the request. tokens [1] or [1, 1] (the token at start_pos) -> [1, 1, vocab] logits."""
        position = int(torch.as_tensor(start_pos).reshape(-1)[0])
        # The model's position is 0 until a prefill completes (and after a failed step).
        if self.model.position == 0:
            raise RuntimeError("decode needs a completed prefill first")
        if self.model.position != position:
            raise RuntimeError(f"vLLM position {position} does not match the model's {self.model.position}")
        token = int(torch.as_tensor(tokens).reshape(-1)[0])
        logits = self.model.decode(torch.full((self.model.rows,), token, dtype=torch.long))
        return logits[:1].unsqueeze(1)

    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, **kwargs):
        """Compile prefill and decode once with a pad-token prompt (no tracing yet), then drop that sequence. The
        prompt is one token short of a chunk: most prompts take that right-padded (valid_len) prefill path."""
        if enable_trace or getattr(self, "already_warmed_up_prefill", False):
            return
        self.already_warmed_up_prefill = True
        logger.info("Qwen3.8-Flash-Next warmup: one padded prefill chunk and one decode step")
        rows = torch.full((self.model.rows, PREFILL_CHUNK), self.pad_token_id, dtype=torch.long)
        self.model.decode(self.model.prefill(rows, valid_len=PREFILL_CHUNK - 1).argmax(dim=-1))
        self.model.reset_state()

    def warmup_model_decode(self, *args, **kwargs):
        """Compiled by warmup_model_prefill; nothing to trace."""

    # vLLM ``VllmModelForTextGeneration`` protocol shim, as in gemma4's generator_vllm: vLLM has no upstream
    # qwen4_exp model, so its ``runner_type == "generate"`` check inspects this class and looks for these methods.
    # The TT runner only calls prefill_forward / decode_forward, so they are never invoked.
    def embed_input_ids(self, input_ids):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")
