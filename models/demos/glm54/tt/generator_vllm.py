# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 for vLLM (vllm-tt-plugin): one user on one 8x4 Blackhole Galaxy, text only, sampling on the host.

``vllm_bundle`` registers the class and the model type, which vLLM 0.34 does not know:

    EXTRA_MODELS_DIR=$TT_METAL_HOME/models/demos/glm54/vllm_bundle

The environment gives the converted weights (``GLM54_CACHE``, a folder; without it every start converts them) and the tokens
of a prefill chunk (``GLM54_CHUNK``, default 1024). The model owns its caches, so vLLM's blocks only count tokens.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from loguru import logger

from models.demos.glm54.reference.weights import Checkpoint

MESH = (8, 4)


def fabric_arguments() -> dict | None:
    """The keyword arguments of ``ttnn.set_fabric_config`` for the plugin. None in a process that does not use ttnn."""
    if "ttnn" not in sys.modules:
        return None
    from models.demos.glm53_flash.tt.mesh import mesh_device_params

    params = mesh_device_params(*MESH)
    return {
        "config": params["fabric_config"],
        "reliability_mode": params["reliability_mode"],
        "router_config": params["fabric_router_config"],
    }


class GLM54ForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_sample_on_device": False,
        "supports_async_decode": False,
        "supports_chunked_prefill": False,  # a prompt is one call; the model splits it into its chunks
        "fabric_config": fabric_arguments(),
    }

    def __init__(self, model, vllm_config=None):
        """``model``: a ``FunctionalModel``"""
        self.model, self.trace, self.warm = model, None, False
        self.vocab_size = model.cfg.vocab_size

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **_
    ) -> "GLM54ForCausalLM":
        from models.demos.glm54.tt.model import FunctionalModel

        if tuple(mesh_device.shape) != MESH or max_batch_size != 1 or tt_data_parallel != 1:
            raise ValueError(
                f"GLM-5.4 runs one user (--max-num-seqs 1) on an {MESH[0]}x{MESH[1]} mesh, not {max_batch_size} users "
                f"on {tuple(mesh_device.shape)} with data parallelism {tt_data_parallel}"
            )
        cache = os.environ.get("GLM54_CACHE")
        chunk = int(os.environ.get("GLM54_CHUNK", "1024"))
        checkpoint = Checkpoint(hf_config._name_or_path)
        return cls(
            FunctionalModel(mesh_device, checkpoint, max_seq=max_seq_len, chunk=chunk, cache=cache and Path(cache))
        )

    @classmethod
    def get_max_tokens_all_users(cls, *, max_model_len: int, max_num_seqs: int, **_) -> int:
        return max_model_len * max_num_seqs

    def allocate_kv_cache(self, shape, dtype, num_layers):
        """Nothing: the layers made their caches with the model."""
        return None

    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, **_) -> None:
        """Runs one chunk for each length of the cache that a prefill reads. After this, a prefill makes no new program and
        no new constant, which a decode trace could overwrite."""
        if self.warm:
            return
        layout, topk, seen = self.model.layout, self.model.cfg.index_topk, set()
        for start in range(0, layout.max_seq, layout.chunk):
            kind = layout.used(start), start < topk, start + layout.chunk <= topk
            if kind not in seen:
                seen.add(kind)
                self.model.row_logits(self.model.prefill(torch.zeros(1, dtype=torch.int64), start), 0)
        self.warm = True
        logger.info(f"GLM-5.4: {len(seen)} prefill shapes are ready")

    def warmup_model_decode(self, kv_cache=None, max_batch_size=1, num_blocks=None, enable_trace=False, **_) -> None:
        from models.demos.glm54.tt.model import DecodeTrace

        if enable_trace and self.trace is None:
            self.trace = DecodeTrace(self.model, 0, 1)
            logger.info("GLM-5.4: the decode trace is ready")

    def prefill_forward(self, tokens, start_pos, prompt_lens, **_) -> torch.Tensor:
        """tokens [1, T], of which the positions ``start_pos`` ... ``prompt_lens`` are new -> logits [1, 1, vocab] of the last"""
        if len(tokens) != 1:
            raise ValueError(f"a prefill of {len(tokens)} prompts, GLM-5.4 runs one user")
        chunk, end = self.model.layout.chunk, int(prompt_lens[0])
        ids = torch.as_tensor(tokens)[0, :end].to(torch.int64)
        first = int(start_pos[0]) // chunk * chunk  # a chunk is computed as a whole
        for start in range(first, end, chunk):
            x = self.model.prefill(ids[start : start + chunk], start)
        return self.model.row_logits(x, end - 1 - start)[None, None]

    def decode_forward(self, tokens, start_pos, enable_trace=True, **_) -> torch.Tensor:
        """tokens [1, 1] at ``start_pos`` [1] -> logits [1, 1, vocab] on the host"""
        token, position = int(tokens[0, 0]), int(start_pos[0])
        if enable_trace and self.trace is not None:
            return self.trace(token, position)[None, None]
        return self.model.decode(token, position)[None, None]

    def release_persistent_capture(self) -> None:
        """Before the plugin closes the mesh"""
        if self.trace is not None:
            self.trace.release()
            self.trace = None

    # vLLM accepts a class as a text generation model if it has these methods and ``vllm_config`` above. Nothing calls them.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("the plugin calls prefill_forward and decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("the plugin calls prefill_forward and decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("the plugin calls prefill_forward and decode_forward")
