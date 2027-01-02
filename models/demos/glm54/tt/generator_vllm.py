# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 for vLLM (vllm-tt-plugin): up to 32 users on one 8x4 Blackhole Galaxy, text only, sampling on the host.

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
        self.places = list(range(model.users))  # the place in the model's caches of each of vLLM's state slots
        self.vocab_size = model.cfg.vocab_size

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **_
    ) -> "GLM54ForCausalLM":
        from models.demos.glm54.tt.model import FunctionalModel

        if tuple(mesh_device.shape) != MESH or not 1 <= max_batch_size <= 32 or tt_data_parallel != 1:
            raise ValueError(
                f"GLM-5.4 runs 1 to 32 users on an {MESH[0]}x{MESH[1]} mesh, not {max_batch_size} users on "
                f"{tuple(mesh_device.shape)} with data parallelism {tt_data_parallel}"
            )
        cache = os.environ.get("GLM54_CACHE")
        chunk = int(os.environ.get("GLM54_CHUNK", "1024"))
        checkpoint = Checkpoint(hf_config._name_or_path)
        cache = cache and Path(cache)
        return cls(
            FunctionalModel(
                mesh_device, checkpoint, max_seq=max_seq_len, chunk=chunk, users=max_batch_size, cache=cache
            )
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
                for layer in self.model.layers.values():  # the cache of each user is another slice program
                    layer.read_caches(layout.used(start))
        self.warm = True
        logger.info(f"GLM-5.4: {len(seen)} prefill shapes are ready")

    def warmup_model_decode(self, kv_cache=None, max_batch_size=1, num_blocks=None, enable_trace=False, **_) -> None:
        from models.demos.glm54.tt.model import DecodeTrace

        if enable_trace and self.trace is None:
            self.trace = DecodeTrace(self.model)
            logger.info("GLM-5.4: the decode trace is ready")

    def prefill_forward(self, tokens, start_pos, prompt_lens, empty_slots=None, **_) -> torch.Tensor:
        """tokens [B, T], row ``i`` with new positions ``start_pos[i]`` ... ``prompt_lens[i]`` -> logits [B, 1, vocab] of the
        last one. ``empty_slots``: the state slot of each row."""
        chunk, logits = self.model.layout.chunk, []
        slots = range(len(tokens)) if empty_slots is None else empty_slots
        for row, first, end, slot in zip(torch.as_tensor(tokens), start_pos, prompt_lens, slots, strict=True):
            first, end, user = int(first), int(end), self.places[int(slot)]
            ids = row[:end].to(torch.int64)
            for start in range(first // chunk * chunk, end, chunk):  # a chunk is computed as a whole
                x = self.model.prefill(ids[start : start + chunk], start, user=user)
            logits.append(self.model.row_logits(x, end - 1 - start))
        return torch.stack(logits)[:, None]

    def decode_forward(self, tokens, start_pos, enable_trace=True, slot_remap=None, **_) -> torch.Tensor:
        """tokens [B, 1] at ``start_pos`` [B], -1 for a row without a token -> logits [B, 1, vocab] on the host.
        ``slot_remap``: slot ``i`` has the state of the old slot ``slot_remap[i]`` from now on."""
        if slot_remap is not None:
            self.places = [self.places[int(old)] for old in slot_remap]
        ids, at, places = [0] * self.model.users, [-1] * self.model.users, self.places[: len(tokens)]
        for place, token, position in zip(places, tokens[:, 0], start_pos, strict=True):
            ids[place], at[place] = max(0, int(token)), int(position)
        traced = enable_trace and self.trace is not None
        return (self.trace if traced else self.model.decode)(ids, at)[places][:, None]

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
