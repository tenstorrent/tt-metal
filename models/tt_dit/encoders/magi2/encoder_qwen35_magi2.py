# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder: Qwen3.5-27B run as an all-token prefill encoder on the qwen36 tensor-parallel implementation
(models/demos/blackhole/qwen36). Returns MAGI's `hidden_states[-(skip_layer + 1)]`: the residual stream after the last
kept layer, before the final norm. The last `skip_layer` layers are not built."""

from __future__ import annotations

import math
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model import Qwen36Model
from models.demos.blackhole.qwen36.tt.model_config import Qwen36ModelArgs
from models.demos.blackhole.qwen36.tt.weight_mapping import remap_qwen36_state_dict

# Qwen36Model.prefill_tp: T is padded to a multiple of 128 for the GDN chunk kernel.
GDN_CHUNK = 128


class Qwen35TextEncoderMagi2:
    def __init__(
        self, mesh_device, *, skip_layer: int = 2, max_seq_len: int = 8192, hf_state_dict=None, cache_dir=None
    ):
        """Config and weights from the checkpoint dir in HF_MODEL (MAGI-2 `text_encoder`). `hf_state_dict`
        (Qwen3_5TextModel or Qwen3_5ForCausalLM keys) replaces the checkpoint weights and then needs a fresh
        `cache_dir` (qwen36 always writes a weight cache). Needs a 1xN mesh (TP)."""
        assert mesh_device.get_num_devices() > 1, "runs the qwen36 TP prefill path"
        args = Qwen36ModelArgs(mesh_device=mesh_device, max_batch_size=1, max_seq_len=max_seq_len, enable_mtp=False)
        args.n_layers -= skip_layer
        assert args.n_layers > 0, f"skip_layer {skip_layer} leaves no layers"
        if hf_state_dict is None:
            state_dict, cache_path = args.load_state_dict(), args.weight_cache_path()
        else:
            assert cache_dir is not None, "hf_state_dict needs its own cache_dir"
            state_dict, cache_path = remap_qwen36_state_dict(hf_state_dict), Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
        # Qwen36Model always builds an LM head; the encoder never runs it.
        state_dict.setdefault("output.weight", torch.zeros(args.vocab_size, args.dim, dtype=torch.bfloat16))
        self.mesh_device = mesh_device
        self.model = Qwen36Model(mesh_device, args, state_dict, tensor_cache_path=cache_path)

    def _to_torch(self, x, T: int) -> torch.Tensor:
        # The TP residual stream is fractured along hidden: [1, 1, T_pad, dim / tp] per device.
        full = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=3))
        return full[0, :, :T]

    def encode(self, token_ids: torch.Tensor, *, return_layers: bool = False):
        """token_ids [1, T] -> [1, T, hidden] bf16; with return_layers also every kept layer's output."""
        m = self.model
        B, T = token_ids.shape
        assert B == 1, "one prompt per call"
        T_pad = math.ceil(T / GDN_CHUNK) * GDN_CHUNK
        ids = torch.nn.functional.pad(token_ids.to(torch.long), (0, T_pad - T))

        # Qwen36Model.prefill_tp up to (not including) the final norm.
        m.reset_tp()
        m._build_request_rope(ids[:, :T], None)
        rep = ttnn.ReplicateTensorToMesh(m.device)
        tok = ttnn.from_torch(ids.to(torch.int32), dtype=ttnn.uint32, device=m.device, mesh_mapper=rep)
        x = m.embd(tok)
        x = ttnn.reshape(x, (1, 1, T_pad, x.shape[-1]))
        cos_t, sin_t = m._rope_tp_cos_sin_torch(0, T_pad)
        cos = ttnn.from_torch(cos_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.device, mesh_mapper=rep)
        sin = ttnn.from_torch(sin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.device, mesh_mapper=rep)

        layers = []
        for layer in m.layers:
            x = layer.forward(x, cos=cos, sin=sin, mode="prefill", chunk_size=GDN_CHUNK, valid_len=T)
            if return_layers:
                layers.append(self._to_torch(x, T))
        out = layers[-1] if return_layers else self._to_torch(x, T)
        return (out, layers) if return_layers else out
