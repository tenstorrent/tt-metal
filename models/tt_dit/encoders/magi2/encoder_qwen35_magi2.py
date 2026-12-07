# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder: Qwen3.5-27B run as an all-token prefill encoder on the qwen36 tensor-parallel implementation
(models/demos/blackhole/qwen36). Returns MAGI's `hidden_states[-(skip_layer + 1)]`: the residual stream after the last
kept layer, before the final norm. The last `skip_layer` layers are not built.

qwen36 is tuned for decode bandwidth: block-float weights (bfloat4_b MLP gate/up, bfloat8_b elsewhere) and LoFi / HiFi2
matmuls, about 16 % RMSE per MLP. With `high_precision` (the default) the encoder loads every weight qwen36 would store
as block float in bf16 and runs its matmuls at HiFi4, without changing qwen36: block-float dtypes passed to
ttnn.as_tensor are swapped for bf16 while the model is built, and the compute configs are swapped on the built
modules."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.model import Qwen36Model
from models.demos.blackhole.qwen36.tt.model_config import Qwen36ModelArgs
from models.demos.blackhole.qwen36.tt.weight_mapping import remap_qwen36_state_dict

# Qwen36Model.prefill_tp: T is padded to a multiple of 128 for the GDN chunk kernel.
GDN_CHUNK = 128

_BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def _hifi4(fp32_dest_acc_en=True, packer_l1_acc=True):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=packer_l1_acc,
    )


@contextlib.contextmanager
def _high_precision(enabled: bool):
    """While building and running qwen36: bf16 for every block-float ttnn.as_tensor (all qwen36 weight loads go through
    it, tp_common.shard_w included) and HiFi4 for tp_common's shared HiFi2 config."""
    if not enabled:
        yield
        return
    as_tensor, hifi2 = ttnn.as_tensor, tpc.COMPUTE_HIFI2

    def as_tensor_bf16(*args, **kwargs):
        if kwargs.get("dtype") in _BLOCK_FLOAT:
            kwargs["dtype"] = ttnn.bfloat16
        return as_tensor(*args, **kwargs)

    ttnn.as_tensor, tpc.COMPUTE_HIFI2 = as_tensor_bf16, _hifi4()
    try:
        yield
    finally:
        ttnn.as_tensor, tpc.COMPUTE_HIFI2 = as_tensor, hifi2


def _set_hifi4(module) -> None:
    """Replaces each compute config held by a built qwen36 module (e.g. Qwen36MLP's LoFi configs, TPGatedDeltaNet.cfg,
    a norm's config) with HiFi4, keeping its accumulation flags."""
    for name, value in list(vars(module).items()):
        if isinstance(value, ttnn.WormholeComputeKernelConfig):
            setattr(module, name, _hifi4(value.fp32_dest_acc_en, value.packer_l1_acc))


class Qwen35TextEncoderMagi2:
    def __init__(
        self,
        mesh_device,
        *,
        skip_layer: int = 2,
        max_seq_len: int = 8192,
        hf_state_dict=None,
        cache_dir=None,
        high_precision: bool = True,
    ):
        """Config and weights from the checkpoint dir in HF_MODEL (MAGI-2 `text_encoder`). `hf_state_dict`
        (Qwen3_5TextModel or Qwen3_5ForCausalLM keys) replaces the checkpoint weights and then needs a fresh
        `cache_dir` (qwen36 always writes a weight cache). Needs a 1xN mesh (TP)."""
        assert mesh_device.get_num_devices() > 1, "runs the qwen36 TP prefill path"
        self.high_precision = high_precision
        args = Qwen36ModelArgs(mesh_device=mesh_device, max_batch_size=1, max_seq_len=max_seq_len, enable_mtp=False)
        args.n_layers -= skip_layer
        assert args.n_layers > 0, f"skip_layer {skip_layer} leaves no layers"
        if high_precision:
            # Also keeps the checkpoint weight cache apart from qwen36's block-float one (tensor_cache_bf16 suffix).
            args.weight_dtype = ttnn.bfloat16
        if hf_state_dict is None:
            state_dict, cache_path = args.load_state_dict(), args.weight_cache_path()
        else:
            assert cache_dir is not None, "hf_state_dict needs its own cache_dir"
            state_dict, cache_path = remap_qwen36_state_dict(hf_state_dict), Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
        # Qwen36Model always builds an LM head; the encoder never runs it.
        state_dict.setdefault("output.weight", torch.zeros(args.vocab_size, args.dim, dtype=torch.bfloat16))
        self.mesh_device = mesh_device
        with _high_precision(high_precision):
            self.model = Qwen36Model(mesh_device, args, state_dict, tensor_cache_path=cache_path)
        if high_precision:
            for layer in self.model.layers:
                # The norms: the DistributedNorm wrappers and the RMSNorm each holds as .norm.
                norms = [layer.attention_norm, layer.ffn_norm]
                norms += [n.norm for n in norms if hasattr(n, "norm")]
                for module in [layer.attention, layer.feed_forward, *norms]:
                    _set_hifi4(module)

    def _to_torch(self, x, T: int) -> torch.Tensor:
        # The TP residual stream is fractured along hidden: [1, 1, T_pad, dim / tp] per device.
        full = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=3))
        return full[0, :, :T]

    def encode(self, token_ids: torch.Tensor, *, return_layers: bool = False):
        """token_ids [1, T] -> [1, T, hidden] bf16; with return_layers also the embedding and every kept layer's
        output (indexed as HF hidden_states)."""
        with _high_precision(self.high_precision):
            return self._encode(token_ids, return_layers)

    def _encode(self, token_ids: torch.Tensor, return_layers: bool):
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

        # As HF hidden_states: the embedding, then every kept layer's output.
        hidden_states = [self._to_torch(x, T)] if return_layers else []
        for layer in m.layers:
            x = layer.forward(x, cos=cos, sin=sin, mode="prefill", chunk_size=GDN_CHUNK, valid_len=T)
            if return_layers:
                hidden_states.append(self._to_torch(x, T))
        out = hidden_states[-1] if return_layers else self._to_torch(x, T)
        return (out, hidden_states) if return_layers else out
