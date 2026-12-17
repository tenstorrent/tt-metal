# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder: Qwen3.5-27B run as an all-token prefill encoder on the qwen36 tensor-parallel implementation
(models/demos/blackhole/qwen36). Returns MAGI's `hidden_states[-(skip_layer + 1)]`: the residual stream after the last
kept layer, before the final norm. The last `skip_layer` layers are not built.

qwen36 is tuned for decode bandwidth: block-float weights (bfloat4_b MLP gate/up, bfloat8_b elsewhere) and LoFi / HiFi2
matmuls, about 16 % RMSE per MLP. The encoder loads every weight qwen36 would store as block float in bf16 and runs its
matmuls at HiFi4, without changing qwen36: block-float dtypes passed to
ttnn.as_tensor are swapped for bf16 while the model is built, and the compute configs are swapped on the built
modules."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.model import Qwen36Model
from models.demos.blackhole.qwen36.tt.model_config import Qwen36ModelArgs
from models.demos.blackhole.qwen36.tt.weight_mapping import remap_qwen36_state_dict

# The GDN chunk kernel's chunk: every padded length is a multiple of it.
GDN_CHUNK = 128
# Padded prompt lengths (each a multiple of GDN_CHUNK), plus max_seq_len: a prompt runs at the smallest that holds it
# (the qwenimage sequence_length_buckets convention), so only these shapes ever compile and allocate. Right padding
# leaves the real tokens' outputs unchanged: attention is causal, the GDN conv and recurrence run forward, and the
# real tokens keep RoPE positions 0..T-1.
SEQUENCE_LENGTH_BUCKETS = (512, 1024, 2048, 4096)

_BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def _hifi4(fp32_dest_acc_en=True, packer_l1_acc=True):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=packer_l1_acc,
    )


@contextlib.contextmanager
def _high_precision():
    """While building and running qwen36: bf16 for every block-float ttnn.as_tensor (all qwen36 weight loads go through
    it, tp_common.shard_w included) and HiFi4 for tp_common's shared HiFi2 config."""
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
        sequence_length_buckets: Sequence[int] = SEQUENCE_LENGTH_BUCKETS,
        hf_state_dict=None,
    ):
        """Config and weights from the checkpoint dir in HF_MODEL (MAGI-2 `text_encoder`). `hf_state_dict`
        (Qwen3_5TextModel or Qwen3_5ForCausalLM keys) replaces the checkpoint weights and is not cached. Needs a 1xN
        or RxN mesh: TP along axis 1, the rows replicas. Prompts are right-padded to the smallest of
        `sequence_length_buckets` (below `max_seq_len`) and `max_seq_len` that holds them."""
        assert mesh_device.get_num_devices() > 1, "runs the qwen36 TP prefill path"
        args = Qwen36ModelArgs(mesh_device=mesh_device, max_batch_size=1, max_seq_len=max_seq_len, enable_mtp=False)
        args.n_layers -= skip_layer
        assert args.n_layers > 0, f"skip_layer {skip_layer} leaves no layers"
        # the norms' statistics gathered over the TP axis only (qwen36 needs it on a mesh with several rows)
        args.prefill_fused_dist_norm = True
        # Also keeps the checkpoint weight cache apart from qwen36's block-float one (tensor_cache_bf16 suffix).
        args.weight_dtype = ttnn.bfloat16
        if hf_state_dict is None:
            state_dict, cache_path = args.load_state_dict(), args.weight_cache_path()
        else:
            state_dict, cache_path = remap_qwen36_state_dict(hf_state_dict), None
            # The embedding (models.ttt_compat Embedding) skips its cache only for dummy weights.
            args.dummy_weights = True
        # Qwen36Model always builds an LM head; the encoder never runs it.
        state_dict.setdefault("output.weight", torch.zeros(args.vocab_size, args.dim, dtype=torch.bfloat16))
        self.mesh_device = mesh_device
        # the embedding table stays on host: encode gathers the prompt's rows there (the device copy is freed below)
        self._embed_table = state_dict[args.get_state_dict_prefix("", None) + "tok_embeddings.weight"]
        assert self._embed_table.dtype == torch.bfloat16, self._embed_table.dtype
        with _high_precision():
            self.model = Qwen36Model(mesh_device, args, state_dict, tensor_cache_path=cache_path)
        for layer in self.model.layers:
            # The norms: the DistributedNorm wrappers and the RMSNorm each holds as .norm.
            norms = [layer.attention_norm, layer.ffn_norm]
            norms += [n.norm for n in norms if hasattr(n, "norm")]
            for module in [layer.attention, layer.feed_forward, *norms]:
                _set_hifi4(module)
        self._drop_decode_weights()
        ttnn.deallocate(self.model.embd.weights)

        assert max_seq_len % GDN_CHUNK == 0, f"max_seq_len {max_seq_len} is not a multiple of {GDN_CHUNK}"
        self._buckets = sorted({b for b in sequence_length_buckets if b < max_seq_len} | {max_seq_len})
        assert all(b % GDN_CHUNK == 0 for b in self._buckets), f"buckets {self._buckets} need multiples of {GDN_CHUNK}"
        # The encoder runs qwen36's stateless prefill (gdn_carry_state=False): each GDN layer starts from one persistent
        # zero state and writes no state back, and the attention layers have no KV caches (prefill fills them only when
        # allocated). Nothing is reset or re-uploaded per encode. Allocating the zero state here keeps the first
        # prefill from building the decode state (TPGatedDeltaNet.reset_state) instead.
        for layer in self.model.layers:
            if not layer.is_full_attention:
                layer.attention._ensure_zero_rec_f32()
        # Text-only prompts: ordinary 1D RoPE, so each bucket's cos / sin tables are fixed; uploaded once per bucket.
        self.model._build_request_rope(None, None)
        self._rope = {}

    def _drop_decode_weights(self) -> None:
        """Frees the weights only qwen36's decode paths read: the LM head, each MLP's separate gate / up (prefill runs
        the packed gate_up) and each DeltaNet's row-parallel out-projection (prefill runs the column-parallel one)."""
        ttnn.deallocate(self.model.lm_head_weight)
        small_m = self.model.args.prefill_small_m_max > 0
        for layer in self.model.layers:
            mlp, w = layer.feed_forward, layer.feed_forward.weights
            if mlp._fuse_gateup_agmm and w.w_gate_up is not None and not small_m:
                ttnn.deallocate(w.w1)
                ttnn.deallocate(w.w3)
            if getattr(layer.attention, "_out_colpar_prefill", False):
                ttnn.deallocate(layer.attention.tw["out"])

    def _bucket(self, token_count: int) -> int:
        buckets = [b for b in self._buckets if b >= token_count]
        if not buckets:
            raise ValueError(f"the prompt's {token_count} tokens exceed the largest bucket {self._buckets[-1]}")
        return buckets[0]

    def _rope_tables(self, T_pad: int):
        if T_pad not in self._rope:
            m, rep = self.model, ttnn.ReplicateTensorToMesh(self.mesh_device)
            self._rope[T_pad] = tuple(
                ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.device, mesh_mapper=rep)
                for t in m._rope_tp_cos_sin_torch(0, T_pad)
            )
        return self._rope[T_pad]

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids [1, T] -> [1, T, hidden] bf16."""
        with _high_precision():
            return self._encode(token_ids)

    def _encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        m = self.model
        B, T = token_ids.shape
        assert B == 1, "one prompt per call"
        T_pad = self._bucket(T)
        # Pad token 0 after the prompt: it only reaches the padding rows, trimmed below.
        ids = torch.nn.functional.pad(token_ids.to(torch.int32), (0, T_pad - T))

        # Qwen36Model.prefill_tp up to (not including) the final norm, without its state: no reset_tp, no valid_len
        # (it only masks the padding out of the GDN state and conv carry that this prefill drops).
        # the embedding's rows (as m.embd: bf16, TILE, hidden split over the TP axis, rows replicated)
        rows = self._embed_table[ids[0].long()].view(1, 1, T_pad, -1)
        mapper = ttnn.ShardTensor2dMesh(m.device, dims=(None, 3), mesh_shape=tuple(self.mesh_device.shape))
        x = ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.device, mesh_mapper=mapper)
        cos, sin = self._rope_tables(T_pad)

        for layer in m.layers:
            x = layer.forward(
                x,
                cos=cos,
                sin=sin,
                mode="prefill",
                chunk_size=GDN_CHUNK,
                gdn_capture_state=False,
                gdn_carry_state=False,
            )
        # The TP residual stream is fractured along hidden: [1, 1, T_pad, dim / tp] per device, each row a replica.
        mesh_shape = tuple(self.mesh_device.shape)
        full = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh_device, mesh_shape, dims=(0, 3)))
        ttnn.deallocate(x)
        self._release_prefill_buffers()
        return full[0, :, :T]

    # qwen36's per-shape prefill state, cached on its TT_CCL: the gather buffers of the all-gather matmuls, the fused
    # out-projection's outputs (about 0.2 GiB per chip for a 4,096-token bucket) and the fused norms' stats buffers
    # and semaphores
    _PREFILL_CACHES = ("_agmm_gather_buffers", "_qwen36_mmrs_prefill_bufs", "_fused_norm_resources")

    def warm_up(self) -> None:
        """One short encode: the state an encode keeps whatever the prompt (the DeltaNet layers' zero histories)
        made now, at load, not by the first prompt's encode between its per-shape buffers."""
        self.encode(torch.zeros(1, 1, dtype=torch.int64))

    def _release_prefill_buffers(self) -> None:
        """Frees the prefill's per-shape state after an encode (the device is idle: the output was read), and the
        bucket's RoPE tables: kept, they stay beside the DiTs for the whole call, more for a longer prompt, and split
        the free DRAM the DiTs' activations need. The next encode makes them again."""
        ccl = getattr(self.model, "tt_ccl", None)
        if ccl is None:
            return

        def free(v):
            if isinstance(v, ttnn.Tensor):
                ttnn.deallocate(v)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    free(item)

        ttnn.synchronize_device(self.mesh_device)
        for name in self._PREFILL_CACHES:
            for entry in ccl.__dict__.pop(name, {}).values():
                free(entry)
        for tables in self._rope.values():
            free(tables)
        self._rope = {}
