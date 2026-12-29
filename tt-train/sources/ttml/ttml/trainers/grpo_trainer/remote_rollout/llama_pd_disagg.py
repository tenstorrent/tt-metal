# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Real Llama-3.1-8B disaggregated P/D bridge (`tt-metal` prefill + `tt-blaze` decode).

Targets the production disaggregated P/D serving architecture for
``meta-llama/Llama-3.1-8B-Instruct``:

* **Prefill (`tt_metal_prefill`)**: ``models/demos/llama_3p1_8b_d_p`` launched via
  ``models/demos/common/prefill/runners/prefill_runner.py`` with
  ``PREFILL_MODEL=llama_3p1_8b`` on 1 Blackhole Galaxy (``4x8``, SP=4 / TP=8).
  Exports ``KvChunkAddressTable`` with 16 configs
  (``k_h0..k_h7``, ``v_h0..v_h7``; 32-token ``bfloat8_b`` pages, 4352 B/chunk).
* **Decode (`tt_blaze_decode`)**: ``blaze_models.llama.llama_3p1_8b.serve``
  launched via ``ttrun.py`` with
  ``single_bh_galaxy_llama_reload_mesh_graph_descriptor.textproto`` on 1 Blackhole
  Galaxy (13-stage reload ring: stage 0 ``4x2`` embed + LM head, stages 1..12
  ``1x2`` decoders looping the 32 layers). Exports the matching 16-config
  ``KvChunkAddressTable`` (``k_h0..k_h7``, ``v_h0..v_h7``; 32-token
  ``bfloat8_b`` pages, 4352 B/chunk).
* **Frontend & KV migration**: ``tt-d-gen`` Dynamo frontend + dual-table KVM
  (``KV_MANAGER_KV_CHUNK_TABLE_PATHS=<kv_table.pb>,<weight_table.pb>``).

This module provides:
1. :class:`Llama31PDClusterSpec` and launch/config generators matching the real
   ``tt-metal``, ``tt-blaze``, and ``tt-d-gen`` worker contracts.
2. :func:`extract_llama_prefill_weight_dict` and
   :func:`pack_hf_weights_for_llama_prefill`, mapping HuggingFace-keyed trainer
   weights onto ``models/demos/llama_3p1_8b_d_p`` live DRAM tensor layouts
   (including Meta-interleaved Q/K RoPE and per-TP ``Q|K|V`` fused packing).
3. :class:`LlamaPrefillWeightControlRuntime` and
   :func:`start_prefill_weight_control_server`, exposing the
   ``PDWeightCoordinator`` HTTP control plane for the ``tt-metal`` prefill
   worker (pause barrier draining active ``prefill_chunk`` calls, in-place DRAM
   weight copy from :class:`DisaggregatedWeightReceiver`, and ``LlamaKVCache.truncate_prefix``
   flush).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

import torch
import ttnn

from .disaggregated_weight_bridge import DisaggregatedWeightReceiver
from .pd_weight_coordinator import KVMigrationContract, validate_kv_migration_contract
from .weight_table import _global_shape_from_local, _tensor_shard_dims

LLAMA31_KV_CONFIG_NAMES: Tuple[str, ...] = tuple(f"k_h{h}" for h in range(8)) + tuple(f"v_h{h}" for h in range(8))
_BFP8_TILE_BYTES = 1088  # 32x32 bfloat8_b tile (1024 mantissa + 64 exponent)
_TILE_SIZE = 32


@dataclass(frozen=True)
class Llama31PDClusterSpec:
    """Topology and wire-contract constants for Llama-3.1-8B disaggregated P/D."""

    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    num_layers: int = 32
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 128256

    # Prefill (tt-metal models/demos/llama_3p1_8b_d_p on 1x BH Galaxy 4x8)
    prefill_model_key: str = "llama_3p1_8b"
    prefill_service_id: str = "llama31_prefill"
    prefill_mesh_shape: Tuple[int, int] = (4, 8)
    prefill_sp: int = 4
    prefill_tp: int = 8
    prefill_chunk_size: int = 1024
    prefill_layer_ack_d2h: bool = False

    # Decode (tt-blaze blaze_models.llama.llama_3p1_8b.serve on 1x BH Galaxy 13-stage reload ring)
    decode_module: str = "blaze_models.llama.llama_3p1_8b.serve"
    decode_mesh_graph_descriptor: str = "single_bh_galaxy_llama_reload_mesh_graph_descriptor.textproto"
    decode_socket_prefix: str = "llama31_8b"
    decode_num_ranks: int = 13

    # Shared KV migration contract (k_h0..k_h7, v_h0..v_h7, 32-token BF8_B pages)
    kv_config_names: Tuple[str, ...] = LLAMA31_KV_CONFIG_NAMES
    kv_block_size: int = 32
    kv_dtype: str = "bfloat8_b"
    max_seq_len: int = 8192
    n_slots: int = 2

    @property
    def kv_chunk_size_bytes(self) -> int:
        return (self.kv_block_size // _TILE_SIZE) * (self.head_dim // _TILE_SIZE) * _BFP8_TILE_BYTES


def llama31_prefill_kv_contract(spec: Llama31PDClusterSpec = Llama31PDClusterSpec()) -> KVMigrationContract:
    """Return the KV-migration contract exported by ``models/demos/llama_3p1_8b_d_p``."""
    return KVMigrationContract(
        config_names=spec.kv_config_names,
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
        dtype=spec.kv_dtype,
        max_seq_len=spec.max_seq_len,
    )


def llama31_decode_kv_contract(spec: Llama31PDClusterSpec = Llama31PDClusterSpec()) -> KVMigrationContract:
    """Return the KV-migration contract exported by ``blaze_models.llama.llama_3p1_8b.serve``."""
    contract = KVMigrationContract(
        config_names=spec.kv_config_names,
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
        dtype=spec.kv_dtype,
        max_seq_len=spec.max_seq_len,
    )
    validate_kv_migration_contract(llama31_prefill_kv_contract(spec), contract)
    return contract


def build_llama31_prefill_runner_env(
    spec: Llama31PDClusterSpec = Llama31PDClusterSpec(),
    *,
    checkpoint_path: str,
    kv_table_path: str,
    device_map_path: str,
    model_descriptor_path: Optional[str] = None,
    socket_dir: str = "/tmp/tt_prefill_sockets",
    num_users: Optional[int] = None,
) -> Dict[str, str]:
    """Build environment variables for ``models/demos/common/prefill/runners/prefill_runner.py``."""
    env = {
        "PREFILL_MODEL": spec.prefill_model_key,
        "PREFILL_H2D_SERVICE_ID": spec.prefill_service_id,
        "PREFILL_CHUNK_SIZE": str(spec.prefill_chunk_size),
        "PREFILL_MAX_SEQ_LEN": str(spec.max_seq_len),
        "PREFILL_NUM_USERS": str(spec.n_slots if num_users is None else int(num_users)),
        "PREFILL_LAYER_ACK_D2H": "1" if spec.prefill_layer_ack_d2h else "0",
        "PREFILL_HF_MODEL": str(checkpoint_path),
        "PREFILL_ENABLE_MIGRATION": "1",
        "PREFILL_MIGRATION_EXPORT_TO_FILE": "1",
        "PREFILL_MIGRATION_TABLE_PATH": str(kv_table_path),
        "PREFILL_MIGRATION_DEVICE_MAP_PATH": str(device_map_path),
        "PREFILL_WEIGHT_CONTROL_HOOK": (
            "ttml.trainers.grpo_trainer.remote_rollout.llama_pd_disagg:maybe_start_prefill_weight_control_from_env"
        ),
        "TT_METAL_SOCKET_DESCRIPTOR_DIR": str(socket_dir),
    }
    if model_descriptor_path is not None:
        env["PREFILL_MODEL_DESCRIPTOR_PATH"] = str(model_descriptor_path)
    return env


def build_llama31_blaze_decode_cmd(
    spec: Llama31PDClusterSpec = Llama31PDClusterSpec(),
    *,
    ttrun_path: str,
    mesh_graph_descriptor_path: str,
    hosts: str,
    model_path: str,
    kv_table_path: str,
    device_map_path: str,
    n_slots: Optional[int] = None,
    done_file: Optional[str] = None,
    mpi_args: Optional[str] = None,
    python_executable: str = "python",
) -> List[str]:
    """Build the ``ttrun.py`` command line for ``blaze_models.llama.llama_3p1_8b.serve``."""
    cmd = [
        python_executable,
        str(ttrun_path),
        "--skip-executable-check",
        "--hosts",
        str(hosts),
        "--mesh-graph-descriptor",
        str(mesh_graph_descriptor_path),
    ]
    if mpi_args:
        cmd.extend(["--mpi-args", str(mpi_args)])
    cmd.extend(
        [
            "--",
            python_executable,
            "-u",
            "-m",
            spec.decode_module,
            "--model-path",
            str(model_path),
            "--n-slots",
            str(spec.n_slots if n_slots is None else int(n_slots)),
            "--io-socket-descriptor-prefix",
            spec.decode_socket_prefix,
            "--migration-table-path",
            str(kv_table_path),
            "--migration-device-map-path",
            str(device_map_path),
        ]
    )
    if done_file is not None:
        cmd.extend(["--done-file", str(done_file)])
    return cmd


def build_llama31_dynamo_prefill_config(
    spec: Llama31PDClusterSpec = Llama31PDClusterSpec(),
    *,
    model_path: str,
    kv_table_path: str,
    weight_table_path: str,
    kvm_control_url: str,
    kvm_id: str = "prefill-0",
    control_url: Optional[str] = None,
    max_slots: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a ``tt-d-gen`` Dynamo disaggregated prefill worker config for Llama-3.1-8B."""
    cfg: Dict[str, Any] = {
        "model": spec.model_id,
        "model_path": str(model_path),
        "role": "prefill",
        "backend": "tt_metal_prefill",
        "service_id": spec.prefill_service_id,
        "num_layers": spec.num_layers,
        "kv_block_size": spec.kv_block_size,
        "chunk_size": spec.prefill_chunk_size,
        "max_seq_len": spec.max_seq_len,
        "max_slots": spec.n_slots if max_slots is None else int(max_slots),
        "kv_manager": "kvm",
        "kvm_id": str(kvm_id),
        "kvm_control_url": str(kvm_control_url).rstrip("/"),
        "kv_chunk_table_paths": [str(kv_table_path), str(weight_table_path)],
        "kv_config_names": list(spec.kv_config_names),
    }
    if control_url is not None:
        cfg["weight_control_url"] = str(control_url).rstrip("/")
    return cfg


def build_llama31_dynamo_decode_config(
    spec: Llama31PDClusterSpec = Llama31PDClusterSpec(),
    *,
    model_path: str,
    kv_table_path: str,
    weight_table_path: str,
    kvm_control_url: str,
    kvm_id: str = "decode-0",
    control_url: Optional[str] = None,
    max_slots: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a ``tt-d-gen`` Dynamo disaggregated decode worker config for Llama-3.1-8B."""
    cfg: Dict[str, Any] = {
        "model": spec.model_id,
        "model_path": str(model_path),
        "role": "decode",
        "backend": "tt_blaze_decode",
        "h2d_socket_id": spec.decode_socket_prefix,
        "d2h_socket_id": spec.decode_socket_prefix,
        "num_layers": spec.num_layers,
        "kv_block_size": spec.kv_block_size,
        "max_seq_len": spec.max_seq_len,
        "max_slots": spec.n_slots if max_slots is None else int(max_slots),
        "kv_manager": "kvm",
        "kvm_id": str(kvm_id),
        "kvm_control_url": str(kvm_control_url).rstrip("/"),
        "kv_chunk_table_paths": [str(kv_table_path), str(weight_table_path)],
        "kv_config_names": list(spec.kv_config_names),
    }
    if control_url is not None:
        cfg["weight_control_url"] = str(control_url).rstrip("/")
    return cfg


def _convert_hf_qk_to_meta_interleaved(
    weight: torch.Tensor,
    num_heads: int,
    head_dim: int,
    hidden_size: int,
) -> torch.Tensor:
    """Convert HF split-half RoPE Q/K weights to Meta interleaved-pair ordering.

    Matches ``models.demos.llama_3p1_8b_d_p.tt.qkv.QKVProjection._convert_qk_heads``.
    """
    return (
        weight.reshape(num_heads, 2, head_dim // 2, hidden_size)
        .transpose(1, 2)
        .reshape(num_heads, head_dim, hidden_size)
    )


def pack_hf_weights_for_llama_prefill(
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    num_layers: int = 32,
    tp: int = 8,
    include_lm_head: bool = False,
    hidden_size: int = 4096,
    num_attention_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    hf_rope: bool = True,
) -> Dict[str, torch.Tensor]:
    """Convert HF-keyed Llama weights to ``models/demos/llama_3p1_8b_d_p`` host layouts.

    Parameters
    ----------
    hf_rope:
        When ``True`` (default, raw HuggingFace safetensors), Q/K projection rows
        are converted from HF split-half RoPE to Meta interleaved-pair ordering.
        Pass ``False`` when packing weights exported from ``ttml`` (which already
        stores Meta-interleaved Q/K rows via ``unpermute_proj_rows``).

    The returned dictionary keys match :func:`extract_llama_prefill_weight_dict`:
      * ``embedding.weight``: ``[1, 1, vocab, hidden]`` bfloat16
      * ``layers.{i}.input_norm.weight``: ``[1, 1, hidden // 32, 32]`` bfloat16
      * ``layers.{i}.post_attention_norm.weight``: ``[1, 1, hidden // 32, 32]`` bfloat16
      * ``layers.{i}.qkv.qkv_weight``: ``[1, 1, hidden, tp * ((q_per_tp + 2 * kv_per_tp) * head_dim)]``
        bfloat16 with Meta-interleaved Q/K RoPE and per-TP ``Q_i|K_i|V_i`` columns
      * ``layers.{i}.output_projection.o_weight``: ``[hidden, hidden]`` transposed ``[in, out]``
      * ``layers.{i}.mlp.gate_weight`` / ``up_weight``: ``[hidden, intermediate]`` transposed
      * ``layers.{i}.mlp.down_weight``: ``[intermediate, hidden]`` transposed
      * ``head.norm.weight`` / ``head.weight`` (when ``include_lm_head=True``)
    """
    if hidden_size % _TILE_SIZE != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be a multiple of {_TILE_SIZE}")
    if num_attention_heads % tp != 0 or num_kv_heads % tp != 0:
        raise ValueError(
            f"num_attention_heads ({num_attention_heads}) and num_kv_heads ({num_kv_heads}) "
            f"must be divisible by tp ({tp})"
        )
    local_q_heads = num_attention_heads // tp
    local_kv_heads = num_kv_heads // tp
    local_qkv_width = (local_q_heads + 2 * local_kv_heads) * head_dim

    packed: Dict[str, torch.Tensor] = {}

    if "model.embed_tokens.weight" in hf_state_dict:
        emb = hf_state_dict["model.embed_tokens.weight"].to(torch.bfloat16).contiguous()
        vocab_size = emb.shape[0]
        packed["embedding.weight"] = emb.reshape(1, 1, vocab_size, hidden_size)

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        out_prefix = f"layers.{layer_idx}"

        in_norm = hf_state_dict[f"{prefix}.input_layernorm.weight"].to(torch.bfloat16).contiguous()
        post_norm = hf_state_dict[f"{prefix}.post_attention_layernorm.weight"].to(torch.bfloat16).contiguous()
        packed[f"{out_prefix}.input_norm.weight"] = in_norm.reshape(1, 1, hidden_size // _TILE_SIZE, _TILE_SIZE)
        packed[f"{out_prefix}.post_attention_norm.weight"] = post_norm.reshape(
            1, 1, hidden_size // _TILE_SIZE, _TILE_SIZE
        )

        raw_q = hf_state_dict[f"{prefix}.self_attn.q_proj.weight"]
        raw_k = hf_state_dict[f"{prefix}.self_attn.k_proj.weight"]
        if hf_rope:
            q_heads = _convert_hf_qk_to_meta_interleaved(raw_q, num_attention_heads, head_dim, hidden_size)
            k_heads = _convert_hf_qk_to_meta_interleaved(raw_k, num_kv_heads, head_dim, hidden_size)
        else:
            q_heads = raw_q.reshape(num_attention_heads, head_dim, hidden_size)
            k_heads = raw_k.reshape(num_kv_heads, head_dim, hidden_size)
        v_heads = hf_state_dict[f"{prefix}.self_attn.v_proj.weight"].reshape(num_kv_heads, head_dim, hidden_size)

        groups = []
        for tp_coord in range(tp):
            q0 = tp_coord * local_q_heads
            kv0 = tp_coord * local_kv_heads
            q_local = q_heads[q0 : q0 + local_q_heads].reshape(local_q_heads * head_dim, hidden_size)
            k_local = k_heads[kv0 : kv0 + local_kv_heads].reshape(local_kv_heads * head_dim, hidden_size)
            v_local = v_heads[kv0 : kv0 + local_kv_heads].reshape(local_kv_heads * head_dim, hidden_size)
            groups.append(torch.cat((q_local, k_local, v_local), dim=0).transpose(-2, -1))
        qkv_packed = torch.cat(groups, dim=-1).to(torch.bfloat16).contiguous()
        packed[f"{out_prefix}.qkv.qkv_weight"] = qkv_packed.reshape(1, 1, hidden_size, tp * local_qkv_width)

        packed[f"{out_prefix}.output_projection.o_weight"] = (
            hf_state_dict[f"{prefix}.self_attn.o_proj.weight"].to(torch.bfloat16).transpose(-2, -1).contiguous()
        )
        packed[f"{out_prefix}.mlp.gate_weight"] = (
            hf_state_dict[f"{prefix}.mlp.gate_proj.weight"].to(torch.bfloat16).transpose(-2, -1).contiguous()
        )
        packed[f"{out_prefix}.mlp.up_weight"] = (
            hf_state_dict[f"{prefix}.mlp.up_proj.weight"].to(torch.bfloat16).transpose(-2, -1).contiguous()
        )
        packed[f"{out_prefix}.mlp.down_weight"] = (
            hf_state_dict[f"{prefix}.mlp.down_proj.weight"].to(torch.bfloat16).transpose(-2, -1).contiguous()
        )

    if include_lm_head:
        final_norm = hf_state_dict["model.norm.weight"].to(torch.bfloat16).contiguous()
        packed["head.norm.weight"] = final_norm.reshape(1, 1, hidden_size // _TILE_SIZE, _TILE_SIZE)
        packed["head.weight"] = hf_state_dict["lm_head.weight"].to(torch.bfloat16).transpose(0, 1).contiguous()

    return packed


def extract_llama_prefill_weight_dict(prefill_model: Any) -> Dict[str, "ttnn.Tensor"]:
    """Extract live device weight tensors from a ``models/demos/llama_3p1_8b_d_p`` ``PrefillModel``."""
    weights: Dict[str, "ttnn.Tensor"] = {}
    if getattr(prefill_model, "embedding", None) is not None:
        weights["embedding.weight"] = prefill_model.embedding.weight
    for layer_idx, layer in enumerate(getattr(prefill_model, "layers", ())):
        prefix = f"layers.{layer_idx}"
        weights[f"{prefix}.input_norm.weight"] = layer.input_norm.weight
        weights[f"{prefix}.post_attention_norm.weight"] = layer.post_attention_norm.weight
        weights[f"{prefix}.qkv.qkv_weight"] = layer.qkv.qkv_weight
        weights[f"{prefix}.output_projection.o_weight"] = layer.output_projection.o_weight
        weights[f"{prefix}.mlp.gate_weight"] = layer.mlp.gate_weight
        weights[f"{prefix}.mlp.up_weight"] = layer.mlp.up_weight
        weights[f"{prefix}.mlp.down_weight"] = layer.mlp.down_weight
    head = getattr(prefill_model, "head", None)
    if head is not None:
        weights["head.norm.weight"] = head.norm.weight
        weights["head.weight"] = head.weight
    return weights


def build_llama_prefill_staging_manifest(live_weights: Mapping[str, "ttnn.Tensor"]) -> List[Dict[str, Any]]:
    """Build a ``TILE_LAYOUT`` KVM staging manifest for ``llama_3p1_8b_d_p`` live weights.

    ``models/demos/llama_3p1_8b_d_p`` keeps ``embedding.weight`` and ``RMSNorm``
    weights in ``ROW_MAJOR_LAYOUT`` DRAM while linear weights use ``TILE_LAYOUT``.
    Because KVM weight pads transport all tensors in ``TILE_LAYOUT``, this helper
    emits ``layout="TILE"`` entries matching every live tensor's per-chip shape,
    dtype, and multi-device ``shard_dims``/``global_shape``;
    :class:`LlamaPrefillWeightControlRuntime` converts ``TILE -> ROW_MAJOR`` on
    device during :meth:`commit_weights` while preserving live buffer addresses.
    """
    manifest: List[Dict[str, Any]] = []
    for key in sorted(live_weights.keys()):
        tensor = live_weights[key]
        chip_tensors = ttnn.get_device_tensors(tensor)
        local_shape = [int(d) for d in (chip_tensors[0].shape if chip_tensors else tensor.shape)]
        if tensor.dtype != ttnn.bfloat16:
            raise ValueError(f"Llama prefill weight {key!r} must be bfloat16, got {tensor.dtype}")
        if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError(f"Llama prefill weight {key!r} must use interleaved DRAM, got {tensor.memory_config()}")
        if len(local_shape) < 2 or local_shape[-1] % _TILE_SIZE != 0:
            raise ValueError(f"Llama prefill weight {key!r} shape {local_shape} is not tile-width aligned")
        entry: Dict[str, Any] = {
            "key": key,
            "shape": local_shape,
            "dtype": "BFLOAT16",
            "layout": "TILE",
        }
        shard_dims = _tensor_shard_dims(tensor)
        if shard_dims is not None:
            entry["shard_dims"] = shard_dims
            dev = tensor.device()
            if dev is not None and hasattr(dev, "shape"):
                entry["global_shape"] = _global_shape_from_local(
                    local_shape, tuple(int(x) for x in dev.shape), shard_dims
                )
        manifest.append(entry)
    return manifest


class LlamaPrefillWeightControlRuntime:
    """Worker-side weight-sync control plane for ``tt-metal`` ``llama_3p1_8b_d_p`` prefill.

    Serializes in-place DRAM weight commits and KV-cache prefix flushes against
    ``PrefillModel.prefill_chunk()`` execution and serves the HTTP endpoints
    expected by :class:`PDWeightCoordinator`:
    ``GET /health``, ``GET /landing_slot``, ``POST /pause_generation``,
    ``POST /commit_weights``, ``POST /flush_cache``, ``POST /resume_generation``.
    """

    def __init__(
        self,
        *,
        receiver: DisaggregatedWeightReceiver,
        live_weights: Mapping[str, "ttnn.Tensor"],
        kv_caches: Sequence[Any] = (),
        kv_contract: Optional[KVMigrationContract] = None,
        initial_version: int = 0,
    ) -> None:
        missing = [k for k in receiver.summary.keys if k not in live_weights]
        if missing:
            raise KeyError(f"LlamaPrefillWeightControlRuntime missing live weight tensors for keys: {missing[:5]}")
        self.receiver = receiver
        self.live_weights: Dict[str, "ttnn.Tensor"] = dict(live_weights)
        self.kv_caches: List[Any] = list(kv_caches)
        self.kv_contract = kv_contract or llama31_prefill_kv_contract()
        self.active_version: int = int(initial_version)

        self._cond = threading.Condition()
        self._pause_requested: bool = False
        self._paused: bool = False
        self._closed: bool = False
        self._active_chunks: int = 0

    def close(self) -> None:
        """Mark runtime closed and wake any threads waiting in :meth:`chunk_execution_guard`."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @contextlib.contextmanager
    def chunk_execution_guard(self) -> Iterator[None]:
        """Guard a single ``prefill_chunk()`` call against concurrent weight swaps.

        Blocks new chunks while paused (or while a pause barrier is draining),
        and notifies :meth:`pause_generation` once the last in-flight chunk exits.
        """
        with self._cond:
            while (self._pause_requested or self._paused) and not self._closed:
                self._cond.wait()
            if self._closed:
                raise RuntimeError("LlamaPrefillWeightControlRuntime has been closed")
            self._active_chunks += 1
        try:
            yield
        finally:
            with self._cond:
                self._active_chunks -= 1
                if self._active_chunks == 0:
                    self._cond.notify_all()

    def health(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "status": "ok",
                "role": "prefill",
                "backend": "tt_metal_prefill",
                "paused": self._paused,
                "active_chunks": self._active_chunks,
                "active_slot": self.receiver.active_slot,
                "active_version": self.active_version,
                "kv_contract": self.kv_contract.to_dict(),
            }

    def landing_slot(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "status": "ok",
                "role": "prefill",
                "backend": "tt_metal_prefill",
                "landing_slot": self.receiver.next_landing_slot(),
                "active_slot": self.receiver.active_slot,
                "active_version": self.active_version,
            }

    def pause_generation(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._cond:
            self._pause_requested = True
            while self._active_chunks > 0:
                self._cond.wait()
            self._paused = True
            return {
                "status": "ok",
                "role": "prefill",
                "backend": "tt_metal_prefill",
                "landing_slot": self.receiver.next_landing_slot(),
                "active_slot": self.receiver.active_slot,
                "weight_version": self.active_version,
                "drain_s": time.perf_counter() - t0,
            }

    def commit_weights(self, *, slot: int, weight_version: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._cond:
            if not self._paused:
                raise RuntimeError("LlamaPrefillWeightControlRuntime.commit_weights requires pause_generation() first")
            if not getattr(self.receiver, "direct_dram", False):
                landed_per_submesh = self.receiver.slot_weight_dicts(int(slot))
                landed = landed_per_submesh[0]
                converted_bufs = []
                for key in self.receiver.summary.keys:
                    src_t = landed[key]
                    dst_t = self.live_weights[key]
                    if src_t.layout == dst_t.layout:
                        ttnn.copy(src_t, dst_t)
                    else:
                        converted = ttnn.to_layout(src_t, dst_t.layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.copy(converted, dst_t)
                        converted_bufs.append(converted)
                for sm in self.receiver.submeshes:
                    ttnn.synchronize_device(sm)
                for converted in converted_bufs:
                    ttnn.deallocate(converted)
            self.receiver.active_slot = int(slot)
            self.active_version = int(weight_version)
            return {
                "status": "ok",
                "role": "prefill",
                "backend": "tt_metal_prefill",
                "direct_dram": bool(getattr(self.receiver, "direct_dram", False)),
                "active_slot": self.receiver.active_slot,
                "active_version": self.active_version,
                "weight_version": self.active_version,
                "commit_s": time.perf_counter() - t0,
            }

    def flush_cache(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        flushed_slots = 0
        with self._cond:
            for cache in self.kv_caches:
                num_users = int(getattr(cache, "num_users", 0))
                truncate = getattr(cache, "truncate_prefix", None)
                if truncate is not None and num_users > 0:
                    for slot_idx in range(num_users):
                        truncate(slot_idx, 0)
                        flushed_slots += 1
        return {
            "status": "ok",
            "role": "prefill",
            "backend": "tt_metal_prefill",
            "flushed_slots": flushed_slots,
            "flush_s": time.perf_counter() - t0,
        }

    def resume_generation(self) -> Dict[str, Any]:
        with self._cond:
            self._pause_requested = False
            self._paused = False
            self._cond.notify_all()
            return {
                "status": "ok",
                "role": "prefill",
                "backend": "tt_metal_prefill",
                "active_version": self.active_version,
            }


def _make_prefill_control_handler(runtime: LlamaPrefillWeightControlRuntime):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._send_json(200, runtime.health())
                elif self.path == "/landing_slot":
                    self._send_json(200, runtime.landing_slot())
                else:
                    self._send_json(404, {"error": f"unknown path: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/pause_generation":
                    self._send_json(200, runtime.pause_generation())
                elif self.path == "/commit_weights":
                    ver = body.get("weight_version", body.get("version"))
                    if ver is None:
                        self._send_json(400, {"error": "commit_weights requires 'weight_version' or 'version'"})
                        return
                    slot = int(body.get("slot", 0))
                    self._send_json(200, runtime.commit_weights(slot=slot, weight_version=int(ver)))
                elif self.path == "/flush_cache":
                    self._send_json(200, runtime.flush_cache())
                elif self.path == "/resume_generation":
                    self._send_json(200, runtime.resume_generation())
                else:
                    self._send_json(404, {"error": f"unknown path: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return _Handler


def start_prefill_weight_control_server(
    runtime: LlamaPrefillWeightControlRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 30011,
) -> ThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` serving :class:`LlamaPrefillWeightControlRuntime`."""
    return ThreadingHTTPServer((host, int(port)), _make_prefill_control_handler(runtime))


@dataclass
class PrefillWeightControlHandle:
    """Lifecycle handle returned by :func:`maybe_start_prefill_weight_control_from_env`."""

    runtime: LlamaPrefillWeightControlRuntime
    receiver: DisaggregatedWeightReceiver
    server: ThreadingHTTPServer
    thread: threading.Thread
    url: str

    def close(self) -> None:
        self.runtime.close()
        try:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=5.0)
        finally:
            self.receiver.close()


def maybe_start_prefill_weight_control_from_env(
    runtime: Any,
    kv_caches: Any,
    mesh_device: Any,
) -> Optional[PrefillWeightControlHandle]:
    """Start the Llama-3.1-8B prefill weight-sync receiver + HTTP server when env vars are set.

    Activated when ``PREFILL_WEIGHT_CONTROL_PORT`` is set in the environment.
    Environment variables:
      * ``PREFILL_WEIGHT_CONTROL_PORT``: HTTP listen port (required to activate).
      * ``PREFILL_WEIGHT_CONTROL_HOST``: Bind address (default ``0.0.0.0``).
      * ``PREFILL_WEIGHT_TABLE_PATH``: Output path for the weight ``KvChunkAddressTable`` protobuf
        (default ``/tmp/prefill_weights.pb``).
      * ``PREFILL_WEIGHT_MANIFEST_PATH``: Optional JSON manifest output path for trainer sender parity.
      * ``PREFILL_WEIGHT_HOST_NAME``: KVM host name registered in the weight table (default ``prefill-0``).
      * ``PREFILL_WEIGHT_MESH_ID``: Optional mesh ID override (default ``0``; set empty to disable).
      * ``PREFILL_WEIGHT_NUM_SLOTS``: Number of DRAM staging slots (default ``1``).
    """
    port_raw = os.environ.get("PREFILL_WEIGHT_CONTROL_PORT", "").strip()
    if not port_raw:
        return None
    port = int(port_raw)
    host = os.environ.get("PREFILL_WEIGHT_CONTROL_HOST", "0.0.0.0").strip() or "0.0.0.0"
    pb_path = os.environ.get("PREFILL_WEIGHT_TABLE_PATH", "/tmp/prefill_weights.pb").strip()
    manifest_path = os.environ.get("PREFILL_WEIGHT_MANIFEST_PATH", "").strip() or None
    host_name = os.environ.get("PREFILL_WEIGHT_HOST_NAME", "prefill-0").strip() or "prefill-0"
    mesh_id_raw = os.environ.get("PREFILL_WEIGHT_MESH_ID", "0").strip()
    mesh_id_override: Optional[int] = int(mesh_id_raw) if mesh_id_raw else None
    num_slots = int(os.environ.get("PREFILL_WEIGHT_NUM_SLOTS", "1").strip() or "1")

    prefill_model = getattr(runtime, "model", runtime)
    live_weights = extract_llama_prefill_weight_dict(prefill_model)
    direct_dram = os.environ.get("PREFILL_WEIGHT_DIRECT_DRAM", "1").strip() != "0"
    os.makedirs(os.path.dirname(os.path.abspath(pb_path)), exist_ok=True)

    if direct_dram:
        receiver = DisaggregatedWeightReceiver(
            submeshes=[mesh_device],
            live_weights=live_weights,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            pb_path=pb_path,
            num_slots=1,
        )
        manifest = receiver.manifest
    else:
        manifest = build_llama_prefill_staging_manifest(live_weights)
        receiver = DisaggregatedWeightReceiver(
            submeshes=[mesh_device],
            manifest=manifest,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            pb_path=pb_path,
            num_slots=num_slots,
            allow_sharded=True,
        )
    if manifest_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
    caches_seq = (
        list(kv_caches) if isinstance(kv_caches, (list, tuple)) else ([kv_caches] if kv_caches is not None else [])
    )
    ctrl_runtime = LlamaPrefillWeightControlRuntime(
        receiver=receiver,
        live_weights=live_weights,
        kv_caches=caches_seq,
    )
    server = start_prefill_weight_control_server(ctrl_runtime, host=host, port=port)
    thread = threading.Thread(target=server.serve_forever, name="prefill-weight-control", daemon=True)
    thread.start()
    url = f"http://{host}:{server.server_address[1]}"
    logger.info(
        "[prefill-weight-control] listening on %s, weight table=%s (%d tensors, %d chunks, %.2f MiB)",
        url,
        pb_path,
        receiver.summary.num_tensors,
        receiver.summary.num_chunks,
        receiver.summary.total_bytes / (1024 * 1024),
    )
    return PrefillWeightControlHandle(
        runtime=ctrl_runtime,
        receiver=receiver,
        server=server,
        thread=thread,
        url=url,
    )
