# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo-dspark drafter context K/V on the prefill galaxy: the drafter window decode would otherwise walk.

Decode's DSpark drafter attends a ``sliding_window`` (32,768) of context K/V built from the target's taps: per
position, ``h = hidden_norm(fc(cat(taps)))`` over the outputs of target layers 1/16/31/46/61, and per drafter layer
``k = rope(k_norm(k_proj(h)))``, ``v = v_proj(h)``. Prefill produces every tap anyway, so it computes the same K/V
and migrates them with the target's; decode then refills one page instead of walking the window.

The residual stream is TP-sharded on hidden, so ``fc`` is row-parallel per tap: each chip holds the input rows of
every tap's ``[hidden, hidden]`` slice that match its hidden slice, and folds the tap into the chunk's fp32 partial
sum as the tap's layer finishes, so no tap outlives its layer. After the last target layer one TP all-reduce
(``MeshConfig.allreduce``, reduce-scatter then all-gather) sums the partials, in bf16 as GPT-OSS prefill's attention
all-reduce does; then the sum is normed and projected per drafter layer, one kv head per TP column as the target's.
The checkpoint's RoPE is rotate_half while ``rotary_embedding_indexed`` rotates adjacent pairs, so k_proj rows and
k_norm move to adjacent-pair order per head, as tt-blaze's decode weights do; decode's K cache holds keys in that
order. Theta and head_dim equal the target's, so the target's indexed RoPE tables serve.

K and V go into circular slabs from which ``kv_migration`` rebuilds decode's window rings after each forward, as it
does for the target's local layers. A forward writes its chunks in order and the rings are exported only at its end,
so the slabs must hold the window behind any chunk end: whole chunks covering the window plus the chunk the end falls
in (``drafter_slab_capacity``), whatever the number of chunks per forward.

``drafter_weights`` is the one place the host layouts live; the device weights and the CPU tests both read it.
"""

from pathlib import Path

import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import GptOssKVCache, allocate_kv_cache
from models.demos.gpt_oss_d_p.tt.attention.operations import apply_rope
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .config import DsparkConfig

# Bump when a drafter weight layout changes.
DRAFTER_CACHE_VERSION = 2


def drafter_cache_name(config: DsparkConfig) -> str:
    """The drafter's weight cache directory under the model's, keyed on its checkpoint and layouts."""
    return f"dspark-{config.fingerprint}-v{DRAFTER_CACHE_VERSION}"


def dspark_tensors(config: DsparkConfig) -> dict[str, torch.Tensor]:
    """The checkpoint tensors the context K/V need: fc, hidden_norm and every layer's k/v projections and k_norm."""
    names = ["fc.weight", "hidden_norm.weight"] + [
        f"layers.{layer}.self_attn.{name}.weight"
        for layer in range(config.num_hidden_layers)
        for name in ("k_proj", "v_proj", "k_norm")
    ]
    with safe_open(str(Path(config.model_dir) / "model.safetensors"), framework="pt", device="cpu") as fh:
        return {name: fh.get_tensor(name) for name in names}


def pair_order(head_dim: int) -> torch.Tensor:
    """Source channel of each position when rotate_half's pairs ``(i, i + head_dim / 2)`` become ``(2i, 2i + 1)``."""
    half = torch.arange(head_dim // 2)
    return torch.stack([half, half + head_dim // 2], dim=1).flatten()


def paired_rows(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """``[heads * head_dim, ...]`` with every head's rows in :func:`pair_order`."""
    heads = weight.shape[0] // head_dim
    return weight.reshape(heads, head_dim, *weight.shape[1:])[:, pair_order(head_dim)].reshape(weight.shape)


def drafter_weights(state: dict[str, torch.Tensor], config: DsparkConfig) -> dict[str, torch.Tensor]:
    """Host weights as uploaded: ``fc_<tap layer>`` [1, 1, hidden in, hidden out] (row-parallel over TP),
    ``k_proj_<l>`` and ``v_proj_<l>`` [1, 1, hidden, kv heads * head_dim] (column-parallel), pair-ordered keys, and
    the replicated norms."""
    hidden, hd = config.hidden_size, config.head_dim
    fc = state["fc.weight"]
    weights = {
        f"fc_{layer}": fc[:, i * hidden : (i + 1) * hidden].T.contiguous()[None, None]
        for i, layer in enumerate(config.target_layer_ids)
    }
    weights["hidden_norm"] = state["hidden_norm.weight"].float().reshape(1, 1, 1, -1)
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}.self_attn"
        weights[f"k_proj_{layer}"] = paired_rows(state[f"{prefix}.k_proj.weight"], hd).T.contiguous()[None, None]
        weights[f"v_proj_{layer}"] = state[f"{prefix}.v_proj.weight"].T.contiguous()[None, None]
        weights[f"k_norm_{layer}"] = paired_rows(state[f"{prefix}.k_norm.weight"], hd).float().reshape(1, 1, 1, -1)
    return weights


def drafter_slab_capacity(window: int, chunk_size: int) -> int:
    """Whole chunks holding the window behind any chunk end, plus the chunk being written."""
    return (-(-window // chunk_size) + 1) * chunk_size


def allocate_drafter_slabs(mesh_device, config: DsparkConfig, *, num_users, chunk_size, sp_axis=0) -> GptOssKVCache:
    """Circular K/V slabs of every user's drafter layers, shaped as a bounded cache's sliding slabs."""
    n = config.num_hidden_layers
    capacity = drafter_slab_capacity(config.sliding_window, chunk_size)
    kv = allocate_kv_cache(
        mesh_device,
        num_layers=n,
        max_seq_len=capacity,
        sp_axis=sp_axis,
        num_users=num_users,
        head_dim=config.head_dim,
        bank_aligned=True,
    )
    return GptOssKVCache(
        k=None,
        v=None,
        num_users=num_users,
        num_layers=n,
        max_seq_len=capacity,
        sp=kv.sp,
        k_sliding=kv.k,
        v_sliding=kv.v,
        sliding_capacity=capacity,
        layer_map=[(True, layer, n) for layer in range(n)],
        bounded_sliding=True,
    )


class ErgoDrafterPrefill:
    def __init__(self, mesh_device, config: DsparkConfig, target_config, ccl_manager, mesh_config, state, cache_path):
        assert (config.hidden_size, config.head_dim, config.rope_theta) == (
            target_config.hidden_size,
            target_config.head_dim,
            target_config.rope_theta,
        ), "the drafter shares the target's hidden size, head_dim and RoPE tables"
        assert config.num_key_value_heads == mesh_config.tp, "one drafter kv head per TP column"
        self.config = config
        self.ccl = ccl_manager
        self.mesh_config = mesh_config
        host = drafter_weights(state, config) if state else {}

        def weight(name, mapper):
            return ttnn.as_tensor(
                host.get(name),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
                cache_file_name=get_cache_file_name(cache_path, name),
            )

        rows = mesh_config.row_parallel(mesh_device)
        columns = mesh_config.column_parallel(mesh_device)
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)
        self.fc = {layer: weight(f"fc_{layer}", rows) for layer in config.target_layer_ids}
        self.hidden_norm = weight("hidden_norm", replicate)
        layers = range(config.num_hidden_layers)
        self.k_proj = [weight(f"k_proj_{layer}", columns) for layer in layers]
        self.v_proj = [weight(f"v_proj_{layer}", columns) for layer in layers]
        self.k_norm = [weight(f"k_norm_{layer}", replicate) for layer in layers]
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def tap(self, layer_id: int, x: ttnn.Tensor, total):
        """Fold target layer ``layer_id``'s TP-sharded output ``x`` into the chunk's fp32 partial fc sum ``total``
        (consumed); the new partial sum, full width on every chip."""
        part = ttnn.linear(x, self.fc[layer_id], dtype=ttnn.float32, compute_kernel_config=self.compute)
        if total is None:
            return part
        summed = ttnn.add(total, part, dtype=ttnn.float32)
        total.deallocate(True)
        part.deallocate(True)
        return summed

    def write(self, total, slabs: GptOssKVCache, rope_mats, transformation_mat, metadata: ChunkMetadata) -> None:
        """The chunk's drafter K/V from its partial fc sum ``total`` (consumed), written into ``slabs`` at its
        positions."""
        c = self.config
        axis = self.mesh_config.sp_axis
        part = ttnn.typecast(total, ttnn.bfloat16)
        total.deallocate(True)
        summed = self.mesh_config.allreduce(part, self.ccl, axis=self.mesh_config.tp_axis)
        h = ttnn.rms_norm(summed, weight=self.hidden_norm, epsilon=c.rms_norm_eps, compute_kernel_config=self.compute)
        summed.deallocate(True)
        for layer in range(c.num_hidden_layers):
            k = ttnn.linear(h, self.k_proj[layer], dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
            normed = ttnn.rms_norm(
                k, weight=self.k_norm[layer], epsilon=c.rms_norm_eps, compute_kernel_config=self.compute
            )
            k.deallocate(True)
            k = apply_rope(
                normed, rope_mats, transformation_mat, kv_actual_global=metadata.actual_start, cluster_axis=axis
            )
            normed.deallocate(True)
            v = ttnn.linear(h, self.v_proj[layer], dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
            for cache, value in ((slabs.k_sliding, k), (slabs.v_sliding, v)):
                packed = ttnn.typecast(value, cache.dtype)
                value.deallocate(True)
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    cache,
                    packed,
                    slot_idx=metadata.slot_id,
                    kv_actual_global=metadata.actual_start,
                    layer_idx=layer,
                    num_layers=c.num_hidden_layers,
                    cluster_axis=axis,
                )
                packed.deallocate(True)
        h.deallocate(True)
