# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Moves a prompt's caches from the prefill (``deepseek_v3_d_p``) to the decode (``tt/decode``), through host files.

One file per layer, ``layer_NN.pt``, in decode's conventions and token order:

* ``kv`` [T, 576] bf16: the latent, then the RoPE columns with each interleaved pair rotated in place;
* ``index_keys`` [T, 128] bf16, for a layer with its own indexer: RoPE in place, not Hadamard-rotated (the prefill's
  device cache is rotated; ``rotate_index_keys`` is its own inverse).

``tools/make_prefill_reference.py`` writes the same two tensors, so its directories load here too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

import ttnn


def layer_file(directory: Path, layer: int) -> Path:
    return Path(directory) / f"layer_{layer:02d}.pt"


def token_order(cache: ttnn.Tensor, mesh_device, chunk: int, tokens: int) -> torch.Tensor:
    """The first ``tokens`` rows of every slot of a striped, block-cyclic prefill cache: [slots, tokens, width]."""
    from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

    flat = striped_cache_to_host(cache, mesh_device, 0)
    order = blockcyclic_positions(mesh_device.get_num_devices(), chunk, flat.shape[1])
    return flat[:, torch.argsort(order)[:tokens]]


def read_prefill_caches(caches, mesh_device, hf_config, layers: range, chunk: int, tokens: int) -> dict[int, dict]:
    """``layers``' rows 0 .. tokens - 1 (one user) from a prefill runtime's caches, in decode's conventions."""
    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import rotate_index_keys

    kv = token_order(caches.kvpe.storage, mesh_device, chunk, tokens)
    keys = token_order(caches.index, mesh_device, chunk, tokens)
    kinds = GLM53Config.indexer_types()
    out, slot = {}, 0
    for i, layer in enumerate(layers):
        out[layer] = {"kv": kv[i].to(torch.bfloat16)}
        if kinds[layer] == "full":
            out[layer]["index_keys"] = rotate_index_keys(hf_config, keys[slot].float()).to(torch.bfloat16)
            slot += 1
    return out


def save(rows: dict[int, dict], directory: Path) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    for layer, tensors in rows.items():
        # clone: a slice would drag its whole parent tensor into the file
        torch.save({k: v.clone() for k, v in tensors.items()}, layer_file(directory, layer))


def _overwrite(ctx, device_tensor: ttnn.Tensor, x: torch.Tensor) -> None:
    host = ttnn.from_torch(
        x.contiguous(), dtype=device_tensor.dtype, layout=device_tensor.layout, mesh_mapper=ctx.replicate()
    )
    ttnn.copy_host_to_device_tensor(host, device_tensor)


def write_kv(attn, rows: torch.Tensor) -> None:
    """Rows 0 .. T - 1 of a ``GLM53MLADecode``'s latent cache, in place: a captured trace keeps its address."""
    full = torch.zeros(tuple(attn.kv_cache.shape), dtype=torch.bfloat16)
    full[0, 0, : rows.shape[0]] = rows
    _overwrite(attn.ctx, attn.kv_cache, full)


def write_index_keys(state, keys: torch.Tensor) -> None:
    """Rows 0 .. T - 1 of an ``IndexerState``'s key cache (a layer's own, or a stage's mirror), in place."""
    blocks, _, block, width = state.key_cache.shape
    full = torch.zeros(blocks * block, width, dtype=torch.bfloat16)
    full[: keys.shape[0]] = keys
    _overwrite(state.ctx, state.key_cache, full.reshape(blocks, 1, block, width))


def commit_prefill(decoder, load: Callable[[int], dict], tokens: int) -> None:
    """Puts the first ``tokens`` rows of every layer on this rank's stages, then continues from position ``tokens``.

    ``load(layer)`` returns that layer's tensors. ``decoder.prefill`` must be given at least the prompt's last token
    afterwards, so commit T - 1 rows of a T-token prompt. Every rank of a multi-host decoder calls this. The MTP head
    has caches of its own, which this does not fill: its drafts stay poor (never wrong) until they are.
    """
    decoder.restart(0)
    for trace in decoder.stages.values():
        stage = trace.stage
        if stage.mirror is not None:
            source = stage.cfg.indexer_source(stage.layer_ids[0])
            write_index_keys(stage.mirror, load(source)["index_keys"][:tokens])
        for layer_id, layer in zip(stage.layer_ids, stage.layers):
            rows = load(layer_id)
            write_kv(layer.attn, rows["kv"][:tokens])
            if stage.cfg.owns_indexer(layer_id):
                write_index_keys(layer.attn.idx_state, rows["index_keys"][:tokens])
    decoder.restart(tokens)
