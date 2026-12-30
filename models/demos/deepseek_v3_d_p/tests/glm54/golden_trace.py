# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a prefill stack's outputs and caches sit in its vLLM golden trace.

A trace numbers its streams by position in the execution order. Without a loop that is the layer index. GLM-5.4 runs
layers 26..53 twice, so its positions are 0..53 (prelude and loop pass 1), 54..81 (loop pass 2) and 82..105 (coda,
layers 54..77). ``decoder_output_layer_<p>`` is taken before any damp gate; a gate's output is the next position's
``decoder_input_layer_<p + 1>``.
"""

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import LoopStep, loop_count, loop_schedule
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, MlaKvCacheGeometry
from models.demos.deepseek_v3_d_p.utils.test_utils import (
    cache_half_pccs,
    gather_cache_natural,
    interleave_pe,
    read_sharded_rows,
    tp_stripe_major_cache,
)


def _steps(config, num_layers: int) -> list[LoopStep]:
    if loop_count(config) and num_layers > config.loop_first_layer:
        return loop_schedule(num_layers, config.loop_first_layer, config.loop_last_layer, loop_count(config))
    return [LoopStep("layer", 0, i) for i in range(num_layers)]


def _layer_positions(config, num_layers: int) -> list[tuple[int, int]]:
    """(layer, loop pass) per trace position."""
    return [(s.layer, s.loop_pass) for s in _steps(config, num_layers) if s.kind == "layer"]


def snapshot_streams(config, num_layers: int) -> dict[str, str]:
    """The transformer's intermediate name -> golden decoder_io stream, in execution order, for every step but the
    last layer, which runs kv-only and returns no output."""
    streams, position = {}, 0
    for step in _steps(config, num_layers)[:-1]:
        if step.kind == "gate":
            streams[f"gate{step.loop_pass}"] = f"decoder_input_layer_{position}"
            continue
        name = f"layer_{step.layer}" + (f".pass{step.loop_pass}" if step.loop_pass > 1 else "")
        streams[name] = f"decoder_output_layer_{position}"
        position += 1
    return streams


def cache_positions(config, num_layers: int) -> list[int]:
    """Trace position of the KV each layer's KVPE and indexer cache slots hold: the layer's first pass."""
    first = {}
    for position, (layer, _) in enumerate(_layer_positions(config, num_layers)):
        first.setdefault(layer, position)
    return [first[layer] for layer in range(num_layers)]


def pass2_positions(config, num_layers: int) -> list[int]:
    """Trace position of each loop layer's second pass, in layer order; empty for a stack without one."""
    return [p for p, (_, loop_pass) in enumerate(_layer_positions(config, num_layers)) if loop_pass == 2]


# --- loop pass 2's KV: the last `window` positions of each loop layer, one layer per chip (SlidingWindowCache) ---


def _window_kv(transformer, config) -> tuple[MlaKvCache, int, int]:
    """(the saved window as a cache, chips, rows per chip) of a one-slot transformer on SP axis 0."""
    window = transformer.sliding_window_cache
    layout = window.layout
    assert layout.slots == 1 and layout.saved_rows == layout.window and window.sp_axis == 0, layout
    mla = transformer.layers[config.loop_first_layer].mla
    cache = MlaKvCache(mla.sparse_kv_cache_format, window.saved_kv, MlaKvCacheGeometry.from_config(config))
    return cache, layout.chips, layout.window


def _golden_window(trace_dir, position: int, start: int, end: int) -> torch.Tensor:
    key = f"kv_post_transform_layer_{position}"
    return read_sharded_rows(trace_dir / "kv_cache" / f"layer_{position}", key, start, end)


def seed_window_kv(transformer, config, trace_dir, positions: list[int], end: int, write_cache) -> None:
    """Give loop pass 2 the golden history a chunk starting at ``end`` attends. ``write_cache`` is the caller's host
    [latent || RoPE] -> device cache writer."""
    cache, chips, window = _window_kv(transformer, config)
    mesh, lora = cache.storage.device(), config.kv_lora_rank
    ring_rows = torch.arange(end - window, end) % window
    rows = torch.zeros(chips, window, cache.geometry.logical_width, dtype=torch.bfloat16)
    for layer, position in enumerate(positions):
        kv = _golden_window(trace_dir, position, end - window, end)
        kv[:, lora:] = interleave_pe(kv[:, lora:])
        owner, base = transformer.sliding_window_cache.layout.entry(0, layer)
        rows[owner, base + ring_rows] = kv.to(torch.bfloat16)
    sp, tp = tuple(mesh.shape)
    host = tp_stripe_major_cache(rows.flatten(0, 1), sp, tp).unsqueeze(0)
    topology = cache.storage.tensor_topology()
    write_cache(cache, host, mesh, ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(2, 1)))
    cache.storage.update_tensor_topology(topology)  # the copy replaces it with the host mapper's
    ttnn.synchronize_device(mesh)


def window_kv_pccs(transformer, config, trace_dir, positions: list[int], end: int) -> dict[int, float]:
    """PCC of each loop layer's saved pass-2 KV (positions [end - window, end)) with the golden, by trace position."""
    cache, chips, window = _window_kv(transformer, config)
    rows, stripes = gather_cache_natural(cache, cache.storage.device(), tp_shard_kv=True)
    assert stripes == chips, (stripes, chips)
    rows = rows[0].reshape(chips, window, -1)
    ring_rows = torch.arange(end - window, end) % window
    pccs = {}
    for layer, position in enumerate(positions):
        owner, base = transformer.sliding_window_cache.layout.entry(0, layer)
        golden = _golden_window(trace_dir, position, end - window, end)
        nope, pe = cache_half_pccs(golden, rows[owner, base + ring_rows], config.kv_lora_rank, pe_interleave=True)
        pccs[position] = min(nope, pe)
        logger.info(f"  loop pass 2 KV, position {position} PCC: nope={nope:.6f} pe(interleaved)={pe:.6f}")
    return pccs
