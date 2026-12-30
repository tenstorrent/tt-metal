# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Ergo-dspark drafter window K/V prefill computes, on a 4x8 galaxy, against the CPU reference from the checkpoint.

Feeds the 218-token reference trace's target taps (decoder outputs of layers 1/16/31/46/61) straight into
``ErgoDrafterPrefill`` as the TP-sharded residual stream, without the target layers: the taps fill the last 218
positions of a two-chunk group ending at 102,400 (zero rows before them give zero K/V). As the grouped forward does,
both chunks keep their own fc sum through the five taps and are written after the last one, each with its own chunk
metadata; the window rings are then exported at the group's end, as the runtime does before acking the drafter
layers. The rings' rows for those 218 positions are graded per drafter layer, K and V, against
``test_drafter_kv_reference``'s float64 reference, at the floor its bfp8 emulation of the device's rounding sets.

``run_drafter_window`` takes the mesh and returns the rings, so a mock-cluster launch can compile and run the same
programs without reading results.
"""

from dataclasses import replace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    DEVICE_PARAMS,
    DSPARK_DIR,
    MESH_SHAPE,
    MODEL_DIR,
    TRACE_DIR,
    Prefill,
)
from models.demos.ergo_d_p.tests.common import num_tokens, trace_streams
from models.demos.ergo_d_p.tests.unit.test_drafter_kv_reference import BFP8_PCC, LATE_END, compare
from models.demos.ergo_d_p.tests.unit.test_drafter_kv_reference import reference_kv
from models.demos.ergo_d_p.tt.config import DsparkConfig, ErgoConfig
from models.demos.ergo_d_p.tt.drafter import (
    ErgoDrafterPrefill,
    allocate_drafter_slabs,
    drafter_cache_name,
    dspark_tensors,
)
from models.demos.ergo_d_p.tt.kv_migration import allocate_window_rings, export_window_rings
from models.demos.ergo_d_p.tt.model import weight_cache_dir
from models.demos.gpt_oss_d_p.tt.config import MeshConfig
from models.demos.gpt_oss_d_p.tt.rope import build_transformation_mat

GROUP = 2


def read_rings(prefill: Prefill, rings, layers: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Slot 0's K and V rings as ``[layers, kv_heads, window, head_dim]``: SP row r holds ring rows r * window / SP on."""
    out = []
    for ring in (rings.k, rings.v):
        shards = ttnn.get_device_tensors(ring)
        heads = [
            torch.cat(
                [
                    ttnn.to_torch(shards[r * prefill.cols + c])[0, 0].reshape(layers, rings.window // prefill.rows, -1)
                    for r in range(prefill.rows)
                ],
                dim=1,
            )
            for c in range(prefill.cols)
        ]
        out.append(torch.stack(heads, dim=1).float())
    return out[0], out[1]


def run_drafter_window(mesh_device, config: ErgoConfig, state: dict, taps: list[torch.Tensor]):
    """Two chunks ending at ``LATE_END`` with ``taps`` in the last rows, through the drafter as a group; returns the
    prefill state and the exported rings."""
    drafter = config.drafter
    prefill = Prefill(mesh_device, config, LATE_END, cache_layers=1, moe_chunks=GROUP)
    chunk = prefill.chunk_size
    mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
    cache = weight_cache_dir(CACHE_ROOT, config, tuple(mesh_device.shape), ttnn.bfloat4_b) / drafter_cache_name(drafter)
    model = ErgoDrafterPrefill(mesh_device, drafter, config, prefill.ccl, mesh_config, state, cache)
    slabs = allocate_drafter_slabs(mesh_device, drafter, num_users=1, chunk_size=chunk)
    rings = allocate_window_rings(mesh_device, slabs, drafter.sliding_window)
    starts = [LATE_END - (GROUP - k) * chunk for k in range(GROUP)]
    prefill.write_group(None, [(start, start + chunk) for start in starts])
    totals = [None] * GROUP
    for layer, tap in zip(drafter.target_layer_ids, taps):
        for k in range(GROUP):
            rows = torch.zeros(chunk, tap.shape[-1])
            if k == GROUP - 1:
                rows[-tap.shape[0] :] = tap
            x = prefill.shard_rows(rows, 0, tp_sharded=True)
            totals[k] = model.tap(layer, x, totals[k])
            x.deallocate(True)
    transformation_mat = build_transformation_mat(mesh_device)
    for total, metadata in zip(totals, prefill.group_metadata, strict=True):
        model.write(total, slabs, prefill.rope, transformation_mat, metadata)
    export_window_rings(mesh_device, slabs, rings, prefill.ccl, slot=0, end=LATE_END, chunk_size=chunk)
    ttnn.synchronize_device(mesh_device)
    return prefill, rings


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(1800)
def test_drafter_window(mesh_device, device_params):
    config = replace(ErgoConfig.from_model_dir(MODEL_DIR), drafter=DsparkConfig.from_model_dir(DSPARK_DIR))
    drafter = config.drafter
    state = dspark_tensors(drafter)
    names = [f"decoder_output_layer_{layer}" for layer in drafter.target_layer_ids]
    streams = trace_streams(TRACE_DIR, names)
    taps = [streams[name].float() for name in names]
    prefill, rings = run_drafter_window(mesh_device, config, state, taps)
    k, v = read_rings(prefill, rings, drafter.num_hidden_layers)
    n = num_tokens(TRACE_DIR)
    positions = torch.arange(LATE_END - n, LATE_END)
    reference = reference_kv(state, drafter, torch.cat(taps, dim=-1), positions)
    rows = positions % drafter.sliding_window
    for layer, (ref_k, ref_v) in enumerate(reference):
        for name, ref, ring in (("K", ref_k, k), ("V", ref_v, v)):
            out = ring[layer][:, rows].transpose(0, 1)
            value, max_abs = compare(ref, out)
            logger.info(f"[ergo-pf] drafter layer {layer} {name} pcc={value:.6f} max_abs={max_abs:.4g}")
            assert value >= BFP8_PCC, (layer, name, value)
