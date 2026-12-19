# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serving contract, "KV cache" (gates assemble): the device model's state is the served cache.

On the device model of the representative DSA layer and the GDP layer before it, with the serving max_seq:
  formats   state.formats(): key / value / index_key in the kv_dtype answer, gdp_state in the gdp_state_dtype answer,
            conv_state in the conv_state_dtype answer
  DSA       state.cache(dsa layer) key / value / index_key: DRAM, ND-sharded with shard [1, 1, 32, width], ROUND_ROBIN_1D
            over every DRAM bank (never interleaved), TILE, max_seq / sp rows per chip: each 32-token record contiguous
            in one bank, as one KV Manager table entry (one address, one size, one bank) needs
  GDP       state.cache(gdp layer) gdp_state / conv_state: in DRAM (the KV Manager reads the snapshot from DRAM), and an
            ND-sharded one distributed ROUND_ROBIN_1D over every bank, so each snapshot record sits in one bank

Metrics: kv_layout_failures.
"""

from __future__ import annotations

import pytest
from bringup_fw.core import metrics
from bringup_fw.testing.harness import device_timeout, mesh_parametrize, spec

from models.demos.nemochonk_flash_422b_a24b_preview.tests.bringup.contract import _common as C

s = spec()
G = C.Geometry(s)
DSA = s.representative_layer("dsa_moe")
GDP = DSA - 1  # every DSA layer follows a GDP layer (hybrid_layer_pattern)
LAYERS = [GDP, DSA]


def check_nd_records(fails, what: str, t, shard, banks: int) -> None:
    import ttnn

    mc = t.memory_config()
    nd = mc.nd_shard_spec
    if mc.memory_layout != ttnn.TensorMemoryLayout.ND_SHARDED or nd is None:
        fails.append(
            f"{what}: memory layout {mc.memory_layout}, want ND_SHARDED (a DRAM-interleaved cache spreads a 32-token "
            "record over every bank, and one table entry is one address in one bank)"
        )
        return
    if shard is not None and list(nd.shard_shape) != shard:
        fails.append(f"{what}: shard {list(nd.shard_shape)}, want {shard}")
    if nd.shard_distribution_strategy != ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D:
        fails.append(f"{what}: distribution {nd.shard_distribution_strategy}, want ROUND_ROBIN_1D")
    if nd.grid.num_cores() != banks:
        fails.append(f"{what}: shard grid of {nd.grid.num_cores()} banks, want all {banks} DRAM banks")


@mesh_parametrize
@device_timeout(s)
def test_kv_cache_layout(mesh_device):
    if mesh_device is None:
        pytest.skip("CPU proof mode: no mesh, nothing on the device to check")
    import ttnn

    assert GDP in G.gdp and DSA in G.dsa, (GDP, DSA, G.gdp, G.dsa)
    model = C.device_model(s, mesh_device, LAYERS)
    state = model.new_state(G.max_seq)
    for name in ("formats", "cache", "to_torch"):
        if not callable(getattr(state, name, None)):
            C.not_built(f"state.{name}()")
    fails = []

    fmts = state.formats()
    want = {n: C.ttnn_dtype(C.answer_or(s, f"{n}_dtype", C.answer(s, "kv_dtype"))) for n in C.KV_NAMES}
    want["gdp_state"] = C.ttnn_dtype(C.answer(s, "gdp_state_dtype"))
    want["conv_state"] = C.ttnn_dtype(C.answer(s, "conv_state_dtype"))
    for name, dt in want.items():
        if fmts.get(name) != dt:
            fails.append(f"state.formats()[{name!r}] = {fmts.get(name)}, the answer is {dt}")

    banks = mesh_device.dram_grid_size().x
    cache = state.cache(DSA)
    for name in C.KV_NAMES:
        t = cache.get(name)
        what = f"layer {DSA} {name}"
        if t is None:
            fails.append(f"state.cache({DSA}) has no {name!r}")
            continue
        width = G.width[name]
        mc = t.memory_config()
        print(f"{what}: {t.dtype} {t.layout} {mc}", flush=True)
        if mc.buffer_type != ttnn.BufferType.DRAM:
            fails.append(f"{what}: buffer {mc.buffer_type}, want DRAM")
        check_nd_records(fails, what, t, [1, 1, C.RECORD, width], banks)
        if t.dtype != want[name]:
            fails.append(f"{what}: dtype {t.dtype}, want {want[name]}")
        if t.layout != ttnn.TILE_LAYOUT:
            fails.append(f"{what}: layout {t.layout}, want TILE (a record is whole 32x32 tiles)")
        shape = list(ttnn.get_device_tensors(t)[0].shape)
        if len(shape) < 2 or shape[-2] != G.rows or shape[-1] != width:
            fails.append(f"{what}: per-chip shape {shape}, want [..., {G.rows} = max_seq / sp, {width}]")

    cache = state.cache(GDP)
    for name in C.FIXED_NAMES:
        t = cache.get(name)
        what = f"layer {GDP} {name}"
        if t is None:
            fails.append(f"state.cache({GDP}) has no {name!r}")
            continue
        mc = t.memory_config()
        print(f"{what}: {t.dtype} {t.layout} {mc} per-chip {list(ttnn.get_device_tensors(t)[0].shape)}", flush=True)
        if mc.buffer_type != ttnn.BufferType.DRAM:
            fails.append(f"{what}: buffer {mc.buffer_type}, want DRAM (the KV Manager reads the snapshot from DRAM)")
        if mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED:
            check_nd_records(fails, what, t, None, banks)
        if t.dtype != want[name]:
            fails.append(f"{what}: dtype {t.dtype}, want {want[name]}")
    if hasattr(state, "free"):
        state.free()
    metrics.record("kv_layout_failures", len(fails))
    C.report("kv_layout", fails)
