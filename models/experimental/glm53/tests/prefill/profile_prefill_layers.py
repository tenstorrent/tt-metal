# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time of every op in every GLM-5.3 prefill layer, on one Wormhole Galaxy with real weights and text.

    GLM53_PROFILE_OUT=/some/dir GLM53_PREFILL_LAYERS=38 pytest models/experimental/glm53/tests/prefill/profile_prefill_layers.py -s

The second half needs GLM53_PREFILL_FIRST_LAYER=38 GLM53_PREFILL_LAYERS=40 and hidden_37_<length>.pt of
test_prefill_lengths.py in GLM53_LENGTHS_DIR. Program start and end times come from the real-time profiler. A small
marker op (cumsum, which the model does not use) opens each layer and separates its attention half from its FFN half.
Writes profile_<first layer>.pt; summarize_prefill_profile.py reads it.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_y_device_params
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from models.experimental.glm53.tests.prefill.test_prefill_lengths import (
    CACHE_LEN,
    CHUNK,
    FIRST,
    LAYERS,
    prompt,
)

GALAXY = (8, 4)
TP8 = os.environ.get("GLM53_PREFILL_TP8") == "1"  # one 8-chip column, a stage of the pipeline-parallel prefill
MESH, SP_AXIS, DIMS = ((8, 1), 1, (3, 2)) if TP8 else (GALAXY, 0, (2, 3))
LINKS = int(os.environ.get("GLM53_PREFILL_LINKS", 4 if TP8 else 2))  # dispatch between chips has cores for 2
OUT = Path(os.environ["GLM53_PROFILE_OUT"])
LENGTH = int(os.environ.get("GLM53_PROFILE_LENGTH", 65536))


@pytest.mark.timeout(0)
@pytest.mark.parametrize("mesh_device", [GALAXY], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        torus_y_device_params(
            fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE,
            worker_l1_size=WH_WORKER_L1_SIZE,
            l1_small_size=GLM53Config.L1_SMALL_SIZE,
        )
    ],
    indirect=True,
)
def test_profile_prefill_layers(mesh_device, monkeypatch):
    assert ttnn.device.IsProgramRealtimeProfilerActive()
    if TP8:
        mesh_device = mesh_device.create_submeshes(ttnn.MeshShape(*MESH))[0]
    ids = prompt(LENGTH)
    adapter = get_adapter("glm_5_3_wh")
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = CACHE_LEN
    hf_config.mla_row_attention = os.environ.get("GLM53_PREFILL_ROW_ATTENTION", "1" if TP8 else "0") == "1"
    hf_config.mla_ccl_num_links = LINKS
    params = PrefillRunParams(
        mesh_shape=MESH,
        sp_axis=SP_AXIS,
        tp_axis=1 - SP_AXIS,
        num_layers=LAYERS,
        first_layer_idx=FIRST,
        is_first_rank=FIRST == 0,
        is_last_rank=True,
        max_seq_len=CACHE_LEN,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=LINKS,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path(MESH, SP_AXIS),
        tp_shard_kv=True,
        overlap_shared_expert_with_dispatch=False,
    )
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=DIMS, mesh_shape=MESH)
    hidden_in = torch.load(Path(os.environ["GLM53_LENGTHS_DIR"]) / f"hidden_{FIRST - 1}_{LENGTH}.pt") if FIRST else None

    marker_src = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    marking, calls = False, None

    def mark():
        if marking:
            ttnn.deallocate(ttnn.cumsum(marker_src, dim=2))

    def marked(name):
        inner = getattr(TtPrefillBlock, name)

        def half(self, *args, **kwargs):
            mark()
            if calls is not None:
                calls.append((self.mla.layer_idx, name))
            return inner(self, *args, **kwargs)

        monkeypatch.setattr(TtPrefillBlock, name, half)

    marked("_attention_half")
    marked("_ffn_half")

    names, records, dropped = {}, [], 0

    def on_batch(batch):
        nonlocal dropped
        dropped += batch.dropped
        for r in batch.records:
            if r.runtime_id not in names:
                names[r.runtime_id] = tuple(r.kernel_sources)
            records.append((r.chip_id, r.runtime_id, r.start_timestamp, r.end_timestamp, r.frequency))

    def chunks():
        for start in range(0, LENGTH, CHUNK):
            end = min(start + CHUNK, LENGTH)
            x = runtime.make_chunk_input(ids[start:end] + [0] * (start + CHUNK - end))
            if FIRST:
                rows = torch.zeros(CHUNK, hidden_in.shape[-1], dtype=torch.bfloat16)
                rows[: end - start] = hidden_in[start:end]
                host = ttnn.from_torch(
                    rows[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                )
                ttnn.copy_host_to_device_tensor(host, x)
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            runtime.prefill_chunk(x, caches, slot_id=0, actual_start=start, actual_end=end)
            ttnn.synchronize_device(mesh_device)
            yield start, (time.perf_counter() - t0) * 1000

    list(chunks())  # compiles
    plain = [ms for _, ms in chunks()]
    marking = True
    list(chunks())  # compiles the markers
    # one chunk's python calls, to name the programs by
    calls, inner_call = [], ttnn.decorators.FastOperation.__call__

    def logged(self, *args, **kwargs):
        calls.append(self.python_fully_qualified_name)
        return inner_call(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(ttnn.decorators.FastOperation, "__call__", logged)
        next(chunks())
    python_calls, calls = calls, None

    out, profiled = [], []
    handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(on_batch)
    for start, ms in chunks():
        n = -1
        while n != len(records):  # drain
            n = len(records)
            time.sleep(1)
        profiled.append(ms)
        out.append({"start": start, "records": torch.tensor(records, dtype=torch.float64), "names": dict(names)})
        records.clear()
        names.clear()
    ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    logger.info(f"PLAIN    {sum(plain):.0f} ms {[round(t) for t in plain]}")
    logger.info(f"PROFILED {sum(profiled):.0f} ms {[round(t) for t in profiled]}, dropped {dropped}")
    logger.info(f"RECORDS {[len(o['records']) for o in out]}")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "first": FIRST,
            "layers": LAYERS,
            "chunks": out,
            "plain_ms": plain,
            "profiled_ms": profiled,
            "dropped": dropped,
            "python_calls": python_calls,
        },
        OUT / f"profile_{FIRST:02d}.pt",
    )
