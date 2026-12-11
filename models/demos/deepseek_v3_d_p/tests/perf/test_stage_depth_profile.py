# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-program device time of one production prefill stage at chunk 0 and deep in a 1M request (5nmd.3.8).

Investigation tooling for tt_metal_tracker-5nmd.3.8 (same-host op profile, Mistral Large 4 vs GLM-5.3); its consumers
are the gap attributions 5nmd.3.4 (fixed per-layer cost) and 5nmd.3.9 (growth with context). It lives on the
investigation branch, not in production code.

What runs: the stage the prefill runner would build, through the same code path: ``prefill_runner`` is imported with
the model's 4x4 manifest environment and the stage is built with ``ADAPTER.build_runtime`` / ``allocate_kv_cache``
from the runner's own module settings (``PrefillRunParams`` as ``prefill_runner.main`` fills it: KV format, window
1,064,960, links, gate mode, TP-sharded KV, traced), except: one user slot, a layer range of our choosing, no D2D
sockets and no D2H layer-ack service. One 4x4 tray half, one process.

Layers (consecutive, so no boundary tails are needed): ML4 [35, 40) = 35 NoPE own indexer (KV source), 36 RoPE full
indexer, 37-38 RoPE shared indexer, 39 NoPE KV consumer of 35 with its own indexer. GLM-5.3 [38, 42) = 38 full
indexer, 39-41 shared indexer.

Inputs: the golden hidden states entering the stage's first layer, cycled over chunks: ML4 rows [0, 7680) of the
8193-token vLLM trace, GLM-5.3 rows of positions [1039360, 1044480) of its 1M trace.

Sequence: compile + capture, then replay every chunk position 0..407 of the 1M CI request in order, so every KV and
indexer-key row is written by the model itself (an all-zero prefix makes top-k ties and slows sparse attention:
ao3i.2.8). The probe chunks (the launcher's @2k / @252k / @510k / @1020k probes) replay ``REPEATS`` times, each inside
a realtime-profiler window; the other replays are not profiled. Each window's raw per-chip program records are written
to ``$STAGE_PROFILE_OUT`` with the run's provenance; ``analyze_stage_depth_profile.py`` attributes them.
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

_REPO = Path(__file__).resolve().parents[5]
_MANIFESTS = _REPO / "models/demos/deepseek_v3_d_p/tt/runners/manifests"
MODELS = {
    # model key: (manifest, weight-cache root, first layer, layer count)
    "ml4": (
        "mistral_large_4_4x4.json",
        "/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/prefill",
        35,
        5,
    ),
    "glm53": (
        "glm53_4x4.json",
        "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/GLM-5.3-Cache-prefill",
        38,
        4,
    ),
}
GLM_TRACE = Path("/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120")
REQUEST_CHUNKS = 408  # the 1M CI request: 408 x 2560 = 1,044,480 tokens
PROBE_CHUNKS = (0, 100, 203, 407)  # the launcher's @2k, @252k, @510k, @1020k probes
REPEATS = 2
RECORD_SETTLE_SECONDS = 0.5
RECORD_TIMEOUT_SECONDS = 30.0
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def _stamp(msg: str) -> None:
    logger.info(f"[stage-depth-profile {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}")


def _provenance() -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True, text=True).stdout.strip()

    diff = git("diff", "HEAD")
    return {
        "rev": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "diff_sha1": subprocess.run(["sha1sum"], input=diff, capture_output=True, text=True).stdout.split()[0],
        "host": socket.gethostname(),
        "visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
        "mesh_graph_desc": os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
    }


def _stage_inputs(model: str, first: int, chunk: int) -> list[torch.Tensor]:
    """The golden hidden rows entering layer ``first``, one [chunk, hidden] tensor per available whole chunk."""
    if model == "ml4":
        from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_dense_lm_head import _trace

        rows = _trace().get_decoder_input(first, rows=slice(0, 3 * chunk)).float()
    else:
        from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

        key = f"decoder_output_layer_{first - 1}"
        rows = read_sharded_rows(GLM_TRACE / "decoder_io" / key, key, 0, 2 * chunk).float()
    return [rows[c * chunk : (c + 1) * chunk] for c in range(rows.shape[0] // chunk)]


class _Window:
    """One realtime-profiler window: every record delivered while it is open, raw, with the dropped count."""

    def __init__(self):
        self.records = []
        self.dropped = 0

    def __call__(self, batch):
        self.dropped += int(batch.dropped)
        for r in batch.records:
            self.records.append(
                {
                    "runtime_id": int(r.runtime_id),
                    "chip_id": int(r.chip_id),
                    "start": int(r.start_timestamp),
                    "end": int(r.end_timestamp),
                    "frequency": float(r.frequency),
                    "kernel_sources": [str(s) for s in r.kernel_sources],
                }
            )

    def run(self, mesh_device, fn) -> float:
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(self)
        try:
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(mesh_device)
            wall = time.perf_counter() - t0
            last, changed = len(self.records), time.monotonic()
            deadline = time.monotonic() + RECORD_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                time.sleep(0.05)
                if len(self.records) != last:
                    last, changed = len(self.records), time.monotonic()
                elif last and time.monotonic() - changed >= RECORD_SETTLE_SECONDS:
                    break
        finally:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        return wall


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.timeout(1500)
def test_stage_depth_profile(model, monkeypatch):
    out_root = os.environ.get("STAGE_PROFILE_OUT")
    if not out_root:
        pytest.skip("set STAGE_PROFILE_OUT to the directory for the raw profiler records")
    manifest, cache_root, first, num_layers = MODELS[model]
    from models.demos.deepseek_v3_d_p.tests.test_prefill_chunk_traced_vs_eager import _packed_metadata_msg
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import get_tdp_limit_max

    # Before the manifest environment: the ML4 trace reader's imports read the pipeline split of other models.
    chunk = int(json.loads((_MANIFESTS / manifest).read_text())["env"]["PREFILL_CHUNK_SIZE"])
    inputs = _stage_inputs(model, first, chunk)
    for key, value in json.loads((_MANIFESTS / manifest).read_text())["env"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PREFILL_NUM_USERS", "1")
    monkeypatch.setenv("PREFILL_TTNN_CACHE", cache_root)
    # The runner's module settings are read at import: one model per process.
    R = importlib.import_module("models.demos.common.prefill.runners.prefill_runner")
    assert R.ADAPTER.name == os.environ["PREFILL_MODEL"], f"runner imported for {R.ADAPTER.name}; run one model per job"
    from models.demos.common.prefill.adapter import PrefillRunParams
    from models.demos.common.prefill.runners.runner_utils import open_mesh_device

    if model == "ml4":
        from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4

        # check_binding admits only a two-stage Galaxy's first and last stage; this stage is a middle one.
        monkeypatch.setattr(mistral_large_4, "is_galaxy_stage", lambda first, count, model_layers: True)

    out_dir = Path(out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert chunk == R.CHUNK_SIZE and R.MAX_SEQ_LEN >= REQUEST_CHUNKS * chunk and R.USE_TRACE
    meta = {
        "model": model,
        "layers": [first, first + num_layers],
        "manifest": manifest,
        "weight_cache": cache_root,
        "chunk": chunk,
        "max_seq_len": R.MAX_SEQ_LEN,
        "probe_chunks": PROBE_CHUNKS,
        "repeats": REPEATS,
        "input_chunks": len(inputs),
        # tt-smi reads the board: only inside the device job, never on the mock cluster.
        "tdp_limit_max": None if MOCK else get_tdp_limit_max(),
        **_provenance(),
    }
    _stamp(f"start {meta}")

    mesh_device = open_mesh_device(
        R.GLOBAL_MESH_SHAPE,
        R._FABRIC_PAYLOAD_SIZE,
        l1_small_size=R._L1_SMALL_SIZE,
        trace_region_size=R._TRACE_REGION_SIZE,
        sp_axis=R.SP_AXIS,
    )
    runtime = None
    try:
        # The realtime profiler is off on a mock cluster: a mock run checks the build and capture only.
        assert MOCK or ttnn.device.IsProgramRealtimeProfilerActive(), "the realtime profiler is not active"
        hf_config = R.ADAPTER.load_hf_config()
        hf_config.max_seq_len = R.MAX_SEQ_LEN
        params = PrefillRunParams(
            mesh_shape=R.GLOBAL_MESH_SHAPE,
            num_layers=num_layers,
            first_layer_idx=first,
            is_first_rank=False,
            is_last_rank=False,
            max_seq_len=R.MAX_SEQ_LEN,
            chunk_size=chunk,
            num_users=1,
            capacity_factor=R.CAPACITY_FACTOR,
            num_links=2,
            gate_mode_name=R._gate_mode_name,
            kv_only_last_layer=False,
            forward_chunks=1,
            weight_cache_path=R.ADAPTER.weight_cache_path(R.GLOBAL_MESH_SHAPE, sp_axis=R.SP_AXIS),
            tp_shard_kv=R.TP_SHARD_KV,
            sp_axis=R.SP_AXIS,
            tp_axis=R.TP_AXIS,
            sparse_kv_cache_format=R._sparse_kv_cache_format(),
            use_trace=True,
            overlap_shared_expert_with_dispatch=os.environ.get("PREFILL_OVERLAP_SHARED_EXPERT", "1") == "1",
        )
        meta["params"] = {k: str(v) for k, v in vars(params).items()}
        t0 = time.perf_counter()
        runtime = R.ADAPTER.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
        kv_caches = R.ADAPTER.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
        _stamp(
            f"built in {time.perf_counter() - t0:.1f}s; tails in {runtime.inbound_tails} out {runtime.outbound_tails}"
        )
        assert not runtime.inbound_tails, f"stage needs inbound tails {runtime.inbound_tails}"
        mesh_device.enable_program_cache()
        t0 = time.perf_counter()
        runtime.compile(kv_caches)
        runtime.capture_trace(kv_caches)
        _stamp(f"compiled and captured in {time.perf_counter() - t0:.1f}s")
        if MOCK:
            pytest.skip("mock cluster: built and captured; nothing to profile")

        def to_mesh(rows: torch.Tensor) -> ttnn.Tensor:
            """Host rows [chunk, hidden] as the stage's input activation: rows over SP, hidden over TP, bf16 tiles."""
            dims = [None, None]
            dims[R.SP_AXIS], dims[R.TP_AXIS] = -2, -1
            return ttnn.from_torch(
                rows.to(torch.bfloat16).reshape(1, 1, *rows.shape),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
            )

        def replay(c: int):
            start, end = c * chunk, (c + 1) * chunk
            msg = _packed_metadata_msg(mesh_device, 0, start, end)
            runtime.prefill_chunk(
                to_mesh(inputs[c % len(inputs)]),
                kv_caches,
                slot_id=0,
                actual_start=start,
                actual_end=end,
                request_id=c,
                metadata_msg=msg,
            )
            ttnn.deallocate(msg)

        probes = []
        t_fill = time.perf_counter()
        for c in range(REQUEST_CHUNKS):
            if c not in PROBE_CHUNKS:
                replay(c)
                if c % 50 == 0:
                    ttnn.synchronize_device(mesh_device)
                    _stamp(f"chunk {c} replayed ({time.perf_counter() - t_fill:.1f}s since chunk 0)")
                continue
            ttnn.synchronize_device(mesh_device)
            for rep in range(REPEATS):
                window = _Window()
                wall = window.run(mesh_device, lambda: replay(c))
                path = out_dir / f"{model}-L{first}-{first + num_layers - 1}-c{c:03d}-r{rep}.json"
                path.write_text(
                    json.dumps(
                        {
                            "chunk": c,
                            "repeat": rep,
                            "wall_s": wall,
                            "dropped": window.dropped,
                            "records": window.records,
                        }
                    )
                )
                probes.append(
                    {
                        "chunk": c,
                        "repeat": rep,
                        "wall_s": wall,
                        "records": len(window.records),
                        "dropped": window.dropped,
                        "file": path.name,
                    }
                )
                _stamp(
                    f"probe chunk {c} rep {rep}: wall {wall * 1e3:.2f} ms, {len(window.records)} records, "
                    f"{window.dropped} dropped -> {path}"
                )
        meta["probes"] = probes
        meta["fill_s"] = time.perf_counter() - t_fill
    finally:
        (out_dir / f"{model}-meta.json").write_text(json.dumps(meta, indent=1, default=str))
        if runtime is not None:
            runtime.release_trace()
        ttnn.close_mesh_device(mesh_device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    _stamp("done")
    assert all(p["records"] and not p["dropped"] for p in probes), f"incomplete probe windows: {probes}"
