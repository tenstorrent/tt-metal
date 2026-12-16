# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill overheads: wall vs device time of ONE chunk at a given context, one [8,1] SP8 stage.

The stage holds layers 0 .. PROFILE_LAYERS-1 (default 5: L0-L3 dense + L4 MoE) as a first + last rank, so the MoE
sees real activations. Steps:
  1. TtM4PrefillRuntime.compile() (every prefix bucket of PROFILE_MAX_SEQ), then a layer-completion sink like serving
     (the runtime syncs the mesh per layer for the ack, PERF_GAPS P7).
  2. fill slot 0 with chunks 0 .. k-1, k = (PROFILE_ISL - 1) // PROFILE_CHUNK (the ISL's last chunk), synced per
     chunk; each chunk's wall is logged.
  3. the profiled chunk k:
     PROFILE_MODE=wall (default; no Tracy):
       a. PROFILE_REPEATS x eager with the ack sink (serving behaviour)      -> wall_ack_ms
       b. PROFILE_REPEATS x eager without the sink (no per-layer drain)      -> wall_noack_ms
       c. once with M4_SECTION_SYNC (sync around every zone)                 -> per-zone synced wall (host + device)
     PROFILE_MODE=tracy: once inside the `profiled_chunk` zone, no profiler reads inside it (run under
       `python -m tracy -r -p`, TT_METAL_DEVICE_PROFILER=1, M4_PROFILE_ZONES=1); roll the CSV up with
       models/demos/common/prefill/profiling/parse_zone_perf.py-style tooling (tests/perf/m4_zone_split.py).
Re-running chunk k rewrites the same KV rows, so repeats are idempotent. A JSON summary goes to PROFILE_OUT.

PROFILE_TRACE=1: the runtime runs with use_trace; after compile() it captures one trace per prefix bucket
(capture_traces) and every chunk replays its bucket's trace (no section-synced run: zones are inside the trace).
PROFILE_TRACE_REGION (bytes, default 512 MiB) sizes the trace region.

PROFILE_SKIP_PREFIX=1 skips the fill (the profiled chunk attends an unfilled slot at its real start, so every shape and
kernel is the real one; KV contents only change values). Use it for tracy: a filled 128K run records every op of
every fill chunk on every core (~45 GB of device markers) and its final profiler read failed.

PROFILE_FINAL=1: the profiled chunk ends at the ISL (actual_end = ISL, the request's final chunk) instead of a full
chunk. With PREFILL_M4_MIGRATE_POOL_STATE=1 every chunk writes the open-group window (zone "pool_window"), so final vs
full only changes k; pick ISLs with (ISL - 1) % 4 != 0 (e.g. 8195) for a non-empty window.

PROFILE_MAX_SEQ (default 163840 = 32 x 5120 = 80 x 2048; the pooled-key cache needs max_seq/4 to be whole 2048 rows) sets the prefix buckets: at 8K / 32K / 128K the last chunk
reads the same pow2 bucket as with the 1,064,960 serving max_seq (no cap effect), while compile() stays short.
"""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.reference.weights_source import load_config, load_weights
from models.demos.minimax_m4.tt import profiling
from models.demos.minimax_m4.tt.chunked import prefix_buckets, prefix_slabs
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches


class _AckSink:
    """Stands in for the runner's layer-completion sink: the runtime drains the mesh before calling it."""

    def layers_completed(self, *a, **k):
        pass


def _env_int(name, default):
    return int(os.getenv(name, str(default)))


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(
                fabric_payload_size=moe_fabric_payload(DeepSeekV3Config),
                **(
                    {"trace_region_size": int(os.getenv("PROFILE_TRACE_REGION", str(512 << 20)))}
                    if os.getenv("PROFILE_TRACE", "0") == "1"
                    else {}
                ),
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.m4_probe
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(7200)
def test_m4_profile_chunk(mesh_device, device_params):
    C = _env_int("PROFILE_CHUNK", 5120)
    isls = sorted(int(v) for v in os.getenv("PROFILE_ISL", "8192,32768,131072").split(","))
    max_seq = _env_int("PROFILE_MAX_SEQ", 163840)
    nl = _env_int("PROFILE_LAYERS", 5)
    reps = _env_int("PROFILE_REPEATS", 3)
    mode = os.getenv("PROFILE_MODE", "wall")
    out_path = os.getenv("PROFILE_OUT")
    trace = os.getenv("PROFILE_TRACE", "0") == "1"
    final = os.getenv("PROFILE_FINAL", "0") == "1"
    assert max_seq % C == 0 and isls[-1] <= max_seq, f"max_seq {max_seq}: whole {C} chunks, >= ISL {isls[-1]}"
    assert mode == "wall" or len(isls) == 1, "PROFILE_MODE=tracy profiles one ISL (one profiled_chunk zone)"
    total = max_seq // C
    targets = {(isl - 1) // C: isl for isl in isls}
    kmax = max(targets)
    logger.info(
        f"[m4-prof] mode={mode} C={C} ISLs {isls} -> profiled chunks "
        f"{ {k: prefix_slabs(k + 1, total) for k in sorted(targets)} } (chunk: bucket slabs), {nl} layers, "
        f"max_seq {max_seq} buckets {prefix_buckets(total)}"
    )

    cfg = load_config()
    w = load_weights(cfg, layers=list(range(nl)))  # synthetic: bank under M4_EXPERT_BANK_ROOT, seed M4_SEED
    rc = M4RuntimeConfig(
        num_layers=nl,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        chunk_size=C,
        max_seq_len=max_seq,
        num_users=1,
        mesh_shape=tuple(mesh_device.shape),
        num_links=_env_int("M4_NUM_LINKS", 1),
        use_trace=trace,
    )
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)

    t0 = time.perf_counter()
    rt.compile(kv)
    compile_s = time.perf_counter() - t0
    profiling.read_profiler(mesh_device)
    logger.info(f"[m4-prof] compile(): {compile_s:.1f}s")
    capture_s = None
    if trace:
        t0 = time.perf_counter()
        rt.capture_traces(kv)
        capture_s = time.perf_counter() - t0
        logger.info(f"[m4-prof] capture_traces(): {capture_s:.1f}s")
    progs0 = mesh_device.num_program_cache_entries()

    tokens = torch.randint(0, cfg.vocab, ((kmax + 1) * C,), generator=torch.Generator().manual_seed(9)).tolist()
    sink = _AckSink()

    def run(j, ack=True):
        s = j * C
        e = targets[j] if final and j in targets else s + C
        rt.set_layer_completion_sink(sink if ack else None)
        t = time.perf_counter()
        rt.prefill_chunk(rt.make_chunk_input(tokens[s : s + C], s), kv, slot_id=0, actual_start=s, actual_end=e)
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t) * 1e3

    res = {
        "mode": mode,
        "chunk": C,
        "layers": nl,
        "max_seq": max_seq,
        "compile_s": round(compile_s, 1),
        "trace": trace,
        "final": final,
        "pool_state": os.getenv("PREFILL_M4_MIGRATE_POOL_STATE", "0"),
        "capture_s": None if capture_s is None else round(capture_s, 1),
        "fill_ms": [],
        "points": [],
    }
    skip_prefix = os.getenv("PROFILE_SKIP_PREFIX", "0") == "1"  # tracy: profile only the target chunks (see below)
    for j in range(kmax + 1):
        if j not in targets and skip_prefix:
            continue  # the target chunk runs at its real start / bucket against an unfilled slot: same shapes and kernels
        if j not in targets:
            res["fill_ms"].append(round(run(j), 1))
            profiling.read_profiler(mesh_device)
            if j % 8 == 0:
                logger.info(
                    f"[m4-prof] fill chunk {j}: {res['fill_ms'][-1]:.0f} ms (bucket {prefix_slabs(j + 1, total)})"
                )
            continue
        pt = {"isl": targets[j], "chunk_idx": j, "start": j * C, "bucket_slabs": prefix_slabs(j + 1, total)}
        if mode == "tracy":
            with profiling.zone("profiled_chunk", profiling.COARSE):
                pt["wall_ack_ms"] = round(run(j), 1)
            profiling.read_profiler(mesh_device)
            logger.info(f"[m4-prof] PROFILED ISL {targets[j]} chunk {j}: {pt['wall_ack_ms']} ms (tracy)")
        else:
            ack = [run(j) for _ in range(reps)]
            noack = [run(j, ack=False) for _ in range(reps)]
            synced = float("nan")
            profiling.reset_sections()
            if not trace:  # a traced replay has no host-side zones to sync around
                profiling.SYNC_MESH = mesh_device
                profiling._init()
                profiling._state["sync"] = True
                profiling.reset_sections()
                synced = run(j)
                profiling._state["sync"] = False
                profiling.SYNC_MESH = None
            pt.update(
                wall_ack_ms=round(statistics.median(ack), 1),
                wall_noack_ms=round(statistics.median(noack), 1),
                wall_ack_all=[round(x, 1) for x in ack],
                wall_noack_all=[round(x, 1) for x in noack],
                wall_section_synced_ms=round(synced, 1),
                sections_ms={p: round(v * 1e3, 2) for p, v in sorted(profiling.SECTION_TIMES.items())},
            )
            logger.info(
                f"[m4-prof] ISL {targets[j]} chunk {j}: ack {pt['wall_ack_ms']} ms, no-ack "
                f"{pt['wall_noack_ms']} ms, section-synced {synced:.1f} ms; "
                f"{C / (pt['wall_ack_ms'] / 1e3):.0f} tok/s ({nl} layers, 8 chips)"
            )
            for p, v in pt["sections_ms"].items():
                logger.info(f"[m4-prof] section {p:60s} {v:9.2f} ms")
        res["points"].append(pt)
        if out_path:  # write as we go: a later crash keeps the earlier points
            with open(out_path, "w") as f:
                json.dump(res, f, indent=1)
    res["new_programs_after_compile"] = mesh_device.num_program_cache_entries() - progs0
    logger.info(f"[m4-prof] new programs after compile(): {res['new_programs_after_compile']}")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
        logger.info(f"[m4-prof] summary -> {out_path}")
