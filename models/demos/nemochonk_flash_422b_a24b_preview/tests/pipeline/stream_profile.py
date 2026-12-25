# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompt stability and optional F1 stage measurements. Capture program boundaries separately from the host clocks."""

import json
import time
from pathlib import Path

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import mix_memory_config
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


def repeat_prompt(runtime, state, rank, requests, run_stream, *, label, runs):
    """The caller warmed this prompt. Check buffer addresses and retained memory outside each timed pass."""
    mesh = runtime.mesh_device

    def snapshot():
        ttnn.synchronize_device(mesh)
        slabs = tuple(stage.base_addr for stage in runtime.kv_migration_stages(state))
        assert len(slabs) == 4
        tensors = (runtime._trace_input, runtime.trace_metadata_msg, runtime.trace_output)
        addresses = slabs + tuple(t.buffer_address() for t in tensors if t is not None)
        allocated = tuple(
            ttnn.get_memory_view(mesh, kind).total_bytes_allocated_per_bank
            for kind in (ttnn.BufferType.DRAM, ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
        )
        return addresses, allocated

    before = snapshot()
    changed = []
    for i in range(runs):
        run_stream(requests, label=f"{label}-repeat-{i}")
        if snapshot() != before:
            changed.append(i)
    # Finish the same transfers on both ranks before either rank can fail.
    counts = ttnn.distributed_context_allgather_int(len(changed))
    assert not any(counts), (label, counts, rank, changed)
    addresses, allocated = before
    print(
        f"Flash stable rank={rank} case={label} runs={runs} addresses={len(addresses)} "
        f"dram={allocated[0]} l1={allocated[1]} l1_small={allocated[2]}"
    )


def profile_chip_ids(mesh):
    """Resolve the row-major expert owners to local profiler IDs on this run."""
    if tuple(mesh.shape) != (4, 4):
        raise ValueError("Expected one 4x4 Flash stage")
    ids = [int(mesh.get_device_id(ttnn.MeshCoordinate(row, col))) for row in range(4) for col in range(4)]
    if len(set(ids)) != 16 or set(ids) != set(mesh.get_device_ids()):
        raise ValueError("Expected one profiler ID for each expert owner")
    return ids


def profile_stream(mesh, rank, requests, run_stream, folder, *, layers, samples=5):
    """Replay the same reset-to-zero stream. No observer runs in the timed passes."""
    require_realtime_profiler("Flash F1 dynamic stage")
    chip_ids = profile_chip_ids(mesh)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    spans = [(b[0].actual_start, b[0].actual_end) for b, *_ in requests]
    assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    timings = []
    for i in range(samples):
        run_stream(requests, label=f"repeated-{i}", clocks=timings)
    mix = mix_memory_config(CHUNK // mesh.shape[0], FlashConfig.EMB_SIZE // mesh.shape[1])
    steps = {
        layer.feed_forward._block(CHUNK).head_fit.planned[0].parts["shared_input_step_bytes"]
        for layer in layers
        if layer.ffn == "moe"
    }
    shared_reads = {layer._share_shortcut_read for layer in layers if layer.ffn == "moe"}
    if len(steps) != 1 or len(shared_reads) != 1:
        raise ValueError("Expected a single MoE head layout and residual path per full stage")
    scans = {
        (layer.attention.scan.compact_gdp, layer.attention.scan.parallel_summary_paths)
        for layer in layers
        if not layer.dsa
    }
    if len(scans) != 1:
        raise ValueError("Expected one GDP preparation and scan configuration per stage")
    direct, parallel = scans.pop()
    host = dict(
        gdp_direct_prep=direct,
        parallel_summary_paths=parallel,
        spans=spans,
        clocks=timings,
        wide_mix_l1=mix == ttnn.L1_MEMORY_CONFIG,
        shared_shortcut_read=shared_reads.pop(),
        moe_shared_reuse=bool(steps.pop()),
    )
    (out / f"host-{rank}.json").write_text(json.dumps(host))
    # The Python binding hands us an owned copy of each batch. Only append it in
    # the receiver thread, leaving kernel names and timestamp conversion off the path.
    for i in range(samples):
        ttnn.synchronize_device(mesh)
        time.sleep(0.15)
        batches = []
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(batches.append)
        try:
            run_stream(requests)
            ttnn.synchronize_device(mesh)
            last = -1
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                time.sleep(0.15)
                if last == len(batches) and last:
                    break
                last = len(batches)
        finally:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        dropped = sum(int(b.dropped) for b in batches)
        names = {}
        programs = []
        for b in batches:
            for r in b.records:
                sources = tuple(str(k) for k in r.kernel_sources)
                name = names.setdefault(sources, len(names))
                programs.append(
                    (
                        int(r.chip_id),
                        int(r.runtime_id),
                        int(r.start_timestamp),
                        int(r.end_timestamp),
                        float(r.frequency),
                        name,
                    )
                )
        print(f"Flash stage profile rank={rank} sample={i} programs={len(programs)} dropped={dropped}")
        data = dict(
            rank=rank, owner_chips=chip_ids, spans=spans, dropped=dropped, kernels=list(names), records=programs
        )
        (out / f"device-{rank}-{i}.json").write_text(json.dumps(data))
        assert dropped == 0 and programs
