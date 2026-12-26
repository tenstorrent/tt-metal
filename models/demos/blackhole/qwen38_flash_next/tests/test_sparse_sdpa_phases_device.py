# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The verify's sparse_sdpa (q = [zeros(256) | Q(256)] on 32 head rows, kv = [V(256) | K(256)] BF16, 32-key chunks,
q_zero_prefix 256, valid_tokens R) on one device with synthetic inputs: per-call time of the op and of its phase
ablations (``SPARSE_SDPA_ABLATE``: timing only), then the per-chunk phase zones (``SPARSE_SDPA_PHASE_ZONES``).

Needs ``QWEN38_FUSED_DEVICE_TEST=1``; the zones need ``TT_METAL_DEVICE_PROFILER=1``. The first test runs the launches;
the second reads the device log the first test's device wrote when it closed."""

import os
import statistics
import time
import traceback
from collections import defaultdict

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_step_phases_device import _profile_csv, _zones

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a device")
PROFILER = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"

HEAD_DIM = 256
LOCAL_HEADS = 6
ROWS = 32
CACHE_ROWS = 32_768
SENTINEL = 0xFFFFFFFF
ITERATIONS = 8
REPLAYS = 5
ZONE_LAUNCHES = 3
# (label, valid keys per row, valid_tokens)
CASES = [("16K-R4", 2048, 4), ("16K-R1", 2048, 1), ("short-R4", 200, 4)]
ABLATIONS = [(1, "no K tilize"), (2, "no QK"), (4, "no PV"), (8, "no SALAD"), (5, "no tilize+PV"), (15, "none")]
_PARAMS = {"l1_small_size": 24576, "trace_region_size": 20_000_000}


def _inputs(device, keys: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    q = torch.zeros((1, 32, ROWS, 2 * HEAD_DIM), dtype=torch.float32)
    q[:, :LOCAL_HEADS, :, HEAD_DIM:] = torch.randn((1, LOCAL_HEADS, ROWS, HEAD_DIM), generator=generator)
    kv = torch.randn((1, 1, CACHE_ROWS, 2 * HEAD_DIM), generator=generator)
    indices = torch.full((1, 1, ROWS, 2048), SENTINEL, dtype=torch.int64)
    for row in range(ROWS):
        position = 16_000 if keys == 2048 else keys - 1
        chosen = torch.randperm(position + 1, generator=generator)[:keys]
        indices[0, 0, row, :keys] = torch.sort(chosen).values
    upload = lambda t, dtype: ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return (
        upload(q.to(torch.bfloat16), ttnn.bfloat16),
        upload(kv.to(torch.bfloat16), ttnn.bfloat16),
        upload(indices.to(torch.int32), ttnn.uint32),
    )


def _attend(device, q, kv, indices, valid):
    config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    return ttnn.transformer.sparse_sdpa(
        q,
        kv,
        indices,
        HEAD_DIM,
        kv_format=ttnn.transformer.SparseKVFormat.BF16,
        scale=HEAD_DIM**-0.5,
        k_chunk_size=ttnn.TILE_SIZE,
        compute_kernel_config=config,
        q_zero_prefix=HEAD_DIM,
        valid_tokens=valid,
    )


def _drain_profiler(device):
    if PROFILER:
        ttnn.ReadDeviceProfiler(device)


def _timed(device, label, step):
    """Per-call µs of ``step`` from replays of a trace of ITERATIONS calls (after eager warm-up)."""

    try:
        for _ in range(ITERATIONS):
            step()
        ttnn.synchronize_device(device)
        _drain_profiler(device)
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        for _ in range(ITERATIONS):
            step()
        ttnn.end_trace_capture(device, trace, cq_id=0)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPLAYS):
            start = time.perf_counter()
            ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            times.append((time.perf_counter() - start) * 1e6)
            _drain_profiler(device)
        ttnn.release_trace(device, trace)
    except Exception as error:
        print(f"RESULT sdpa {label} FAILED {type(error).__name__}: {str(error)[-3000:]}")
        traceback.print_exc()
        return None
    per_call = statistics.median(times) / ITERATIONS
    print(f"RESULT sdpa {label} us={per_call:.1f} spread={(max(times) - min(times)) / ITERATIONS:.1f}")
    return per_call


def _set_env(name, value):
    if value:
        os.environ[name] = str(value)
    else:
        os.environ.pop(name, None)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_sparse_sdpa_phases(device):
    failures = []
    for index, (label, keys, valid) in enumerate(CASES):
        q, kv, indices = _inputs(device, keys, seed=11 + index)
        _set_env("SPARSE_SDPA_ABLATE", 0)
        _set_env("SPARSE_SDPA_PHASE_ZONES", 0)
        reference = ttnn.to_torch(_attend(device, q, kv, indices, valid))
        if not bool(torch.isfinite(reference[:, :, :valid].float()).all()):
            failures.append(f"{label}: non-finite output")
        base = _timed(
            device,
            f"{label} keys={keys} valid={valid} base",
            lambda: ttnn.deallocate(_attend(device, q, kv, indices, valid)),
        )
        if base is None:
            failures.append(f"{label}: base timing failed")
        for mask, name in ABLATIONS:
            _set_env("SPARSE_SDPA_ABLATE", mask)
            got = _timed(
                device,
                f"{label} ablate={mask} ({name})",
                lambda: ttnn.deallocate(_attend(device, q, kv, indices, valid)),
            )
            if got is None:
                failures.append(f"{label}: ablate {mask} failed")
            elif base is not None:
                print(f"RESULT sdpa {label} ablate={mask} ({name}) saves_us={base - got:.1f} of {base:.1f}")
        _set_env("SPARSE_SDPA_ABLATE", 0)
        _set_env("SPARSE_SDPA_PHASE_ZONES", 1 if PROFILER else 0)
        for _ in range(ZONE_LAUNCHES):
            zoned = ttnn.to_torch(_attend(device, q, kv, indices, valid))
            ttnn.synchronize_device(device)
            _drain_profiler(device)
        equal = torch.equal(zoned[:, :, :valid], reference[:, :, :valid])
        print(f"RESULT sdpa {label} zones_bitwise={equal}")
        if not equal:
            failures.append(f"{label}: the zoned kernel changed the output")
        _set_env("SPARSE_SDPA_PHASE_ZONES", 0)
        for t in (q, kv, indices):
            ttnn.deallocate(t)
    print(f"RESULT sdpa failures={failures}")
    assert not failures, failures


@pytest.mark.skipif(not PROFILER, reason="the zones need the device profiler")
def test_sparse_sdpa_phases_report():
    path = _profile_csv()
    assert path.exists(), f"no device profiler log at {path}"
    spans, mhz, _ = _zones(path, 0)
    by_zone = defaultdict(list)
    chunk_period = defaultdict(list)
    for (dev, core, risc, run, zone), items in spans.items():
        if not zone.startswith("sdpa-"):
            continue
        by_zone[(risc, zone)].extend((e - s) / mhz for s, e in items)
        if zone == "sdpa-tilize" and len(items) > 2:
            starts = sorted(s for s, _ in items)
            chunk_period[risc].extend((b - a) / mhz for a, b in zip(starts[1:], starts[2:]))
    print(f"RESULT sdpa zones clock={mhz} MHz (risc, zone, median / mean us, samples)")
    for (risc, zone), values in sorted(by_zone.items()):
        print(
            f"RESULT sdpa zone {risc:8s} {zone:14s} median {statistics.median(values):6.3f} "
            f"mean {statistics.mean(values):6.3f} n={len(values)}"
        )
    for risc, values in sorted(chunk_period.items()):
        print(f"RESULT sdpa chunk period {risc:8s} median {statistics.median(values):6.3f} us n={len(values)}")
    assert by_zone, "no sdpa phase zones were read"
