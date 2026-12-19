# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Standalone Galaxy prefill benchmark. See README.md to provision offline fixtures."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.reference.ngram import EngramHasher
from models.demos.deepseek_v41_flash_d_p.tt import engram_device as ed

from .oracle import CASES, N


def emit(kind, **data):
    print("ENGRAM51 " + json.dumps({"kind": kind, **data}), flush=True)


def read_shards(t):
    return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]


def collect(t):
    return torch.cat([v.reshape(160, -1).bfloat16() for v in read_shards(t)])


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def project(x, w):
    cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(10, 10),
        in0_block_w=4,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=5,
        per_core_N=8,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    kernel = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    return ttnn.matmul(x, w, program_config=cfg, compute_kernel_config=kernel, dtype=ttnn.bfloat16)


@pytest.mark.timeout(5400)
@pytest.mark.skipif("ENGRAM51_RUN" not in os.environ, reason="Requires locally prepared Flash 1017 fixtures")
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        dict(
            l1_small_size=24576,
            **({"trace_region_size": 32 << 20} if os.getenv("ENGRAM51_TRACE") else {}),
            fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        )
    ],
    indirect=True,
)
def test_galaxy(mesh_device, monkeypatch):
    mesh = mesh_device
    cache = Path(os.environ["C"])

    def load(name):
        return torch.load(cache / (name + ".pt"), weights_only=True, map_location="cpu", mmap=True)

    h = EngramHasher(**load("hash"))
    tables = {}
    for i, count in ((1, 384006168), (14, 384016682)):
        table = tables[i] = ed.DeviceTable(mesh, count, i)
        if os.environ.get("ENGRAM51_PAGES"):
            from .pages import upload

            seconds = upload(cache, table, monkeypatch)
            emit("setup", layer=i, upload_s=seconds, fixture="touched_pages")
            continue
        packed = np.memmap(cache / f"1017-L{i}.bin", mode="r", dtype=np.uint8, shape=(count, 272))
        source = ed.resident_source(packed)

        def fill(lo, hi, out):
            if lo < table.nc:
                print(f"Uploading layer {i} shard row {lo} of {table.nc}", flush=True)
            source(lo, hi, out)

        seconds = table.load(fill)
        emit("setup", layer=i, upload_s=seconds)
    if os.environ.get("ENGRAM51_PROBE"):
        from .probe import instrument

        instrument(mesh, monkeypatch)
    if trials := os.getenv("ENGRAM51_LINK_TRIALS"):
        from .link_trials import install
        from .stalls import configure

        assert os.getenv("ENGRAM51_PROBE") and os.getenv("ENGRAM51_TRACE")
        for name in trials.split(","):
            mode = "waits" if name.endswith("+waits") else "real"
            with monkeypatch.context() as patch:
                install(patch, name.removesuffix("+waits"), emit)
                configure(mode, patch)
                emit("mode", mode=mode, trial=name)
                exercise(mesh, h, tables, load, "direct_fast", mode)
        return
    if os.getenv("ENGRAM51_STALLS"):
        from .stalls import FOLLOW, MODES, configure

        assert os.getenv("ENGRAM51_PROBE") and os.getenv("ENGRAM51_TRACE")
        modes = os.environ["ENGRAM51_STALLS"]
        sequence = {"forward": MODES, "reverse": MODES[::-1], "follow": FOLLOW, "back": FOLLOW[::-1]}
        for mode in sequence.get(modes, modes.split(",")):
            with monkeypatch.context() as patch:
                configure(mode, patch)
                emit("mode", mode=mode)
                exercise(mesh, h, tables, load, "direct_flow", mode)
        return
    if os.getenv("ENGRAM51_SENDERS"):
        from .probe import instrument_senders

        assert os.getenv("ENGRAM51_METHOD") == "direct_pipeline" and os.getenv("ENGRAM51_PROBE")
        instrument_senders(monkeypatch)
    for method in os.environ.get("ENGRAM51_METHOD", "baseline").split(","):
        assert method in (
            "baseline",
            "direct",
            "range",
            "direct48",
            "direct_pipeline",
            "direct_flow",
            "direct_fast",
        )
        emit("method", name=method)
        exercise(mesh, h, tables, load, method)


def exercise(mesh, h, tables, load, method, diagnostic=None):
    lookup = ed.EngramLookup(
        mesh,
        h,
        tables,
        N,
        direct=method.startswith("direct"),
        parallel=method in ("range", "direct48", "direct_pipeline", "direct_flow", "direct_fast"),
        pipeline=method in ("direct_pipeline", "direct_flow", "direct_fast"),
        split_sender=method in ("direct_flow", "direct_fast"),
        fast=method == "direct_fast",
    )
    hist = ed.new_history(mesh, 160000)
    inputs = []
    for name, start, valid in CASES:
        data = load(name + "1")
        tokens = ed.engine_ids(mesh, data["ids"], start, N)
        tail = ed.new_tail(mesh, data["tail"] if name == "resume" else None)
        inputs.append((tokens, hist, start, valid, tail))

    if diagnostic:
        from .stalls import diagnose

        return diagnose(mesh, lookup, inputs[0], load, diagnostic, collect, read_shards, emit)

    def weight(i):
        return ttnn.from_torch(
            load(f"w{i}").reshape(1, 1, 6144, 25600),
            device=mesh,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    if os.environ.get("ENGRAM51_TRACE") and os.environ.get("ENGRAM51_TIMELINE"):
        # Native kernel spans only. Keep tensor reads out of this profiled process.
        for _ in range(3):
            lookup(*inputs[0])
            ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            lookup(*inputs[0])
        finally:
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
        try:
            for step in range(12):
                for traced in (step % 2, 1 - step % 2):
                    if traced:
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    else:
                        lookup(*inputs[0])
                    ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
        finally:
            ttnn.release_trace(mesh, tid)
        emit("trace_timeline", method=method)
        return

    if os.environ.get("ENGRAM51_TRACE"):
        assert method in ("direct48", "range", "direct_pipeline", "direct_flow", "direct_fast")
        compare_trace(mesh, lookup, inputs, load, {i: weight(i) for i in tables}, method)
        return

    if os.environ.get("ENGRAM51_TIMELINE"):
        # Diagnostic only. Keep device-to-host tensor reads out of the
        # profiled process. Validate identical code separately.
        for _ in range(12):
            outputs, _ = lookup(*inputs[0])
            ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
        for i in tables:
            w = weight(i)
            for _ in range(12):
                result = project(outputs[i], w)
                ttnn.synchronize_device(mesh)
                del result
            ttnn.ReadDeviceProfiler(mesh)
        emit("timeline_only", strategy=method)
        return

    hashes = {}
    for k in (0, 0, 1, 2, 3, 0):
        name, start, valid = CASES[k]
        outputs, emb = lookup(*inputs[k])
        ttnn.synchronize_device(mesh)
        status = lookup.read_status()
        assert not any(map(any, status)), status
        for i in tables:
            ref = load(f"{name}{i}")
            got = collect(outputs[i])
            assert got.shape == ref["rows"].shape
            diff = got != ref["rows"]
            emit("rows", case=name, layer=i, mismatches=int(diff.sum()), sha256=digest(got))
            assert not diff.any(), diff.nonzero()[:8]
            assert hashes.setdefault((name, i), digest(got)) == digest(got)
        want = ref["ids"].clone()
        want[valid:] = lookup.vocab - 1
        for j, ids in enumerate(read_shards(emb)):
            assert torch.equal(ids.flatten().long(), want.reshape(8, 640)[j // 4])
        for ids in read_shards(hist):
            assert torch.equal(ids.flatten().long()[start : start + valid], want[:valid])
        assert all(int(t.flatten()[0]) == 0 for t in read_shards(inputs[k][4]))
    emit("verified", workers=lookup.cores, links=lookup.links, rpp=lookup.rpp)

    def run_lookup():
        return lookup(*inputs[0])[0]

    def measure(label, fn):
        for _ in range(3):
            fn()
        ttnn.synchronize_device(mesh)
        samples = []
        for _ in range(int(os.environ.get("ENGRAM51_REPS", 20))):
            begin = time.perf_counter_ns()
            result = fn()
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter_ns() - begin) / 1e6)
            del result
        emit("timing", stage=label, ms=samples)

    measure("lookup", run_lookup)
    if os.environ.get("ENGRAM51_PROBE"):
        for _ in range(5):
            run_lookup()
            ttnn.synchronize_device(mesh)
            clocks = [s.flatten().long().tolist() for s in read_shards(lookup.status)]
            assert all(not any(x[:8]) for x in clocks), clocks
            emit("cycles", chips=[[(b - a) % 2**32 for a, b in zip(x[8:13], x[9:14])] for x in clocks])
    weights = {}
    for i in tables:
        weights[i] = weight(i)
        y = collect(project(outputs[i], weights[i]))
        assert torch.equal(y, collect(project(outputs[i], weights[i])))
        got = y.double().flatten()
        want = load(f"y{i}").double().flatten()
        rel = float(torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want))
        got.sub_(got.mean())
        want.sub_(want.mean())
        pcc = float(torch.dot(got, want) / (torch.dot(got, got) * torch.dot(want, want)).sqrt())
        emit("projection", layer=i, pcc=pcc, relative_l2=rel, sha256=digest(y))
        assert 0.999 <= pcc <= 1.0 + 1e-12 and rel <= 0.02
        measure(f"wkv{i}", lambda: project(outputs[i], weights[i]))

    def combined():
        xs = run_lookup()
        return [project(xs[i], weights[i]) for i in tables]

    measure("combined", combined)


def compare_trace(mesh, lookup, inputs, load, weights, method: str) -> None:
    """Replay fixed start=0, valid=5120 using the same buffers with two distinct ID streams."""
    tokens, history, _, _, tail = inputs[0]
    streams = {CASES[k][0]: ttnn.from_device(inputs[k][0]) for k in (0, 3)}
    golden = json.loads(Path(__file__).with_name("results").joinpath("clean1.json").read_text())
    hashes = golden["clean1"]["methods"]["direct48" if method.startswith("direct") else method]["digests"]
    probe = bool(os.environ.get("ENGRAM51_PROBE"))

    def verify(ys, name):
        assert not any(map(any, lookup.read_status()))
        for i in weights:
            rows = collect(lookup.out[i])
            assert torch.equal(rows, load(name + str(i))["rows"])
            assert digest(rows) == hashes[name + str(i)]
            if ys:
                key = name + "-projection" + str(i) if name != "first" else "projection" + str(i)
                value = digest(collect(ys[i]))
                assert hashes.setdefault(key, value) == value
        ids = load(name + "1")["ids"].flatten().long()
        for j, shard in enumerate(read_shards(lookup.emb_ids)):
            assert torch.equal(shard.flatten().long(), ids.reshape(8, 640)[j // 4])
        for shard in read_shards(history):
            assert torch.equal(shard.flatten().long()[:N], ids)
        assert all(int(t.flatten()[0]) == 0 for t in read_shards(tail))
        emit("verified_replay", stage=stage, case=name, projections=bool(ys))

    for stage in ("lookup",) if probe else ("lookup", "combined"):

        def eager():
            xs, _ = lookup(*inputs[0])
            return {i: project(xs[i], w) for i, w in weights.items()} if stage == "combined" else {}

        for name in ("first", "repeat", "first"):
            ttnn.copy_host_to_device_tensor(streams[name], tokens)
            ys = eager()
            ttnn.synchronize_device(mesh)
            verify(ys, name)
            del ys

        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            outputs = eager()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)

        def replay():
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            return outputs

        try:
            for name in ("first", "repeat", "first"):
                ttnn.copy_host_to_device_tensor(streams[name], tokens)
                replay()
                ttnn.synchronize_device(mesh)
                verify(outputs, name)
            if os.getenv("ENGRAM51_SENDERS"):
                for _ in range(6):
                    replay()
                    ttnn.synchronize_device(mesh)
                    assert not any(map(any, lookup.read_status()))
                    offset = lookup.pkt // 4
                    metrics = [
                        s.flatten()[offset : offset + 128].long().reshape(8, 16).tolist()
                        for s in read_shards(lookup.inbox)
                    ]
                    assert all(
                        r[11] == q and r[12] == j and r[0] > 0
                        for q, chip in enumerate(metrics)
                        for j, r in enumerate(chip)
                    )
                    assert sum(r[7] for chip in metrics for r in chip) == N * 48
                    emit("senders", metrics=metrics)
            for batch in (1,) if probe else (1, 16):
                samples = {"eager": [], "trace": []}
                boundaries = {"eager": [], "trace": []}
                modes = [("eager", eager), ("trace", replay)]
                for n in range(-4, 12 if probe else 30):
                    for mode, fn in modes[:: (-1 if n % 2 else 1)]:
                        begin = time.perf_counter_ns()
                        for _ in range(batch):
                            result = fn()
                        ttnn.synchronize_device(mesh)
                        elapsed = (time.perf_counter_ns() - begin) / (1000 * batch)
                        del result
                        if n < 0:
                            continue
                        if probe:
                            clocks = [s.flatten().long().tolist() for s in read_shards(lookup.status)]
                            assert all(not any(x[:8]) for x in clocks)
                            critical = max(clocks, key=lambda x: (x[13] - x[8]) % 2**32)
                            if lookup.direct:
                                boundaries[mode].append(
                                    [
                                        (critical[14] - critical[10]) % 2**32,
                                        (critical[11] - (critical[15] if lookup.pipeline else critical[11])) % 2**32,
                                    ]
                                )
                            samples[mode].append(
                                [[(b - a) % 2**32 for a, b in zip(x[8:13], x[9:14])] for x in clocks]
                            )
                        else:
                            samples[mode].append(elapsed)
                emit(
                    "trace_compare",
                    method=method,
                    stage=stage,
                    batch=batch,
                    unit="cycles" if probe else "us",
                    boundaries=boundaries,
                    samples=samples,
                )
                verify(outputs, "first")
        finally:
            ttnn.release_trace(mesh, trace)
        del outputs
