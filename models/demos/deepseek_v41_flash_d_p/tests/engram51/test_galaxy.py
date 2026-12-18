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
    "device_params", [dict(l1_small_size=24576, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], indirect=True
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
    for method in os.environ.get("ENGRAM51_METHOD", "baseline").split(","):
        assert method in ("baseline", "direct", "range", "direct48")
        emit("method", name=method)
        exercise(mesh, h, tables, load, method)


def exercise(mesh, h, tables, load, method):
    lookup = ed.EngramLookup(
        mesh, h, tables, N, direct=method.startswith("direct"), parallel=method in ("range", "direct48")
    )
    hist = ed.new_history(mesh, 160000)
    inputs = []
    for name, start, valid in CASES:
        data = load(name + "1")
        tokens = ed.engine_ids(mesh, data["ids"], start, N)
        tail = ed.new_tail(mesh, data["tail"] if name == "resume" else None)
        inputs.append((tokens, hist, start, valid, tail))

    def weight(i):
        return ttnn.from_torch(
            load(f"w{i}").reshape(1, 1, 6144, 25600),
            device=mesh,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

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
