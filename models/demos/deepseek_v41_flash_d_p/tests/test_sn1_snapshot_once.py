# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SN.1 (PACKED_SNAPSHOT_SEND=once): ttnn.bringup.ds41.layer_send's kind SNAP_ONCE (tt/snapshot_send.SnapshotSend.once)
against the per-segment path (SnapshotSend.multi / one send a segment) and the host, on the resident runner's held mesh
(0 model loads):
- every chip's slab rows equal the host's expectation (zero / local / owned blocks, owners anywhere, 1..MAX_SEGS
  segments, the model's chip-aligned layouts and random ones), byte for byte, and equal to the per-segment path's;
  the other batches of the slab untouched; ND-sharded slabs of 32- and 2-row shards (the packet-a-row fallback) and an
  interleaved one;
- one program a slab geometry for every segment count and block pattern (program cache), repeat calls identical;
- device us a call (program real-time profiler, slowest chip), per_segment vs once, at the chip-aligned layouts of
  1x8k, 4x2k, 8x1k (diagnostic, printed).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_sn1_snapshot_once.py"
"""

from __future__ import annotations

import random

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (mesh-only op test: 0 model loads)
WIDTH, SNAP, RING, BLOCKS = 512, 128, 192, 4
ITERS = 20


def _rings(mesh, n: int, gen):
    from models.demos.deepseek_v41_flash_d_p.tt.attention import _upload

    R, C = tuple(mesh.shape)
    dev, host = [], []
    for _ in range(n):
        h = (torch.randn(R * C, RING, WIDTH, generator=gen) * 2).to(torch.bfloat16)
        dev.append(_upload(mesh, h.view(R, C, RING, WIDTH), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (0, 1)))
        host.append(h)
    return dev, host


def _slab(mesh, batches: int, shard: int | None):
    from models.demos.deepseek_v41_flash_d_p.tt.served import alloc_served

    if shard is not None:
        return alloc_served(mesh, WIDTH, SNAP, shard, batches, dedup=False)
    return ttnn.zeros(
        [batches, 1, SNAP, WIDTH],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _host(slab) -> list:
    return [ttnn.to_torch(t).reshape(-1, SNAP, WIDTH) for t in ttnn.get_device_tensors(slab)]


def _aligned(n_chips: int, ns: int) -> list:
    """The model's chip-aligned lanes: segment j's last 128 rows on the last chip of its lane (4 blocks owned there)."""
    out = []
    for j in range(ns):
        o = (j + 1) * n_chips // ns - 1
        out.append([(o, 32 * b) for b in range(BLOCKS)])
    return out


def _random(n_chips: int, ns: int, rnd: random.Random) -> list:
    out = []
    for _ in range(ns):
        bl = []
        for _ in range(BLOCKS):
            x = rnd.random()
            k = "zero" if x < 0.15 else "local" if x < 0.3 else rnd.randrange(n_chips)
            bl.append((k, 32 * rnd.randrange(6)))
        out.append(bl)
    return out


def _expect(host_rings, n_chips, layout, batch_of) -> dict:
    """{chip: {batch: [128, 512]}} the slab rows each segment's snapshot must leave on each chip."""
    out = {}
    for q in range(n_chips):
        per = {}
        for s, blocks in enumerate(layout):
            t = torch.zeros(SNAP, WIDTH, dtype=torch.bfloat16)
            for b, (k, rr) in enumerate(blocks):
                if k == "zero":
                    continue
                src = q if k == "local" else int(k)
                t[32 * b : 32 * b + 32] = host_rings[s][src][rr : rr + 32]
            per[batch_of[s]] = t
        out[q] = per
    return out


def _send(sends, rings, slab, layout, batch_of, mode: str) -> None:
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send import force_snapshot_send, send_batch

    batch = [(sends[s], rings[s], slab, batch_of[s] * SNAP, layout[s]) for s in range(len(layout))]
    with force_snapshot_send(mode):
        if len(batch) == 1:  # (the model's single / trivial-chunk call: the instance's own __call__)
            sends[0](*batch[0][1:])
        else:
            send_batch(batch)


@mesh_parametrize(timeout_s=1800)
def test_snapshot_once_bytes(mesh_device):
    if mesh_device is None or mesh_device.get_num_devices() < 2:
        pytest.skip("the snapshot send needs a mesh of 2 chips or more")
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send import MAX_SEGS, SnapshotSend

    mesh = mesh_device
    n = mesh.get_num_devices()
    gen = torch.Generator().manual_seed(41)
    rnd = random.Random(41)
    sends = [SnapshotSend(mesh) for _ in range(MAX_SEGS)]
    rings, host_rings = _rings(mesh, MAX_SEGS, gen)
    batches = 2 * MAX_SEGS + 1
    fails = []
    for shard in (32, 2, None):
        slabs = {m: _slab(mesh, batches, shard) for m in ("per_segment", "once")}
        cases = []
        for ns in sorted({1, 2, min(4, MAX_SEGS), MAX_SEGS}):
            cases.append((f"aligned{ns}", _aligned(n, ns)))
            cases.append((f"random{ns}", _random(n, ns, rnd)))
        for name, layout in cases:
            ns = len(layout)
            batch_of = rnd.sample(range(batches), ns)
            want = _expect(host_rings, n, layout, batch_of)
            got = {}
            for m, slab in slabs.items():
                guard = _host(slab)
                _send(sends, rings, slab, layout, batch_of, m)
                ttnn.synchronize_device(mesh)
                got[m] = _host(slab)
                for q in range(n):
                    for bt in range(batches):
                        if bt in want[q]:
                            if not torch.equal(got[m][q][bt].view(torch.int16), want[q][bt].view(torch.int16)):
                                fails.append(f"shard {shard} {name} {m}: chip {q} batch {bt} != host")
                        elif not torch.equal(got[m][q][bt].view(torch.int16), guard[q][bt].view(torch.int16)):
                            fails.append(f"shard {shard} {name} {m}: chip {q} batch {bt} (not sent) changed")
            for q in range(n):
                if not torch.equal(got["once"][q].view(torch.int16), got["per_segment"][q].view(torch.int16)):
                    fails.append(f"shard {shard} {name}: chip {q} once != per_segment")
            # repeat: the same bytes (determinism) and no program built after the geometry's first once call
            _send(sends, rings, slabs["once"], layout, batch_of, "once")
            ttnn.synchronize_device(mesh)
            again = _host(slabs["once"])
            for q in range(n):
                if not torch.equal(again[q].view(torch.int16), got["once"][q].view(torch.int16)):
                    fails.append(f"shard {shard} {name}: chip {q} repeat differs")
        # one program a geometry: every once case again adds no entry
        e0 = mesh.num_program_cache_entries()
        for name, layout in cases:
            _send(sends, rings, slabs["once"], layout, rnd.sample(range(batches), len(layout)), "once")
        ttnn.synchronize_device(mesh)
        if mesh.num_program_cache_entries() != e0:
            fails.append(f"shard {shard}: once built {mesh.num_program_cache_entries() - e0} program(s) on a re-run")
        print(f"[SN.1 bytes] shard {shard}: {len(cases)} cases, failures so far {len(fails)}", flush=True)
        for s in slabs.values():
            ttnn.deallocate(s)
    for t in rings:
        ttnn.deallocate(t)
    assert not fails, "\n".join(fails[:20])


@mesh_parametrize(timeout_s=1800)
def test_snapshot_once_timing(mesh_device):
    if mesh_device is None or mesh_device.get_num_devices() < 2:
        pytest.skip("the snapshot send needs a mesh of 2 chips or more")
    from models.demos.common.bringup.testing import profiler
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send import MAX_SEGS, SnapshotSend

    mesh = mesh_device
    n = mesh.get_num_devices()
    gen = torch.Generator().manual_seed(7)
    sends = [SnapshotSend(mesh) for _ in range(MAX_SEGS)]
    rings, _ = _rings(mesh, MAX_SEGS, gen)
    batches = 40 * MAX_SEGS  # (a served slab of 40 layers x slots: the model's geometry class)
    slab = _slab(mesh, batches, 32)
    res = {}
    for ns in sorted({1, min(4, MAX_SEGS), MAX_SEGS}):
        layout = _aligned(n, ns)
        batch_of = [40 * s + 3 for s in range(ns)]
        for m in ("per_segment", "once"):  # (warm: build both programs first)
            _send(sends, rings, slab, layout, batch_of, m)
        ttnn.synchronize_device(mesh)
        profiler.enable(mesh, rt=True)
        try:
            for m in ("per_segment", "once", "per_segment", "once"):
                profiler.signpost(m)
                for _ in range(ITERS):
                    _send(sends, rings, slab, layout, batch_of, m)
            profiler.signpost("end")
            profiler.finish_rt()
            pr = profiler.result()
        finally:
            profiler.disable()
        us = {m: pr["kernel_ns"].get(m, float("nan")) / (2 * ITERS) / 1e3 for m in ("per_segment", "once")}
        res[ns] = us
        print(
            f"[SN.1 timing] {ns} segment(s), chip-aligned owners: per_segment {us['per_segment']:.1f} us a layer, "
            f"once {us['once']:.1f} us a layer",
            flush=True,
        )
    ttnn.deallocate(slab)
    for t in rings:
        ttnn.deallocate(t)
    assert res
