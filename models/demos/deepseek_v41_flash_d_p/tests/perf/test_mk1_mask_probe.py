# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MK.1 op probe (mesh only, no model): the packed 4-bit served write's padding mask, before the SP gather (PW.1:
each chip's own rows x its mesh_partition'ed part of the keep, then own_records, then the records gathered, then the
record move) vs after it (own_records of the own rows as they are, gathered, then the record move with the keep:
record_rows' keep, the ds41 embedding fork's keep option). Checks the moved records byte-identical on every chip (rows
of several segments with ends that are not group multiples, negative values: x * 0 = -0, repeated rows), and that the
old side's padding records are all zero bytes, then times both sides (host and device, ms a call).

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_mk1_mask_probe.py
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch

import ttnn

BATCH_SHARED = True


def _keep(n: int, chunk: int, segs: list) -> torch.Tensor:
    t = torch.zeros(1, 1, n, 1)
    for o, k in segs:
        t[0, 0, o * n // chunk : (o + k) * n // chunk, 0] = 1.0
    return t


def _bytes(t: ttnn.Tensor) -> list:
    return [ttnn.to_torch(s).to(torch.uint8) for s in ttnn.get_device_tensors(t)]


@pytest.mark.timeout(1800)
def test_mk1_mask_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt import ccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM, SP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import own_records, record_rows
    from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores

    mesh = mesh_device
    sp = int(mesh.shape[SP_AXIS])
    chunk = 8192
    reps = int(os.environ.get("MK1_N", "30"))
    g = torch.Generator().manual_seed(1)
    for n, segs in (
        (4096, [(0, 2048), (2048, 2047), (4096, 1990), (6144, 1500)]),  # 4x2k lanes, ratio 2
        (2048, [(j * 1024, 1024 - 37 * j) for j in range(8)]),  # 8x1k lanes, ratio 4
        (8192, [(0, 8192 - 77)]),  # one segment, ratio 1
    ):
        r = chunk // n
        x = torch.randn(1, 1, n, 512, generator=g) * torch.exp2(
            torch.randint(-20, 6, (1, 1, n, 1), generator=g).float()
        )
        x[0, 0, 5, :] = 0.0
        x[0, 0, 7, :17] = -0.0
        xs = ttnn.from_torch(
            x.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(2, None), mesh_shape=tuple(mesh.shape)),
        )  # [1, 1, n / SP, 512] a chip: its SP row's natural rows
        kt = _keep(n, chunk, segs)
        keep = ttnn.from_torch(
            kt.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        # an index row as the writes': token offsets (multiples of r at the picked positions), lanes rotated, some
        # rows repeated (the reader's equal-token copy), every source row picked at least once
        rows = torch.cat([torch.roll(torch.arange(n), 777), torch.arange(n)[::3].repeat_interleave(2)])
        rows = rows[: (rows.numel() // 32) * 32]
        ids = (rows * r).repeat_interleave(r).to(torch.int32).view(1, 1, 1, -1)
        n_ids = int(ids.shape[-1])
        idx = ttnn.from_torch(
            ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        def old_pre():  # PW.1: the chip's rows x its part of the keep, encoded, gathered
            own = ttnn.mesh_partition(keep, dim=2, cluster_axis=SP_AXIS, memory_config=DRAM)
            mk = ttnn.multiply(xs, own, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(xs))
            ttnn.deallocate(own)
            rec = own_records(mk)
            ttnn.deallocate(mk)
            gc = ccl.all_gather(rec, 2, SP_AXIS)
            ttnn.deallocate(rec)
            return gc

        def new_pre():  # MK.1: the chip's rows encoded as they are, gathered
            rec = own_records(xs)
            gc = ccl.all_gather(rec, 2, SP_AXIS)
            ttnn.deallocate(rec)
            return gc

        go, gn = old_pre(), new_pre()
        a = record_rows(idx, go, n_ids, r)
        b = record_rows(idx, gn, n_ids, r, keep)
        ba, bb, bo = _bytes(a), _bytes(b), _bytes(go)
        same = all(torch.equal(p, q) for p, q in zip(ba, bb))
        zero_rows = (kt[0, 0, :, 0] == 0).nonzero().flatten()
        zero_ok = all(int(p[0, 0, zero_rows].sum()) == 0 for p in bo)
        nz = int((kt[0, 0, rows, 0] == 0).sum())
        print(
            f"MK1PROBE n={n} r={r} sp={sp} chips={len(ba)} rows_out={n_ids // r} pad_rows_out={nz} "
            f"old_pad_records_all_zero={zero_ok} identical={same}",
            flush=True,
        )
        assert zero_ok and same, n
        for t in (a, b, gn):
            ttnn.deallocate(t)

        # timing (ms a call; host = the launch, host+sync = to the device's end): the old side's mask before the gather
        # + its record move vs the new record move with the keep (the encode and the gather are the same on both)
        sides = {
            "old_mask_pre_gather+move": lambda: [
                own := ttnn.mesh_partition(keep, dim=2, cluster_axis=SP_AXIS, memory_config=DRAM),
                ttnn.multiply(xs, own, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(xs)),
                record_rows(idx, go, n_ids, r),
            ],
            "new_move_with_keep": lambda: [record_rows(idx, go, n_ids, r, keep)],
            "move_alone": lambda: [record_rows(idx, go, n_ids, r)],
        }
        res = {k: {"host": [], "dev": []} for k in sides}
        for i in range(reps + 3):
            order = list(sides) if i % 2 == 0 else list(sides)[::-1]
            for k in order:
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                outs = sides[k]()
                t1 = time.perf_counter()
                ttnn.synchronize_device(mesh)
                t2 = time.perf_counter()
                for o in outs:
                    ttnn.deallocate(o)
                if i >= 3:
                    res[k]["host"].append((t1 - t0) * 1e3)
                    res[k]["dev"].append((t2 - t0) * 1e3)
        for k, v in res.items():
            print(
                f"MK1PROBE n={n} {k}: host {statistics.median(v['host']):.4f} ms, "
                f"host+sync {statistics.median(v['dev']):.4f} ms (median of {reps})",
                flush=True,
            )
        for t in (go, xs, keep, idx):
            ttnn.deallocate(t)
